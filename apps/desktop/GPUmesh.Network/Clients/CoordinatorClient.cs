using System.Net.WebSockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using GPUmesh.Network.Models;

namespace GPUmesh.Network.Clients;

/// <summary>
/// Client contract for communicating with the GPUmesh Coordinator control plane over REST and WebSocket.
/// Carries raw prompt text and receives already-detokenized UTF-8 chunks (ADR-013).
/// </summary>
public interface ICoordinatorClient
{
    Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default);

    Task CancelSessionAsync(string sessionId, CancellationToken ct = default);

    Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default);

    IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(string sessionId, CancellationToken ct = default);
}

/// <summary>
/// Default BCL-only implementation of <see cref="ICoordinatorClient"/> using
/// <see cref="HttpClient"/> for REST calls and <see cref="ClientWebSocket"/> for UTF-8 token streaming.
/// </summary>
public sealed class CoordinatorClient : ICoordinatorClient
{
    private const int ReceiveBufferSize = 4096;

    private readonly HttpClient _httpClient;
    private readonly Uri _baseAddress;

    public CoordinatorClient(HttpClient httpClient, Uri baseAddress)
    {
        ArgumentNullException.ThrowIfNull(httpClient);
        ArgumentNullException.ThrowIfNull(baseAddress);

        if (!baseAddress.IsAbsoluteUri)
        {
            throw new ArgumentException("Base address must be an absolute URI.", nameof(baseAddress));
        }

        if (!baseAddress.Scheme.Equals(Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) &&
            !baseAddress.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("Base address scheme must be http or https.", nameof(baseAddress));
        }

        _httpClient = httpClient;
        _baseAddress = NormalizeBaseAddress(baseAddress);
    }

    public async Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        request.Validate();

        var endpoint = BuildRestUri("api/v1/jobs");
        var json = JsonSerializer.Serialize(request, GpumeshJson.Options);

        using var httpRequest = new HttpRequestMessage(HttpMethod.Post, endpoint)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var result = await JsonSerializer.DeserializeAsync<PromptSubmissionResponse>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);

        return result ?? throw new InvalidOperationException("Coordinator returned an empty response body for job submission.");
    }

    public async Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);

        var endpoint = BuildRestUri($"api/v1/sessions/{Uri.EscapeDataString(sessionId)}/cancel");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Post, endpoint);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
    }

    public async Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/workers");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var workers = await JsonSerializer.DeserializeAsync<WorkerSnapshot[]>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);

        return workers ?? [];
    }

    public IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(string sessionId, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
        return StreamTokensCoreAsync(sessionId, ct);
    }

    internal Uri BuildRestUri(string relativePath) => new(_baseAddress, relativePath);

    internal Uri BuildWebSocketUri(string sessionId)
    {
        var httpUri = new Uri(_baseAddress, $"ws/sessions/{Uri.EscapeDataString(sessionId)}/tokens");
        var builder = new UriBuilder(httpUri)
        {
            Scheme = _baseAddress.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)
                ? "wss"
                : "ws"
        };
        return builder.Uri;
    }

    private async IAsyncEnumerable<TokenChunkEvent> StreamTokensCoreAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken ct)
    {
        var wsUri = BuildWebSocketUri(sessionId);
        using var socket = new ClientWebSocket();
        await socket.ConnectAsync(wsUri, ct).ConfigureAwait(false);

        var buffer = new byte[ReceiveBufferSize];
        using var messageStream = new MemoryStream();

        while (socket.State == WebSocketState.Open && !ct.IsCancellationRequested)
        {
            messageStream.SetLength(0);
            WebSocketReceiveResult receiveResult;

            do
            {
                receiveResult = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), ct).ConfigureAwait(false);

                if (receiveResult.MessageType == WebSocketMessageType.Close)
                {
                    if (socket.State == WebSocketState.CloseReceived)
                    {
                        await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "Closed", ct)
                            .ConfigureAwait(false);
                    }
                    yield break;
                }

                if (receiveResult.Count > 0)
                {
                    messageStream.Write(buffer, 0, receiveResult.Count);
                }
            }
            while (!receiveResult.EndOfMessage);

            if (receiveResult.MessageType != WebSocketMessageType.Text || messageStream.Length == 0)
            {
                continue;
            }

            if (!messageStream.TryGetBuffer(out var payload))
            {
                payload = new ArraySegment<byte>(messageStream.ToArray());
            }

            var chunk = JsonSerializer.Deserialize<TokenChunkEvent>(payload.AsSpan(), GpumeshJson.Options);
            if (chunk is null)
            {
                continue;
            }

            yield return chunk;

            if (chunk.IsFinal)
            {
                await TryCloseGracefullyAsync(socket, ct).ConfigureAwait(false);
                yield break;
            }
        }
    }

    private static async Task TryCloseGracefullyAsync(ClientWebSocket socket, CancellationToken ct)
    {
        if (socket.State != WebSocketState.Open)
        {
            return;
        }

        try
        {
            await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, "Final token received", ct)
                .ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is WebSocketException or OperationCanceledException)
        {
            // Ignore close handshake errors once the final token chunk has been yielded.
        }
    }

    private static Uri NormalizeBaseAddress(Uri baseAddress)
    {
        if (baseAddress.AbsolutePath.EndsWith('/'))
        {
            return baseAddress;
        }

        var builder = new UriBuilder(baseAddress)
        {
            Path = baseAddress.AbsolutePath + "/"
        };
        return builder.Uri;
    }
}
