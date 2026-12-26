using System.Net;
using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using GPUmesh.Network.Models;

namespace GPUmesh.Network.Clients;

/// <summary>
/// Client contract for communicating with the GPUmesh Coordinator control plane over REST and SSE.
/// Carries raw prompt text and receives already-detokenized UTF-8 chunks (ADR-013).
/// </summary>
public interface ICoordinatorClient
{
    Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default);

    Task CancelSessionAsync(string sessionId, CancellationToken ct = default);

    Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default);

    Task<IReadOnlyList<ExecutionSummaryDto>> GetSessionsAsync(CancellationToken ct = default);

    Task<IReadOnlyList<ModelCatalogDto>> GetModelsAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<ModelCatalogDto>>([]);

    Task<IReadOnlyList<ClusterNodeDto>> GetNodesAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<ClusterNodeDto>>([]);

    Task<ClusterStatusDto?> GetClusterStatusAsync(CancellationToken ct = default) =>
        Task.FromResult<ClusterStatusDto?>(null);

    Task<ClusterTopologyDto?> GetTopologyAsync(CancellationToken ct = default) =>
        Task.FromResult<ClusterTopologyDto?>(null);

    Task<IReadOnlyList<LinkProbeDto>> GetLinksAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<LinkProbeDto>>([]);

    Task<ClusterMetricsDto?> GetMetricsAsync(CancellationToken ct = default) =>
        Task.FromResult<ClusterMetricsDto?>(null);

    Task DrainNodeAsync(string nodeId, CancellationToken ct = default) => Task.CompletedTask;

    Task ResumeNodeAsync(string nodeId, CancellationToken ct = default) => Task.CompletedTask;

    IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(string sessionId, CancellationToken ct = default);
}

/// <summary>
/// Default BCL-only implementation of <see cref="ICoordinatorClient"/> using
/// <see cref="HttpClient"/> for REST calls and Server-Sent Events (SSE) for UTF-8 token streaming.
/// </summary>
public sealed class CoordinatorClient : ICoordinatorClient
{
    private readonly HttpClient _httpClient;
    private Uri _baseAddress;
    private string? _bearerToken;

    public CoordinatorClient(HttpClient httpClient, Uri baseAddress, string? bearerToken = null)
    {
        ArgumentNullException.ThrowIfNull(httpClient);

        _httpClient = httpClient;
        _baseAddress = ValidateAndNormalizeBaseAddress(baseAddress);
        _bearerToken = string.IsNullOrWhiteSpace(bearerToken) ? null : bearerToken.Trim();
    }

    public Uri BaseAddress => Volatile.Read(ref _baseAddress);

    public string? BearerToken => Volatile.Read(ref _bearerToken);

    public void UpdateBaseAddress(Uri baseAddress) =>
        Volatile.Write(ref _baseAddress, ValidateAndNormalizeBaseAddress(baseAddress));

    public void UpdateBearerToken(string? bearerToken) =>
        Volatile.Write(ref _bearerToken, string.IsNullOrWhiteSpace(bearerToken) ? null : bearerToken.Trim());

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
        ApplyBearerAuth(httpRequest);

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
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
    }

    public async Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/workers");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var workers = await JsonSerializer.DeserializeAsync<WorkerSnapshot[]>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);

        return workers ?? [];
    }

    public async Task<IReadOnlyList<ExecutionSummaryDto>> GetSessionsAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/sessions");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var payload = await JsonSerializer.DeserializeAsync<SessionListResponse>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);

        return payload?.Sessions ?? [];
    }

    public async Task<IReadOnlyList<ModelCatalogDto>> GetModelsAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/models");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var payload = await JsonSerializer.DeserializeAsync<ModelListResponse>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);

        return payload?.Models ?? [];
    }

    public async Task<IReadOnlyList<ClusterNodeDto>> GetNodesAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/nodes");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var doc = await JsonDocument.ParseAsync(stream, cancellationToken: ct).ConfigureAwait(false);

        if (doc.RootElement.ValueKind == JsonValueKind.Array)
        {
            return doc.RootElement.Deserialize<ClusterNodeDto[]>(GpumeshJson.Options) ?? [];
        }

        if (doc.RootElement.ValueKind == JsonValueKind.Object)
        {
            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (string.Equals(prop.Name, "nodes", StringComparison.OrdinalIgnoreCase))
                {
                    return prop.Value.Deserialize<ClusterNodeDto[]>(GpumeshJson.Options) ?? [];
                }
            }
        }

        return [];
    }

    public async Task<ClusterStatusDto?> GetClusterStatusAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/cluster/status");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        return await JsonSerializer.DeserializeAsync<ClusterStatusDto>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);
    }

    public async Task<ClusterTopologyDto?> GetTopologyAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/cluster/topology");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        return await JsonSerializer.DeserializeAsync<ClusterTopologyDto>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);
    }

    public async Task<IReadOnlyList<LinkProbeDto>> GetLinksAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/cluster/links");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var payload = await JsonSerializer.DeserializeAsync<LinkListResponse>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);
        return payload?.Links ?? [];
    }

    public async Task<ClusterMetricsDto?> GetMetricsAsync(CancellationToken ct = default)
    {
        var endpoint = BuildRestUri("api/v1/cluster/metrics");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        return await JsonSerializer.DeserializeAsync<ClusterMetricsDto>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);
    }

    public async Task DrainNodeAsync(string nodeId, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nodeId);
        var endpoint = BuildRestUri($"api/v1/nodes/{Uri.EscapeDataString(nodeId)}/drain");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Post, endpoint);
        ApplyBearerAuth(httpRequest);
        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
    }

    public async Task ResumeNodeAsync(string nodeId, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(nodeId);
        var endpoint = BuildRestUri($"api/v1/nodes/{Uri.EscapeDataString(nodeId)}/resume");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Post, endpoint);
        ApplyBearerAuth(httpRequest);
        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
    }

    public async Task<ExecutionSummaryDto?> GetSessionAsync(string sessionId, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);

        var endpoint = BuildRestUri($"api/v1/sessions/{Uri.EscapeDataString(sessionId)}");
        using var httpRequest = new HttpRequestMessage(HttpMethod.Get, endpoint);
        ApplyBearerAuth(httpRequest);

        using var response = await _httpClient.SendAsync(httpRequest, ct).ConfigureAwait(false);
        if (response.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }

        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        return await JsonSerializer.DeserializeAsync<ExecutionSummaryDto>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);
    }

    public IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(string sessionId, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
        return StreamTokensCoreAsync(sessionId, ct);
    }

    internal Uri BuildRestUri(string relativePath) => new(BaseAddress, relativePath);

    internal Uri BuildTokenStreamUri(string sessionId) =>
        new(BaseAddress, $"api/v1/sessions/{Uri.EscapeDataString(sessionId)}/stream");

    private async IAsyncEnumerable<TokenChunkEvent> StreamTokensCoreAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, BuildTokenStreamUri(sessionId));
        request.Headers.Accept.ParseAdd("text/event-stream");
        ApplyBearerAuth(request);

        using var response = await _httpClient
            .SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
            .ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var reader = new StreamReader(stream, Encoding.UTF8);

        while (!ct.IsCancellationRequested)
        {
            var line = await reader.ReadLineAsync(ct).ConfigureAwait(false);
            if (line is null)
            {
                yield break;
            }

            if (!line.StartsWith("data: ", StringComparison.Ordinal))
            {
                continue;
            }

            var json = line[6..].Trim();
            if (json.Length == 0)
            {
                continue;
            }

            var chunk = JsonSerializer.Deserialize<TokenChunkEvent>(json, GpumeshJson.Options);
            if (chunk is null)
            {
                continue;
            }

            yield return chunk;

            if (chunk.IsFinal)
            {
                yield break;
            }
        }
    }

    private void ApplyBearerAuth(HttpRequestMessage request)
    {
        var token = BearerToken;
        if (!string.IsNullOrEmpty(token))
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        }
    }

    private static Uri ValidateAndNormalizeBaseAddress(Uri baseAddress)
    {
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
