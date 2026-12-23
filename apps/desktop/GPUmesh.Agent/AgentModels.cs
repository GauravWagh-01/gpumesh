using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using GPUmesh.Network.Models;

namespace GPUmesh.Agent;

/// <summary>
/// Lifecycle status of the local <see cref="WorkerAgentSupervisor"/>.
/// </summary>
public enum AgentStatus
{
    Stopped = 0,
    Starting = 1,
    Registering = 2,
    Running = 3,
    Stopping = 4,
    Error = 5
}

/// <summary>
/// Configuration options for <see cref="WorkerAgentSupervisor"/>.
/// </summary>
public sealed record WorkerAgentOptions
{
    public string WorkerId { get; init; } = $"worker-{Environment.MachineName.ToLowerInvariant()}";

    public string ComputeBackend { get; init; } = "auto";

    public int P2pPort { get; init; } = 5000;

    public int MaxConcurrentSessions { get; init; } = 1;

    public TimeSpan HeartbeatInterval { get; init; } = TimeSpan.FromSeconds(5);

    public string? BearerToken { get; init; }

    public string? ExpectedBearerToken { get; init; }

    public string? StagingDirectory { get; init; }
}

/// <summary>
/// Worker registration payload sent by the local node supervisor to the Coordinator.
/// </summary>
public sealed record WorkerRegistrationPayload(
    string WorkerId,
    string Hostname,
    string OsDescription,
    int CpuCores,
    WorkerState State,
    string ComputeBackend,
    ulong VramTotalBytes,
    ulong VramAvailableBytes,
    ulong VramUsedBytes,
    ulong RamTotalBytes,
    ulong RamAvailableBytes,
    ulong RamUsedBytes,
    int ActiveSessions,
    int MaxConcurrentSessions,
    string P2pHost,
    int P2pPort,
    DateTimeOffset LastHeartbeatUtc);

/// <summary>
/// Periodic worker heartbeat and hardware telemetry payload sent to the Coordinator.
/// </summary>
public sealed record WorkerHeartbeatPayload(
    string WorkerId,
    WorkerState State,
    double CpuUtilizationPct,
    double GpuUtilizationPct,
    ulong VramTotalBytes,
    ulong VramUsedBytes,
    ulong RamTotalBytes,
    ulong RamAvailableBytes,
    int ActiveSessions,
    DateTimeOffset TimestampUtc);

/// <summary>
/// Outcome of manifest HMAC and optional artifact SHA-256 verification before local staging.
/// </summary>
public sealed record ManifestStagingResult(
    bool Verified,
    string ModelId,
    string ManifestSha256Hex,
    string? StagedManifestPath,
    string? FailureReason = null);

/// <summary>
/// Transport abstraction used by <see cref="WorkerAgentSupervisor"/> to register and heartbeat with the Coordinator.
/// </summary>
public interface IWorkerAgentClient
{
    Task<WorkerSnapshot> RegisterWorkerAsync(
        WorkerRegistrationPayload payload,
        string bearerToken,
        CancellationToken ct = default);

    Task<WorkerSnapshot> SendHeartbeatAsync(
        string workerId,
        WorkerHeartbeatPayload payload,
        string bearerToken,
        CancellationToken ct = default);
}

/// <summary>
/// Default HTTP/JSON implementation of <see cref="IWorkerAgentClient"/> targeting the Coordinator REST endpoints.
/// </summary>
public sealed class HttpWorkerAgentClient : IWorkerAgentClient
{
    private readonly HttpClient _httpClient;
    private Uri _baseAddress;

    public HttpWorkerAgentClient(HttpClient httpClient, Uri baseAddress)
    {
        ArgumentNullException.ThrowIfNull(httpClient);

        _httpClient = httpClient;
        _baseAddress = ValidateAndNormalizeBaseAddress(baseAddress);
    }

    public Uri BaseAddress => Volatile.Read(ref _baseAddress);

    public void UpdateBaseAddress(Uri baseAddress) =>
        Volatile.Write(ref _baseAddress, ValidateAndNormalizeBaseAddress(baseAddress));

    public async Task<WorkerSnapshot> RegisterWorkerAsync(
        WorkerRegistrationPayload payload,
        string bearerToken,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(payload);
        ArgumentException.ThrowIfNullOrWhiteSpace(bearerToken);

        var endpoint = new Uri(BaseAddress, "api/v1/workers/register");
        var json = JsonSerializer.Serialize(payload, GpumeshJson.Options);

        using var request = new HttpRequestMessage(HttpMethod.Post, endpoint)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken);

        using var response = await _httpClient.SendAsync(request, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var snapshot = await JsonSerializer.DeserializeAsync<WorkerSnapshot>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);

        return snapshot ?? throw new InvalidOperationException("Coordinator returned an empty response body for worker registration.");
    }

    public async Task<WorkerSnapshot> SendHeartbeatAsync(
        string workerId,
        WorkerHeartbeatPayload payload,
        string bearerToken,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(workerId);
        ArgumentNullException.ThrowIfNull(payload);
        ArgumentException.ThrowIfNullOrWhiteSpace(bearerToken);

        var endpoint = new Uri(BaseAddress, $"api/v1/workers/{Uri.EscapeDataString(workerId)}/heartbeat");
        var json = JsonSerializer.Serialize(payload, GpumeshJson.Options);

        using var request = new HttpRequestMessage(HttpMethod.Post, endpoint)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };
        request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", bearerToken);

        using var response = await _httpClient.SendAsync(request, ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        var snapshot = await JsonSerializer.DeserializeAsync<WorkerSnapshot>(stream, GpumeshJson.Options, ct)
            .ConfigureAwait(false);

        return snapshot ?? throw new InvalidOperationException("Coordinator returned an empty response body for worker heartbeat.");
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
