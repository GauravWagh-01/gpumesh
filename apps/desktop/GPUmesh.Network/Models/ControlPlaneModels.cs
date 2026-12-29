using System.Text.Json;
using System.Text.Json.Serialization;

namespace GPUmesh.Network.Models;

/// <summary>
/// Explicit pipeline stage roles matching GPUmesh v1.2-frozen (ADR-011).
/// Canonical wire names: UNSPECIFIED, FIRST, MIDDLE, LAST, SINGLE.
/// </summary>
public enum StageRole
{
    Unspecified = 0,
    First = 1,
    Middle = 2,
    Last = 3,
    Single = 4
}

/// <summary>
/// Worker lifecycle states matching GPUmesh v1.2-frozen Section 6.
/// </summary>
public enum WorkerState
{
    Unspecified = 0,
    Disconnected = 1,
    Available = 2,
    Initializing = 3,
    StagingArtifact = 4,
    LoadingModel = 5,
    Busy = 6,
    Synchronizing = 7,
    Error = 8,
    Maintenance = 9
}

/// <summary>
/// Inference session lifecycle states matching GPUmesh v1.2-frozen Section 6.
/// </summary>
public enum SessionState
{
    Unspecified = 0,
    Created = 1,
    Allocating = 2,
    Prefilling = 3,
    Ready = 4,
    Decoding = 5,
    Completed = 6,
    Evicted = 7,
    AllocationFailed = 8,
    PrefillFailed = 9,
    WorkerLost = 10,
    RecoveryRequired = 11,
    Cancelled = 12,
    Expired = 13
}

/// <summary>
/// Canonical GGUF artifact and worker cache states matching GPUmesh v1.2-frozen Section 6.
/// </summary>
public enum ArtifactState
{
    Unspecified = 0,
    Registered = 1,
    Inspecting = 2,
    ManifestGenerated = 3,
    Available = 4,
    Downloading = 5,
    Verifying = 6,
    Cached = 7,
    Loading = 8,
    Ready = 9,
    Failed = 10
}

/// <summary>
/// Execution status values reported by workers to the Coordinator.
/// </summary>
public enum ExecutionStatus
{
    Unspecified = 0,
    Accepted = 1,
    Running = 2,
    PrefillComplete = 3,
    DecodeStep = 4,
    Completed = 5,
    Cancelled = 6,
    Failed = 7
}

/// <summary>
/// Sampling parameters owned by the Coordinator and enforced synchronously on LAST/SINGLE.
/// </summary>
public sealed record SamplingConfig(
    float Temperature = 0.7f,
    float TopP = 0.9f,
    int TopK = 40,
    float MinP = 0.0f,
    float RepeatPenalty = 1.0f,
    int RepeatLastN = 64,
    ulong Seed = 0,
    bool Greedy = false);

/// <summary>
/// Generation stop criteria passed to the Coordinator.
/// Numeric criteria (MaxTokens, EosTokenIds) run synchronously on LAST/SINGLE;
/// string StopSequences are tracked asynchronously by the Coordinator (ADR-013 / ADR-022).
/// </summary>
public sealed record StopConfig(
    int MaxTokens,
    IReadOnlyList<int> EosTokenIds,
    IReadOnlyList<string>? StopSequences = null);

/// <summary>
/// Plain role/content message passed to the Coordinator for multi-turn chat context.
/// Desktop performs NO tokenization or template formatting (ADR-013).
/// </summary>
public sealed record ChatMessageInput(
    string Role,
    string Content);

/// <summary>
/// Raw prompt submission sent by the desktop client to the Coordinator over REST.
/// Explicitly carries RAW prompt text (and optional prior plain role/content turns) only —
/// NO client-side tokenization or chat-template parsing (ADR-013).
/// </summary>
public sealed record PromptSubmissionRequest(
    string Prompt,
    string ModelId,
    SamplingConfig SamplingConfig,
    StopConfig StopConfig,
    uint? MaxContextTokens = null,
    int Priority = 0,
    string? ClientId = null,
    int? MainGpu = null,
    int? GpuLayers = null,
    string? GpuBackend = null,
    IReadOnlyList<ChatMessageInput>? Messages = null)
{
    /// <summary>
    /// Validates required client-side invariants without mutating, parsing, or tokenizing the raw prompt.
    /// </summary>
    public void Validate()
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(Prompt, nameof(Prompt));
        ArgumentException.ThrowIfNullOrWhiteSpace(ModelId, nameof(ModelId));
        ArgumentNullException.ThrowIfNull(SamplingConfig, nameof(SamplingConfig));
        ArgumentNullException.ThrowIfNull(StopConfig, nameof(StopConfig));
        ArgumentNullException.ThrowIfNull(StopConfig.EosTokenIds, nameof(StopConfig.EosTokenIds));
    }
}

/// <summary>
/// Coordinator response returned when a raw prompt job is accepted.
/// </summary>
public sealed record PromptSubmissionResponse(
    string SessionId,
    string JobId,
    SessionState SessionState);

/// <summary>
/// Already-detokenized UTF-8 text chunk streamed from the Coordinator over WebSocket.
/// </summary>
public sealed record TokenChunkEvent(
    string SessionId,
    uint SequencePos,
    string TextChunk,
    bool IsFinal,
    string? FinishReason = null);

/// <summary>
/// Live snapshot of a registered worker node and its resource telemetry.
/// </summary>
public sealed record WorkerSnapshot(
    string WorkerId,
    string Hostname,
    WorkerState State,
    StageRole? AssignedRole,
    string? ComputeBackend,
    ulong VramTotalBytes,
    ulong VramAvailableBytes,
    ulong RamTotalBytes,
    ulong RamAvailableBytes,
    double CpuUtilizationPct,
    double GpuUtilizationPct,
    ulong VramUsedBytes,
    ulong RamUsedBytes,
    ulong NetworkTxBps,
    ulong NetworkRxBps,
    uint ActiveSessions,
    DateTimeOffset LastHeartbeatUtc);

/// <summary>
/// Aggregated in-memory cluster telemetry snapshot pushed to desktop monitoring views.
/// </summary>
public sealed record ClusterTelemetrySnapshot(
    DateTimeOffset CapturedAtUtc,
    int TotalWorkers,
    int AvailableWorkers,
    int BusyWorkers,
    int ActiveSessions,
    ulong TotalVramBytes,
    ulong UsedVramBytes,
    double AverageGpuUtilizationPct,
    double AverageCpuUtilizationPct,
    ulong AggregateNetworkTxBps,
    ulong AggregateNetworkRxBps,
    IReadOnlyList<WorkerSnapshot> Workers);

/// <summary>
/// Post-run execution summary persisted by the Coordinator and displayed in the desktop client.
/// </summary>
public sealed record ExecutionSummaryDto(
    string SessionId,
    string JobId,
    string ModelId,
    ExecutionStatus Status,
    SessionState SessionState,
    uint PromptTokens,
    uint GeneratedTokens,
    double PrefillDurationMs,
    double DecodeDurationMs,
    double TokensPerSecond,
    string? FinishReason,
    string? ErrorCode,
    string? ErrorMessage,
    DateTimeOffset StartedAtUtc,
    DateTimeOffset? CompletedAtUtc);

/// <summary>
/// Wrapper returned by <c>GET /api/v1/sessions</c>.
/// </summary>
public sealed record SessionListResponse(IReadOnlyList<ExecutionSummaryDto> Sessions);

/// <summary>
/// Registered model metadata returned by <c>GET /api/v1/models</c>.
/// </summary>
public sealed record ModelCatalogDto(
    string ModelId,
    string ModelVersion,
    string Architecture,
    int NumLayers,
    bool TiedEmbeddings,
    long SizeBytes,
    string ManifestSha256,
    string RuntimeMode,
    DateTimeOffset RegisteredAtUtc);

/// <summary>
/// Wrapper returned by <c>GET /api/v1/models</c>.
/// </summary>
public sealed record ModelListResponse(IReadOnlyList<ModelCatalogDto> Models);

/// <summary>
/// Node lifecycle states matching GPUmesh v2.1 Coordinator control plane.
/// Canonical wire names: UNSPECIFIED, OFFLINE, READY, UNHEALTHY, DRAINING.
/// </summary>
public enum NodeStateV2
{
    Unspecified = 0,
    Offline = 1,
    Ready = 2,
    Unhealthy = 3,
    Draining = 4
}

/// <summary>
/// Hardware and runtime capabilities advertised by an enrolled node daemon.
/// </summary>
public sealed record NodeCapabilitiesDto(
    string? Os,
    string? Arch,
    int CpuCores,
    ulong RamTotalBytes,
    ulong RamAvailableBytes,
    string? GpuName,
    string? GpuVendor,
    string? ComputeBackend,
    ulong VramTotalBytes,
    ulong VramAvailableBytes,
    ulong NetworkBandwidthBps,
    int MaxConcurrentSessions);

/// <summary>
/// Live resource utilization snapshot reported for an enrolled node.
/// </summary>
public sealed record NodeResourceSnapshotDto(
    double CpuUtilizationPct,
    ulong RamUsedBytes,
    double GpuUtilizationPct,
    ulong VramUsedBytes,
    double GpuTemperatureC,
    ulong NetworkTxBps,
    ulong NetworkRxBps);

/// <summary>
/// Per-worker status entry embedded inside a <see cref="ClusterNodeDto"/>.
/// </summary>
public sealed record NodeWorkerStatusDto(
    string WorkerId,
    string? PipelineId,
    long PipelineGenerationId,
    int ActiveSessions,
    int QueueDepth,
    ulong KvUsedBytes,
    int RestartCount,
    bool Quarantined);

/// <summary>
/// Enrolled cluster node returned by <c>GET /api/v1/nodes</c>.
/// </summary>
public sealed record ClusterNodeDto(
    string NodeId,
    string Name,
    string NodeName,
    string Platform,
    NodeStateV2 State,
    string? TransientState,
    bool Schedulable,
    bool Revoked,
    bool CertificateRevoked,
    bool Quarantined,
    DateTimeOffset EnrolledAtUtc,
    DateTimeOffset StateChangedAtUtc,
    DateTimeOffset? LastHeartbeatUtc,
    long LastHeartbeatSeq,
    int ConsecutiveGoodHeartbeats,
    NodeCapabilitiesDto? Capabilities,
    NodeResourceSnapshotDto? LatestResources,
    IReadOnlyList<NodeWorkerStatusDto>? Workers = null);

/// <summary>
/// Wrapper returned by <c>GET /api/v1/nodes</c>.
/// </summary>
public sealed record NodeListResponse(IReadOnlyList<ClusterNodeDto> Nodes);

/// <summary>
/// Cluster health and capacity summary returned by <c>GET /api/v1/cluster/status</c>.
/// </summary>
public sealed record ClusterStatusDto(
    string Status,
    string Health,
    string SpecVersion,
    int TotalNodes,
    int SchedulableNodes,
    Dictionary<string, int> NodeCountsByState,
    int TotalWorkers,
    int AvailableWorkers,
    int BusyWorkers,
    int ActiveSessions,
    int RegisteredModels);

/// <summary>
/// Node summary returned inside <c>GET /api/v1/cluster/topology</c>.
/// </summary>
public sealed record TopologyNodeDto(
    string NodeId,
    string Name,
    string Platform,
    string State,
    bool Schedulable,
    IReadOnlyList<NodeWorkerStatusDto>? Workers = null);

/// <summary>
/// Worker entry returned inside <c>GET /api/v1/cluster/topology</c>.
/// </summary>
public sealed record TopologyWorkerDto(
    string WorkerId,
    string? Hostname,
    string State,
    string? AssignedRole,
    string? ComputeBackend,
    ulong VramTotalBytes,
    ulong VramAvailableBytes,
    ulong VramUsedBytes,
    double GpuUtilizationPct,
    double CpuUtilizationPct,
    int ActiveSessions,
    DateTimeOffset? LastHeartbeatUtc);

/// <summary>
/// Pipeline stage role and layer range inside a live pipeline.
/// </summary>
public sealed record TopologyStageDto(
    int StageId,
    string WorkerId,
    string Role,
    int StartLayer,
    int EndLayer,
    long EstimatedVramBytes,
    long EstimatedKvBytes);

/// <summary>
/// Live pipeline returned inside <c>GET /api/v1/cluster/topology</c>.
/// </summary>
public sealed record TopologyPipelineDto(
    string SessionId,
    string SessionState,
    long PipelineEpoch,
    string ModelId,
    int TotalLayers,
    long EstimatedTotalVramBytes,
    IReadOnlyList<TopologyStageDto>? Stages = null)
{
    public string StageSummary
    {
        get
        {
            if (Stages is null || Stages.Count == 0)
            {
                return "No stages";
            }

            var parts = new string[Stages.Count];
            for (var i = 0; i < Stages.Count; i++)
            {
                var stage = Stages[i];
                parts[i] = $"{stage.Role}:{stage.WorkerId} [{stage.StartLayer}-{stage.EndLayer}]";
            }
            return string.Join(" -> ", parts);
        }
    }
}

/// <summary>
/// Active session summary inside <c>GET /api/v1/cluster/topology</c>.
/// </summary>
public sealed record TopologyActiveSessionDto(
    string SessionId,
    string ModelId,
    string SessionState);

/// <summary>
/// Response returned by <c>GET /api/v1/cluster/topology</c>.
/// </summary>
public sealed record ClusterTopologyDto(
    IReadOnlyList<TopologyNodeDto> Nodes,
    IReadOnlyList<TopologyWorkerDto> Workers,
    IReadOnlyList<TopologyPipelineDto> Pipelines,
    IReadOnlyList<TopologyActiveSessionDto> ActiveSessions);

/// <summary>
/// Link probe measurement returned by <c>GET /api/v1/cluster/links</c>.
/// </summary>
public sealed record LinkProbeDto(
    string SourceNodeId,
    string TargetNodeId,
    double RttMs,
    double BandwidthMbps,
    double PacketLossPct,
    DateTimeOffset MeasuredAtUtc);

/// <summary>
/// Wrapper returned by <c>GET /api/v1/cluster/links</c>.
/// </summary>
public sealed record LinkListResponse(IReadOnlyList<LinkProbeDto> Links);

/// <summary>
/// Cluster metrics summary returned by <c>GET /api/v1/cluster/metrics</c>.
/// </summary>
public sealed record ClusterMetricsDto(
    DateTimeOffset CapturedAtUtc,
    int TotalWorkers,
    int AvailableWorkers,
    int BusyWorkers,
    int ActiveSessions,
    long TotalVramBytes,
    long UsedVramBytes,
    double AverageGpuUtilizationPct,
    double AverageCpuUtilizationPct,
    long AggregateNetworkTxBps,
    long AggregateNetworkRxBps,
    double TotalThroughputTokensPerSec);

/// <summary>
/// Shared System.Text.Json serialization preset for GPUmesh control-plane REST and WebSocket contracts.
/// </summary>
public static class GpumeshJson
{
    public static JsonSerializerOptions Options { get; } = CreateOptions();

    private static JsonSerializerOptions CreateOptions()
    {
        var options = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            PropertyNameCaseInsensitive = true
        };
        options.Converters.Add(new JsonStringEnumConverter(JsonNamingPolicy.SnakeCaseUpper));
        return options;
    }
}
