using GPUmesh.Hardware;
using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;
using GPUmesh.Security;

namespace GPUmesh.Agent;

/// <summary>
/// Supervises the local desktop worker lifecycle: hardware probing, bearer token preparation,
/// worker registration, periodic heartbeat telemetry, and HMAC-verified model manifest staging.
/// </summary>
public sealed class WorkerAgentSupervisor : IAsyncDisposable
{
    private readonly IHardwareProbe _hardwareProbe;
    private readonly IWorkerAgentClient _agentClient;
    private readonly IManifestVerifier? _manifestVerifier;
    private readonly ICoordinatorClient? _coordinatorClient;
    private readonly Lock _gate = new();
    private readonly SemaphoreSlim _lifecycleLock = new(1, 1);
    private readonly HashSet<string> _stagedModels = new(StringComparer.Ordinal);

    private AgentStatus _status = AgentStatus.Stopped;
    private bool _isRegistered;
    private HostHardwareSnapshot? _lastHardwareSnapshot;
    private WorkerSnapshot? _lastWorkerSnapshot;
    private DateTimeOffset? _lastHeartbeatUtc;
    private long _heartbeatCount;
    private string? _lastError;
    private CancellationTokenSource? _loopCts;
    private Task? _loopTask;

    public WorkerAgentSupervisor(
        IHardwareProbe hardwareProbe,
        IWorkerAgentClient agentClient,
        IManifestVerifier? manifestVerifier = null,
        WorkerAgentOptions? options = null,
        ICoordinatorClient? coordinatorClient = null)
    {
        ArgumentNullException.ThrowIfNull(hardwareProbe);
        ArgumentNullException.ThrowIfNull(agentClient);

        _hardwareProbe = hardwareProbe;
        _agentClient = agentClient;
        _manifestVerifier = manifestVerifier;
        _coordinatorClient = coordinatorClient;
        Options = options ?? new WorkerAgentOptions();

        if (string.IsNullOrWhiteSpace(Options.WorkerId))
        {
            throw new ArgumentException("WorkerId must not be empty.", nameof(options));
        }

        if (Options.HeartbeatInterval <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(options), "HeartbeatInterval must be greater than zero.");
        }

        BearerToken = string.IsNullOrWhiteSpace(Options.BearerToken)
            ? WorkerTokenAuth.GenerateBearerToken()
            : Options.BearerToken;
    }

    public WorkerAgentOptions Options { get; }

    public string BearerToken { get; }

    public AgentStatus Status
    {
        get
        {
            lock (_gate)
            {
                return _status;
            }
        }
    }

    public bool IsRegistered
    {
        get
        {
            lock (_gate)
            {
                return _isRegistered;
            }
        }
    }

    public HostHardwareSnapshot? LastHardwareSnapshot
    {
        get
        {
            lock (_gate)
            {
                return _lastHardwareSnapshot;
            }
        }
    }

    public WorkerSnapshot? LastWorkerSnapshot
    {
        get
        {
            lock (_gate)
            {
                return _lastWorkerSnapshot;
            }
        }
    }

    public DateTimeOffset? LastHeartbeatUtc
    {
        get
        {
            lock (_gate)
            {
                return _lastHeartbeatUtc;
            }
        }
    }

    public long HeartbeatCount => Interlocked.Read(ref _heartbeatCount);

    public string? LastError
    {
        get
        {
            lock (_gate)
            {
                return _lastError;
            }
        }
    }

    public IReadOnlyCollection<string> StagedModels
    {
        get
        {
            lock (_gate)
            {
                return _stagedModels.ToArray();
            }
        }
    }

    public event EventHandler<AgentStatus>? StatusChanged;

    public event EventHandler<WorkerSnapshot>? HeartbeatSent;

    /// <summary>
    /// Validates an incoming or configured bearer token using constant-time verification.
    /// </summary>
    public bool ValidateBearerToken(string? providedToken) =>
        WorkerTokenAuth.VerifyBearerToken(providedToken, BearerToken);

    /// <summary>
    /// Builds a Coordinator registration payload from the given host hardware snapshot.
    /// </summary>
    public WorkerRegistrationPayload BuildRegistrationPayload(HostHardwareSnapshot hardware)
    {
        ArgumentNullException.ThrowIfNull(hardware);

        var (vramTotal, vramFree, _) = AggregateGpuMetrics(hardware.Gpus);
        var vramUsed = vramTotal >= vramFree ? vramTotal - vramFree : 0UL;
        var ramUsed = hardware.TotalRamBytes >= hardware.AvailableRamBytes
            ? hardware.TotalRamBytes - hardware.AvailableRamBytes
            : 0UL;

        var backend = ResolveComputeBackend(hardware.Gpus);

        return new WorkerRegistrationPayload(
            WorkerId: Options.WorkerId,
            Hostname: hardware.Hostname,
            OsDescription: hardware.OsDescription,
            CpuCores: hardware.CpuCores,
            State: WorkerState.Available,
            ComputeBackend: backend,
            VramTotalBytes: vramTotal,
            VramAvailableBytes: vramFree,
            VramUsedBytes: vramUsed,
            RamTotalBytes: hardware.TotalRamBytes,
            RamAvailableBytes: hardware.AvailableRamBytes,
            RamUsedBytes: ramUsed,
            ActiveSessions: 0,
            MaxConcurrentSessions: Math.Max(1, Options.MaxConcurrentSessions),
            P2pHost: hardware.Hostname,
            P2pPort: Options.P2pPort,
            LastHeartbeatUtc: DateTimeOffset.UtcNow);
    }

    /// <summary>
    /// Builds a periodic heartbeat telemetry payload from the given host hardware snapshot.
    /// </summary>
    public WorkerHeartbeatPayload BuildHeartbeatPayload(
        HostHardwareSnapshot hardware,
        WorkerState state = WorkerState.Available)
    {
        ArgumentNullException.ThrowIfNull(hardware);

        var (vramTotal, vramFree, avgGpuUtil) = AggregateGpuMetrics(hardware.Gpus);
        var vramUsed = vramTotal >= vramFree ? vramTotal - vramFree : 0UL;

        return new WorkerHeartbeatPayload(
            WorkerId: Options.WorkerId,
            State: state,
            CpuUtilizationPct: 0.0,
            GpuUtilizationPct: avgGpuUtil,
            VramTotalBytes: vramTotal,
            VramUsedBytes: vramUsed,
            RamTotalBytes: hardware.TotalRamBytes,
            RamAvailableBytes: hardware.AvailableRamBytes,
            ActiveSessions: 0,
            TimestampUtc: DateTimeOffset.UtcNow);
    }

    /// <summary>
    /// Probes local hardware, validates the worker bearer token if configured, and registers with the Coordinator.
    /// </summary>
    public async Task<WorkerSnapshot> RegisterAsync(CancellationToken ct = default)
    {
        TransitionStatus(AgentStatus.Registering);

        try
        {
            if (!string.IsNullOrEmpty(Options.ExpectedBearerToken) &&
                !WorkerTokenAuth.VerifyBearerToken(BearerToken, Options.ExpectedBearerToken))
            {
                throw new UnauthorizedAccessException("Worker bearer token failed constant-time validation.");
            }

            var hardware = _hardwareProbe.CaptureSnapshot();
            var payload = BuildRegistrationPayload(hardware);
            var registered = await _agentClient.RegisterWorkerAsync(payload, BearerToken, ct).ConfigureAwait(false);

            lock (_gate)
            {
                _lastHardwareSnapshot = hardware;
                _lastWorkerSnapshot = registered;
                _isRegistered = true;
                _lastError = null;
            }

            return registered;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            RecordError(ex.Message);
            TransitionStatus(AgentStatus.Error);
            throw;
        }
    }

    /// <summary>
    /// Captures a fresh hardware snapshot and sends one heartbeat telemetry update to the Coordinator.
    /// </summary>
    public async Task<WorkerSnapshot> SendHeartbeatOnceAsync(CancellationToken ct = default)
    {
        var hardware = _hardwareProbe.CaptureSnapshot();
        var payload = BuildHeartbeatPayload(hardware);
        var updated = await _agentClient.SendHeartbeatAsync(Options.WorkerId, payload, BearerToken, ct)
            .ConfigureAwait(false);
        var now = DateTimeOffset.UtcNow;

        lock (_gate)
        {
            _lastHardwareSnapshot = hardware;
            _lastWorkerSnapshot = updated;
            _lastHeartbeatUtc = now;
            _lastError = null;
        }

        Interlocked.Increment(ref _heartbeatCount);
        HeartbeatSent?.Invoke(this, updated);
        return updated;
    }

    /// <summary>
    /// Queries the optional <see cref="ICoordinatorClient"/> for cluster worker snapshots.
    /// </summary>
    public Task<IReadOnlyList<WorkerSnapshot>> FetchClusterWorkersAsync(CancellationToken ct = default)
    {
        if (_coordinatorClient is null)
        {
            return Task.FromResult<IReadOnlyList<WorkerSnapshot>>([]);
        }

        return _coordinatorClient.GetWorkersAsync(ct);
    }

    /// <summary>
    /// Registers the local worker and starts the periodic background heartbeat loop.
    /// </summary>
    public async Task StartAsync(CancellationToken ct = default)
    {
        await _lifecycleLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            if (_loopTask is { IsCompleted: false })
            {
                return;
            }

            TransitionStatus(AgentStatus.Starting);
            await RegisterAsync(ct).ConfigureAwait(false);

            var loopCts = new CancellationTokenSource();
            _loopCts = loopCts;
            TransitionStatus(AgentStatus.Running);
            _loopTask = RunHeartbeatLoopAsync(loopCts.Token);
        }
        finally
        {
            _lifecycleLock.Release();
        }
    }

    /// <summary>
    /// Stops the periodic heartbeat loop and waits for clean shutdown.
    /// </summary>
    public async Task StopAsync(CancellationToken ct = default)
    {
        Task? loopTask;
        CancellationTokenSource? loopCts;

        await _lifecycleLock.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            loopTask = _loopTask;
            loopCts = _loopCts;
            _loopTask = null;
            _loopCts = null;

            if (loopTask is null)
            {
                TransitionStatus(AgentStatus.Stopped);
                return;
            }

            TransitionStatus(AgentStatus.Stopping);
            if (loopCts is not null)
            {
                await loopCts.CancelAsync().ConfigureAwait(false);
            }
        }
        finally
        {
            _lifecycleLock.Release();
        }

        try
        {
            await loopTask.WaitAsync(ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Clean shutdown cancellation.
        }
        finally
        {
            loopCts?.Dispose();
            TransitionStatus(AgentStatus.Stopped);
        }
    }

    /// <summary>
    /// Verifies a model manifest's HMAC-SHA256 signature (and optional artifact SHA-256 digest)
    /// before staging the manifest locally. Tampered or unsigned manifests are rejected without staging.
    /// </summary>
    public async Task<ManifestStagingResult> VerifyAndStageManifestAsync(
        string modelId,
        ReadOnlyMemory<byte> manifestBytes,
        string signatureHex,
        ReadOnlyMemory<byte>? artifactBytes = null,
        string? expectedArtifactSha256Hex = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        ct.ThrowIfCancellationRequested();

        var manifestSha256 = ArtifactIntegrity.ComputeSha256Hex(manifestBytes.Span);

        if (_manifestVerifier is null)
        {
            return new ManifestStagingResult(
                Verified: false,
                ModelId: modelId,
                ManifestSha256Hex: manifestSha256,
                StagedManifestPath: null,
                FailureReason: "No manifest verifier is configured.");
        }

        if (!_manifestVerifier.VerifyManifest(manifestBytes.Span, signatureHex))
        {
            return new ManifestStagingResult(
                Verified: false,
                ModelId: modelId,
                ManifestSha256Hex: manifestSha256,
                StagedManifestPath: null,
                FailureReason: "Manifest HMAC signature verification failed.");
        }

        if (artifactBytes.HasValue && !string.IsNullOrWhiteSpace(expectedArtifactSha256Hex) &&
            !ArtifactIntegrity.VerifySha256Hex(artifactBytes.Value.Span, expectedArtifactSha256Hex))
        {
            return new ManifestStagingResult(
                Verified: false,
                ModelId: modelId,
                ManifestSha256Hex: manifestSha256,
                StagedManifestPath: null,
                FailureReason: "Artifact SHA-256 integrity verification failed.");
        }

        string? stagedPath = null;
        if (!string.IsNullOrWhiteSpace(Options.StagingDirectory))
        {
            var safeModelFile = SanitizeFileNameSegment(modelId) + ".manifest.json";
            var stagingDir = Path.GetFullPath(Options.StagingDirectory);
            Directory.CreateDirectory(stagingDir);
            stagedPath = Path.Combine(stagingDir, safeModelFile);

            var tempPath = Path.Combine(stagingDir, $"{safeModelFile}.{Guid.NewGuid():N}.tmp");
            try
            {
                await File.WriteAllBytesAsync(tempPath, manifestBytes.ToArray(), ct).ConfigureAwait(false);
                File.Move(tempPath, stagedPath, overwrite: true);
            }
            catch
            {
                TryDeleteFile(tempPath);
                throw;
            }
        }

        lock (_gate)
        {
            _stagedModels.Add(modelId);
        }

        return new ManifestStagingResult(
            Verified: true,
            ModelId: modelId,
            ManifestSha256Hex: manifestSha256,
            StagedManifestPath: stagedPath,
            FailureReason: null);
    }

    public async ValueTask DisposeAsync()
    {
        await StopAsync().ConfigureAwait(false);
        _lifecycleLock.Dispose();
    }

    private async Task RunHeartbeatLoopAsync(CancellationToken ct)
    {
        using var timer = new PeriodicTimer(Options.HeartbeatInterval);
        try
        {
            while (await timer.WaitForNextTickAsync(ct).ConfigureAwait(false))
            {
                try
                {
                    await SendHeartbeatOnceAsync(ct).ConfigureAwait(false);
                    if (Status == AgentStatus.Error)
                    {
                        TransitionStatus(AgentStatus.Running);
                    }
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    RecordError(ex.Message);
                    TransitionStatus(AgentStatus.Error);
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Expected on StopAsync.
        }
    }

    private string ResolveComputeBackend(IReadOnlyList<GpuDeviceInfo> gpus)
    {
        if (!string.Equals(Options.ComputeBackend, "auto", StringComparison.OrdinalIgnoreCase))
        {
            return Options.ComputeBackend;
        }

        return gpus.Count > 0 ? "cuda" : "cpu";
    }

    private static (ulong TotalVramBytes, ulong FreeVramBytes, double AverageGpuUtil) AggregateGpuMetrics(
        IReadOnlyList<GpuDeviceInfo> gpus)
    {
        if (gpus.Count == 0)
        {
            return (0UL, 0UL, 0.0);
        }

        ulong totalVram = 0;
        ulong freeVram = 0;
        double sumUtil = 0.0;

        foreach (var gpu in gpus)
        {
            totalVram += gpu.TotalVramBytes;
            freeVram += gpu.FreeVramBytes;
            sumUtil += gpu.UtilizationPercent;
        }

        return (totalVram, freeVram, sumUtil / gpus.Count);
    }

    private void TransitionStatus(AgentStatus nextStatus)
    {
        bool changed;
        lock (_gate)
        {
            changed = _status != nextStatus;
            _status = nextStatus;
        }

        if (changed)
        {
            StatusChanged?.Invoke(this, nextStatus);
        }
    }

    private void RecordError(string errorMessage)
    {
        lock (_gate)
        {
            _lastError = errorMessage;
        }
    }

    private static string SanitizeFileNameSegment(string value)
    {
        var invalid = Path.GetInvalidFileNameChars();
        var chars = value.Select(c => Array.IndexOf(invalid, c) >= 0 || c == '/' || c == '\\' ? '_' : c).ToArray();
        return new string(chars);
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
