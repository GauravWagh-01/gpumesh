using System.Collections.ObjectModel;
using System.Net;
using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;

namespace GPUmesh.App.ViewModels;

/// <summary>
/// ViewModel for the Cluster Monitor tab displaying registered workers, session summaries,
/// and live cluster telemetry snapshots.
/// </summary>
public sealed class ClusterMonitorViewModel : ObservableObject, IAsyncDisposable
{
    private const int MaxTelemetryHistory = 200;

    private readonly ICoordinatorClient _coordinatorClient;
    private readonly TimeSpan _pollInterval;
    private readonly Func<CancellationToken, IAsyncEnumerable<ClusterTelemetrySnapshot>>? _telemetryStreamProvider;
    private readonly Action<Action> _dispatch;
    private readonly SemaphoreSlim _streamLifecycleLock = new(1, 1);

    private CancellationTokenSource? _streamCts;
    private Task? _streamTask;
    private bool _isTelemetryStreaming;
    private string _statusText = "Ready";
    private string _lastUpdatedText = "Never";
    private ClusterTelemetrySnapshot? _latestTelemetry;
    private ClusterStatusDto? _clusterStatus;

    public ClusterMonitorViewModel(
        ICoordinatorClient coordinatorClient,
        TimeSpan? telemetryPollInterval = null,
        Func<CancellationToken, IAsyncEnumerable<ClusterTelemetrySnapshot>>? telemetryStreamProvider = null,
        Action<Action>? dispatch = null)
    {
        ArgumentNullException.ThrowIfNull(coordinatorClient);
        var interval = telemetryPollInterval ?? TimeSpan.FromSeconds(2);
        if (interval <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(telemetryPollInterval), "Poll interval must be positive.");
        }

        _coordinatorClient = coordinatorClient;
        _pollInterval = interval;
        _telemetryStreamProvider = telemetryStreamProvider;
        _dispatch = dispatch ?? (static action => action());

        RefreshCommand = new AsyncRelayCommand(RefreshAsync);
        StartTelemetryStreamCommand = new AsyncRelayCommand(StartTelemetryStreamAsync, () => !IsTelemetryStreaming);
        StopTelemetryStreamCommand = new AsyncRelayCommand(StopTelemetryStreamAsync, () => IsTelemetryStreaming);
    }

    public ObservableCollection<WorkerSnapshot> Workers { get; } = [];

    public ObservableCollection<ClusterNodeDto> Nodes { get; } = [];

    public ObservableCollection<ExecutionSummaryDto> Sessions { get; } = [];

    public ObservableCollection<ClusterTelemetrySnapshot> TelemetryEvents { get; } = [];

    public bool IsTelemetryStreaming
    {
        get => _isTelemetryStreaming;
        private set
        {
            if (SetProperty(ref _isTelemetryStreaming, value))
            {
                StartTelemetryStreamCommand.RaiseCanExecuteChanged();
                StopTelemetryStreamCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public string StatusText
    {
        get => _statusText;
        private set => SetProperty(ref _statusText, value);
    }

    public string LastUpdatedText
    {
        get => _lastUpdatedText;
        private set => SetProperty(ref _lastUpdatedText, value);
    }

    public ClusterTelemetrySnapshot? LatestTelemetry
    {
        get => _latestTelemetry;
        private set => SetProperty(ref _latestTelemetry, value);
    }

    public ClusterStatusDto? ClusterStatus
    {
        get => _clusterStatus;
        private set => SetProperty(ref _clusterStatus, value);
    }

    public AsyncRelayCommand RefreshCommand { get; }

    public AsyncRelayCommand StartTelemetryStreamCommand { get; }

    public AsyncRelayCommand StopTelemetryStreamCommand { get; }

    /// <summary>
    /// Refreshes worker snapshots from the Coordinator and appends an aggregated telemetry snapshot.
    /// </summary>
    public async Task RefreshAsync()
    {
        try
        {
            await RefreshOnceAsync(CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _dispatch(() => StatusText = $"Refresh failed: {ex.Message}");
        }
    }

    /// <summary>
    /// Records or updates a session execution summary in <see cref="Sessions"/>.
    /// </summary>
    public void RecordSessionSummary(ExecutionSummaryDto summary)
    {
        ArgumentNullException.ThrowIfNull(summary);
        _dispatch(() =>
        {
            for (var i = 0; i < Sessions.Count; i++)
            {
                if (string.Equals(Sessions[i].SessionId, summary.SessionId, StringComparison.Ordinal))
                {
                    Sessions[i] = summary;
                    return;
                }
            }

            Sessions.Insert(0, summary);
        });
    }

    public async Task StartTelemetryStreamAsync()
    {
        await _streamLifecycleLock.WaitAsync().ConfigureAwait(false);
        try
        {
            if (_streamTask is { IsCompleted: false })
            {
                return;
            }

            var cts = new CancellationTokenSource();
            _streamCts = cts;
            _dispatch(() =>
            {
                IsTelemetryStreaming = true;
                StatusText = "Streaming telemetry";
            });

            _streamTask = RunTelemetryStreamLoopAsync(cts.Token);
        }
        finally
        {
            _streamLifecycleLock.Release();
        }
    }

    public async Task StopTelemetryStreamAsync()
    {
        Task? streamTask;
        CancellationTokenSource? cts;

        await _streamLifecycleLock.WaitAsync().ConfigureAwait(false);
        try
        {
            streamTask = _streamTask;
            cts = _streamCts;
            _streamTask = null;
            _streamCts = null;

            if (cts is not null)
            {
                await cts.CancelAsync().ConfigureAwait(false);
            }
        }
        finally
        {
            _streamLifecycleLock.Release();
        }

        if (streamTask is not null)
        {
            try
            {
                await streamTask.ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                // Clean stream stop.
            }
        }

        cts?.Dispose();
        _dispatch(() =>
        {
            IsTelemetryStreaming = false;
            StatusText = "Telemetry stopped";
        });
    }

    public async ValueTask DisposeAsync()
    {
        await StopTelemetryStreamAsync().ConfigureAwait(false);
        _streamLifecycleLock.Dispose();
    }

    private async Task RunTelemetryStreamLoopAsync(CancellationToken ct)
    {
        try
        {
            if (_telemetryStreamProvider is not null)
            {
                await foreach (var snapshot in _telemetryStreamProvider(ct).ConfigureAwait(false))
                {
                    ApplyTelemetrySnapshot(snapshot);
                }
                return;
            }

            using var timer = new PeriodicTimer(_pollInterval);
            do
            {
                await RefreshOnceAsync(ct).ConfigureAwait(false);
            }
            while (await timer.WaitForNextTickAsync(ct).ConfigureAwait(false));
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            // Expected on StopTelemetryStreamAsync.
        }
        catch (Exception ex)
        {
            _dispatch(() => StatusText = $"Telemetry error: {ex.Message}");
        }
        finally
        {
            _dispatch(() => IsTelemetryStreaming = false);
        }
    }

    private void ApplyTelemetrySnapshot(ClusterTelemetrySnapshot snapshot) =>
        _dispatch(() => ApplyTelemetrySnapshotOnUi(snapshot));

    private async Task RefreshOnceAsync(CancellationToken ct)
    {
        var workers = await _coordinatorClient.GetWorkersAsync(ct).ConfigureAwait(false);
        var sessions = await _coordinatorClient.GetSessionsAsync(ct).ConfigureAwait(false);
        var nodes = await FetchNodesSafeAsync(ct).ConfigureAwait(false);
        var clusterStatus = await FetchClusterStatusSafeAsync(ct).ConfigureAwait(false);
        var snapshot = BuildTelemetrySnapshot(workers);

        _dispatch(() =>
        {
            ApplyNodesAndStatusOnUi(nodes, clusterStatus);
            ApplyTelemetrySnapshotOnUi(snapshot);
            ApplySessionsOnUi(sessions);
        });
    }

    private async Task<IReadOnlyList<ClusterNodeDto>> FetchNodesSafeAsync(CancellationToken ct)
    {
        try
        {
            return await _coordinatorClient.GetNodesAsync(ct).ConfigureAwait(false);
        }
        catch (HttpRequestException ex) when (ex.StatusCode == HttpStatusCode.NotFound)
        {
            return [];
        }
    }

    private async Task<ClusterStatusDto?> FetchClusterStatusSafeAsync(CancellationToken ct)
    {
        try
        {
            return await _coordinatorClient.GetClusterStatusAsync(ct).ConfigureAwait(false);
        }
        catch (HttpRequestException ex) when (ex.StatusCode == HttpStatusCode.NotFound)
        {
            return null;
        }
    }

    private void ApplyNodesAndStatusOnUi(IReadOnlyList<ClusterNodeDto> nodes, ClusterStatusDto? clusterStatus)
    {
        Nodes.Clear();
        foreach (var node in nodes)
        {
            Nodes.Add(node);
        }

        ClusterStatus = clusterStatus;
    }

    private void ApplyTelemetrySnapshotOnUi(ClusterTelemetrySnapshot snapshot)
    {
        Workers.Clear();
        foreach (var worker in snapshot.Workers)
        {
            Workers.Add(worker);
        }

        TelemetryEvents.Insert(0, snapshot);
        while (TelemetryEvents.Count > MaxTelemetryHistory)
        {
            TelemetryEvents.RemoveAt(TelemetryEvents.Count - 1);
        }

        LatestTelemetry = snapshot;
        LastUpdatedText = snapshot.CapturedAtUtc.ToString("HH:mm:ss 'UTC'");
        StatusText = FormatStatusText(snapshot);
    }

    private void ApplySessionsOnUi(IReadOnlyList<ExecutionSummaryDto> sessions)
    {
        Sessions.Clear();
        foreach (var session in sessions)
        {
            Sessions.Add(session);
        }
    }

    private string FormatStatusText(ClusterTelemetrySnapshot snapshot)
    {
        if (Nodes.Count == 0)
        {
            return $"{snapshot.TotalWorkers} worker(s), {snapshot.ActiveSessions} active session(s)";
        }

        var readyNodes = 0;
        foreach (var node in Nodes)
        {
            if (node.State == NodeStateV2.Ready)
            {
                readyNodes++;
            }
        }

        return $"{Nodes.Count} node(s) ({readyNodes} ready), {snapshot.TotalWorkers} worker(s), {snapshot.ActiveSessions} active session(s)";
    }

    private static ClusterTelemetrySnapshot BuildTelemetrySnapshot(IReadOnlyList<WorkerSnapshot> workers)
    {
        var available = 0;
        var busy = 0;
        var activeSessions = 0;
        ulong totalVram = 0;
        ulong usedVram = 0;
        double sumGpu = 0.0;
        double sumCpu = 0.0;
        ulong aggTx = 0;
        ulong aggRx = 0;

        foreach (var w in workers)
        {
            if (w.State == WorkerState.Available)
            {
                available++;
            }
            else if (w.State == WorkerState.Busy)
            {
                busy++;
            }

            activeSessions += checked((int)w.ActiveSessions);
            totalVram += w.VramTotalBytes;
            usedVram += w.VramUsedBytes;
            sumGpu += w.GpuUtilizationPct;
            sumCpu += w.CpuUtilizationPct;
            aggTx += w.NetworkTxBps;
            aggRx += w.NetworkRxBps;
        }

        var count = workers.Count;
        return new ClusterTelemetrySnapshot(
            CapturedAtUtc: DateTimeOffset.UtcNow,
            TotalWorkers: count,
            AvailableWorkers: available,
            BusyWorkers: busy,
            ActiveSessions: activeSessions,
            TotalVramBytes: totalVram,
            UsedVramBytes: usedVram,
            AverageGpuUtilizationPct: count > 0 ? sumGpu / count : 0.0,
            AverageCpuUtilizationPct: count > 0 ? sumCpu / count : 0.0,
            AggregateNetworkTxBps: aggTx,
            AggregateNetworkRxBps: aggRx,
            Workers: workers);
    }
}
