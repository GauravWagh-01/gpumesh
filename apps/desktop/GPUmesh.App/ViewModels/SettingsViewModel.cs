using GPUmesh.Agent;
using GPUmesh.Network.Models;
using GPUmesh.Runtime;

namespace GPUmesh.App.ViewModels;

/// <summary>
/// ViewModel for the Settings tab: manages persisted <see cref="DesktopSettings"/> via <see cref="ISettingsStore"/>
/// and exposes local <see cref="WorkerAgentSupervisor"/> start/stop/status controls.
/// </summary>
public sealed class SettingsViewModel : ObservableObject
{
    private readonly ISettingsStore _settingsStore;
    private readonly WorkerAgentSupervisor? _agentSupervisor;
    private readonly Action<Action> _dispatch;

    private string _coordinatorUrl = "http://127.0.0.1:8080";
    private string _defaultModelId = "default";
    private int _defaultMaxTokens = 512;
    private float _defaultTemperature = 0.7f;
    private float _defaultTopP = 0.9f;
    private int _defaultTopK = 40;
    private string _defaultStopSequences = string.Empty;
    private string _bearerToken = string.Empty;
    private string _localCacheDirectory = DesktopSettings.CreateDefault().LocalCacheDirectory;
    private string _workerId = Environment.MachineName;
    private int _workerP2pPort = 5000;
    private int _workerMaxConcurrentSessions = 2;
    private bool _autoStartWorkerAgent;
    private bool _autoStartTelemetry;
    private string _preferredGpuBackend = "auto";
    private int _preferredMainGpu = -1;
    private int _preferredGpuLayers = -1;
    private string _statusMessage = "Ready";
    private AgentStatus _agentStatus = AgentStatus.Stopped;
    private string _agentStatusText = "Stopped";
    private bool _isAgentRunning;
    private long _agentHeartbeatCount;

    public SettingsViewModel(
        ISettingsStore settingsStore,
        WorkerAgentSupervisor? agentSupervisor = null,
        Action<Action>? dispatch = null)
    {
        ArgumentNullException.ThrowIfNull(settingsStore);
        _settingsStore = settingsStore;
        _agentSupervisor = agentSupervisor;
        _dispatch = dispatch ?? (static action => action());

        SaveCommand = new AsyncRelayCommand(SaveAsync, CanSave);
        LoadCommand = new AsyncRelayCommand(LoadAsync);
        ResetDefaultsCommand = new AsyncRelayCommand(ResetDefaultsAsync);
        StartAgentCommand = new AsyncRelayCommand(StartAgentAsync, CanStartAgent);
        StopAgentCommand = new AsyncRelayCommand(StopAgentAsync, CanStopAgent);

        if (_agentSupervisor is not null)
        {
            _agentSupervisor.StatusChanged += OnAgentStatusChanged;
            _agentSupervisor.HeartbeatSent += OnAgentHeartbeatSent;
            SyncAgentState();
        }
    }

    public string CoordinatorUrl
    {
        get => _coordinatorUrl;
        set
        {
            if (SetProperty(ref _coordinatorUrl, value))
            {
                SaveCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public string DefaultModelId
    {
        get => _defaultModelId;
        set
        {
            if (SetProperty(ref _defaultModelId, value))
            {
                SaveCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public int DefaultMaxTokens
    {
        get => _defaultMaxTokens;
        set
        {
            if (SetProperty(ref _defaultMaxTokens, value))
            {
                SaveCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public float DefaultTemperature
    {
        get => _defaultTemperature;
        set => SetProperty(ref _defaultTemperature, value);
    }

    public float DefaultTopP
    {
        get => _defaultTopP;
        set => SetProperty(ref _defaultTopP, value);
    }

    public int DefaultTopK
    {
        get => _defaultTopK;
        set => SetProperty(ref _defaultTopK, value);
    }

    public string DefaultStopSequences
    {
        get => _defaultStopSequences;
        set => SetProperty(ref _defaultStopSequences, value);
    }

    public string BearerToken
    {
        get => _bearerToken;
        set => SetProperty(ref _bearerToken, value);
    }

    public string LocalCacheDirectory
    {
        get => _localCacheDirectory;
        set => SetProperty(ref _localCacheDirectory, value);
    }

    public string WorkerId
    {
        get => _workerId;
        set
        {
            if (SetProperty(ref _workerId, value))
            {
                SaveCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public int WorkerP2pPort
    {
        get => _workerP2pPort;
        set
        {
            if (SetProperty(ref _workerP2pPort, value))
            {
                SaveCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public int WorkerMaxConcurrentSessions
    {
        get => _workerMaxConcurrentSessions;
        set
        {
            if (SetProperty(ref _workerMaxConcurrentSessions, value))
            {
                SaveCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public bool AutoStartWorkerAgent
    {
        get => _autoStartWorkerAgent;
        set => SetProperty(ref _autoStartWorkerAgent, value);
    }

    public bool AutoStartTelemetry
    {
        get => _autoStartTelemetry;
        set => SetProperty(ref _autoStartTelemetry, value);
    }

    public string StatusMessage
    {
        get => _statusMessage;
        private set => SetProperty(ref _statusMessage, value);
    }

    public bool HasAgentSupervisor => _agentSupervisor is not null;

    public AgentStatus AgentStatus
    {
        get => _agentStatus;
        private set
        {
            if (SetProperty(ref _agentStatus, value))
            {
                IsAgentRunning = value is AgentStatus.Running or AgentStatus.Starting or AgentStatus.Registering;
                AgentStatusText = value.ToString();
                StartAgentCommand.RaiseCanExecuteChanged();
                StopAgentCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public string AgentStatusText
    {
        get => _agentStatusText;
        private set => SetProperty(ref _agentStatusText, value);
    }

    public bool IsAgentRunning
    {
        get => _isAgentRunning;
        private set => SetProperty(ref _isAgentRunning, value);
    }

    public long AgentHeartbeatCount
    {
        get => _agentHeartbeatCount;
        private set => SetProperty(ref _agentHeartbeatCount, value);
    }

    public AsyncRelayCommand SaveCommand { get; }

    public AsyncRelayCommand LoadCommand { get; }

    public AsyncRelayCommand ResetDefaultsCommand { get; }

    public AsyncRelayCommand StartAgentCommand { get; }

    public AsyncRelayCommand StopAgentCommand { get; }

    public event EventHandler<DesktopSettings>? SettingsLoadedOrSaved;

    /// <summary>
    /// Populates all bound ViewModel properties from a <see cref="DesktopSettings"/> instance.
    /// </summary>
    public void ApplySettings(DesktopSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        var normalized = settings.Normalize();
        CoordinatorUrl = normalized.CoordinatorBaseUrl;
        DefaultModelId = normalized.DefaultModelId;
        DefaultMaxTokens = normalized.DefaultMaxTokens;
        DefaultTemperature = normalized.DefaultTemperature;
        DefaultTopP = normalized.DefaultTopP;
        DefaultTopK = normalized.DefaultTopK;
        DefaultStopSequences = normalized.DefaultStopSequences;
        BearerToken = normalized.BearerToken;
        LocalCacheDirectory = normalized.LocalCacheDirectory;
        WorkerId = normalized.WorkerId;
        WorkerP2pPort = normalized.WorkerP2pPort;
        WorkerMaxConcurrentSessions = normalized.WorkerMaxConcurrentSessions;
        AutoStartWorkerAgent = normalized.AutoStartWorkerAgent;
        AutoStartTelemetry = normalized.AutoStartTelemetry;
        _preferredGpuBackend = normalized.PreferredGpuBackend;
        _preferredMainGpu = normalized.PreferredMainGpu;
        _preferredGpuLayers = normalized.PreferredGpuLayers;
        OnPropertyChanged(nameof(PreferredGpuBackend));
        OnPropertyChanged(nameof(PreferredMainGpu));
        OnPropertyChanged(nameof(PreferredGpuLayers));
    }

    public string PreferredGpuBackend
    {
        get => _preferredGpuBackend;
        set => SetProperty(ref _preferredGpuBackend, string.IsNullOrWhiteSpace(value) ? "auto" : value.Trim().ToLowerInvariant());
    }

    public int PreferredMainGpu
    {
        get => _preferredMainGpu;
        set => SetProperty(ref _preferredMainGpu, value);
    }

    public int PreferredGpuLayers
    {
        get => _preferredGpuLayers;
        set => SetProperty(ref _preferredGpuLayers, value);
    }

    private bool CanSave() =>
        IsValidCoordinatorUrl(CoordinatorUrl) &&
        !string.IsNullOrWhiteSpace(DefaultModelId) &&
        DefaultMaxTokens > 0 &&
        WorkerP2pPort is >= 1 and <= 65535 &&
        WorkerMaxConcurrentSessions > 0;

    private static bool IsValidCoordinatorUrl(string? url) =>
        !string.IsNullOrWhiteSpace(url) &&
        Uri.TryCreate(url.Trim(), UriKind.Absolute, out var parsed) &&
        (parsed.Scheme.Equals(Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) ||
         parsed.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase));

    private bool CanStartAgent() =>
        _agentSupervisor is not null &&
        AgentStatus is AgentStatus.Stopped or AgentStatus.Error;

    private bool CanStopAgent() =>
        _agentSupervisor is not null &&
        AgentStatus is AgentStatus.Running or AgentStatus.Starting or AgentStatus.Registering;

    private async Task LoadAsync()
    {
        var loaded = (await _settingsStore.LoadAsync().ConfigureAwait(false)).Normalize();
        _dispatch(() =>
        {
            ApplySettings(loaded);
            StatusMessage = "Settings loaded.";
        });
        SettingsLoadedOrSaved?.Invoke(this, loaded);
    }

    private async Task SaveAsync()
    {
        var defaults = DesktopSettings.CreateDefault();
        var normalizedUrl = CoordinatorUrl.Trim();
        var cacheDir = string.IsNullOrWhiteSpace(LocalCacheDirectory)
            ? defaults.LocalCacheDirectory
            : LocalCacheDirectory.Trim();

        var settings = new DesktopSettings(
            CoordinatorBaseUrl: normalizedUrl,
            DefaultModelId: DefaultModelId.Trim(),
            DefaultMaxTokens: DefaultMaxTokens,
            DefaultTemperature: DefaultTemperature,
            LocalCacheDirectory: cacheDir,
            DefaultTopP: DefaultTopP,
            DefaultTopK: DefaultTopK,
            DefaultStopSequences: DefaultStopSequences ?? string.Empty,
            BearerToken: BearerToken?.Trim() ?? string.Empty,
            WorkerId: string.IsNullOrWhiteSpace(WorkerId) ? defaults.WorkerId : WorkerId.Trim(),
            WorkerP2pPort: WorkerP2pPort,
            WorkerMaxConcurrentSessions: WorkerMaxConcurrentSessions,
            AutoStartWorkerAgent: AutoStartWorkerAgent,
            AutoStartTelemetry: AutoStartTelemetry,
            PreferredGpuBackend: PreferredGpuBackend,
            PreferredMainGpu: PreferredMainGpu,
            PreferredGpuLayers: PreferredGpuLayers).Normalize();

        await _settingsStore.SaveAsync(settings).ConfigureAwait(false);
        _dispatch(() =>
        {
            ApplySettings(settings);
            StatusMessage = "Settings saved.";
        });
        SettingsLoadedOrSaved?.Invoke(this, settings);
    }

    private async Task ResetDefaultsAsync()
    {
        var defaults = DesktopSettings.CreateDefault();
        await _settingsStore.SaveAsync(defaults).ConfigureAwait(false);
        _dispatch(() =>
        {
            ApplySettings(defaults);
            StatusMessage = "Restored default settings.";
        });
        SettingsLoadedOrSaved?.Invoke(this, defaults);
    }

    private async Task StartAgentAsync()
    {
        if (_agentSupervisor is null)
        {
            return;
        }

        try
        {
            await _agentSupervisor.StartAsync().ConfigureAwait(false);
            SyncAgentState();
            _dispatch(() => StatusMessage = "Local worker agent started.");
        }
        catch (Exception ex)
        {
            SyncAgentState();
            _dispatch(() => StatusMessage = $"Agent start failed: {ex.Message}");
        }
    }

    private async Task StopAgentAsync()
    {
        if (_agentSupervisor is null)
        {
            return;
        }

        await _agentSupervisor.StopAsync().ConfigureAwait(false);
        SyncAgentState();
        _dispatch(() => StatusMessage = "Local worker agent stopped.");
    }

    private void OnAgentStatusChanged(object? sender, AgentStatus status) => SyncAgentState();

    private void OnAgentHeartbeatSent(object? sender, WorkerSnapshot snapshot) => SyncAgentState();

    private void SyncAgentState()
    {
        if (_agentSupervisor is null)
        {
            return;
        }

        _dispatch(() =>
        {
            AgentStatus = _agentSupervisor.Status;
            AgentHeartbeatCount = _agentSupervisor.HeartbeatCount;
            if (!string.IsNullOrEmpty(_agentSupervisor.LastError))
            {
                AgentStatusText = $"{_agentSupervisor.Status}: {_agentSupervisor.LastError}";
            }
            else
            {
                AgentStatusText = _agentSupervisor.Status.ToString();
            }
        });
    }
}
