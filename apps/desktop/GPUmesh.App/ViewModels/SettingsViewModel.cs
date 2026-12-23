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
    private string _localCacheDirectory = DesktopSettings.CreateDefault().LocalCacheDirectory;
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

    public string LocalCacheDirectory
    {
        get => _localCacheDirectory;
        set => SetProperty(ref _localCacheDirectory, value);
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

    public AsyncRelayCommand StartAgentCommand { get; }

    public AsyncRelayCommand StopAgentCommand { get; }

    public event EventHandler<DesktopSettings>? SettingsLoadedOrSaved;

    private bool CanSave() =>
        IsValidCoordinatorUrl(CoordinatorUrl) &&
        !string.IsNullOrWhiteSpace(DefaultModelId) &&
        DefaultMaxTokens > 0;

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
        var loaded = await _settingsStore.LoadAsync().ConfigureAwait(false);
        _dispatch(() =>
        {
            CoordinatorUrl = loaded.CoordinatorBaseUrl;
            DefaultModelId = loaded.DefaultModelId;
            DefaultMaxTokens = loaded.DefaultMaxTokens;
            DefaultTemperature = loaded.DefaultTemperature;
            LocalCacheDirectory = loaded.LocalCacheDirectory;
            StatusMessage = "Settings loaded.";
        });
        SettingsLoadedOrSaved?.Invoke(this, loaded);
    }

    private async Task SaveAsync()
    {
        var normalizedUrl = CoordinatorUrl.Trim();
        var cacheDir = string.IsNullOrWhiteSpace(LocalCacheDirectory)
            ? DesktopSettings.CreateDefault().LocalCacheDirectory
            : LocalCacheDirectory;

        var settings = new DesktopSettings(
            CoordinatorBaseUrl: normalizedUrl,
            DefaultModelId: DefaultModelId.Trim(),
            DefaultMaxTokens: DefaultMaxTokens,
            DefaultTemperature: DefaultTemperature,
            LocalCacheDirectory: cacheDir);

        await _settingsStore.SaveAsync(settings).ConfigureAwait(false);
        _dispatch(() =>
        {
            CoordinatorUrl = normalizedUrl;
            StatusMessage = "Settings saved.";
        });
        SettingsLoadedOrSaved?.Invoke(this, settings);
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
