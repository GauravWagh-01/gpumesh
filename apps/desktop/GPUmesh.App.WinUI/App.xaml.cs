using GPUmesh.Agent;
using GPUmesh.App.ViewModels;
using GPUmesh.Hardware;
using GPUmesh.Network.Clients;
using GPUmesh.Runtime;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace GPUmesh.App.WinUI;

/// <summary>
/// WinUI 3 application entry point for GPUmesh Desktop (v2.1).
/// Wires settings persistence, Coordinator REST/WebSocket transport, local hardware probing,
/// worker-agent supervision, and MVVM ViewModels. Strictly performs NO client-side tokenization (ADR-013).
/// </summary>
public partial class App : Application
{
    private HttpClient? _httpClient;
    private WorkerAgentSupervisor? _agentSupervisor;
    private ClusterMonitorViewModel? _clusterViewModel;
    private MainWindow? _mainWindow;

    public App()
    {
        InitializeComponent();
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        var dispatcherQueue = DispatcherQueue.GetForCurrentThread();
        void DispatchToUi(Action action)
        {
            if (dispatcherQueue is null || dispatcherQueue.HasThreadAccess)
            {
                action();
                return;
            }

            _ = dispatcherQueue.TryEnqueue(() => action());
        }

        var appDataRoot = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "GPUmesh");
        var settingsPath = Path.Combine(appDataRoot, "settings.json");
        var chatsPath = Path.Combine(appDataRoot, "chats");

        var settingsStore = new JsonFileSettingsStore(settingsPath);
        var chatHistoryStore = new JsonChatHistoryStore(chatsPath);
        var settings = LoadInitialSettings(settingsStore).Normalize();
        var coordinatorUri = ResolveCoordinatorUri(settings.CoordinatorBaseUrl);

        _httpClient = new HttpClient();
        var coordinatorClient = new CoordinatorClient(_httpClient, coordinatorUri, settings.BearerToken);
        var streamController = new SessionStreamController(coordinatorClient);
        var hardwareProbe = new SystemHardwareProbe();
        var workerAgentClient = new HttpWorkerAgentClient(_httpClient, coordinatorUri);

        _agentSupervisor = new WorkerAgentSupervisor(
            hardwareProbe: hardwareProbe,
            agentClient: workerAgentClient,
            options: new WorkerAgentOptions
            {
                WorkerId = string.IsNullOrWhiteSpace(settings.WorkerId) ? Environment.MachineName : settings.WorkerId,
                P2pPort = settings.WorkerP2pPort,
                MaxConcurrentSessions = settings.WorkerMaxConcurrentSessions,
                StagingDirectory = settings.LocalCacheDirectory,
                BearerToken = string.IsNullOrWhiteSpace(settings.BearerToken) ? null : settings.BearerToken
            },
            coordinatorClient: coordinatorClient);

        var promptViewModel = new PromptWorkspaceViewModel(
            streamController,
            DispatchToUi,
            chatHistoryStore,
            coordinatorClient,
            hardwareProbe.DiscoverSelectableGpus);
        promptViewModel.ApplyDefaults(settings);

        _clusterViewModel = new ClusterMonitorViewModel(coordinatorClient, dispatch: DispatchToUi);

        var settingsViewModel = new SettingsViewModel(settingsStore, _agentSupervisor, DispatchToUi);
        settingsViewModel.ApplySettings(settings);
        settingsViewModel.SettingsLoadedOrSaved += (_, updated) =>
        {
            if (TryResolveCoordinatorUri(updated.CoordinatorBaseUrl, out var resolvedUri))
            {
                coordinatorClient.UpdateBaseAddress(resolvedUri);
                workerAgentClient.UpdateBaseAddress(resolvedUri);
            }
            coordinatorClient.UpdateBearerToken(updated.BearerToken);

            DispatchToUi(() => promptViewModel.ApplyDefaults(updated));
        };

        _mainWindow = new MainWindow(promptViewModel, _clusterViewModel, settingsViewModel);
        _mainWindow.Closed += OnMainWindowClosed;
        _mainWindow.Activate();

        _ = promptViewModel.LoadConversationsCommand.ExecuteAsync();
        _ = promptViewModel.RefreshModelsCommand.ExecuteAsync();

        if (settings.AutoStartWorkerAgent)
        {
            _ = settingsViewModel.StartAgentCommand.ExecuteAsync();
        }

        if (settings.AutoStartTelemetry)
        {
            _ = _clusterViewModel.StartTelemetryStreamCommand.ExecuteAsync();
        }
    }

    private void OnMainWindowClosed(object sender, WindowEventArgs args)
    {
        var clusterViewModel = _clusterViewModel;
        var agentSupervisor = _agentSupervisor;
        var httpClient = _httpClient;

        _clusterViewModel = null;
        _agentSupervisor = null;
        _httpClient = null;
        _mainWindow = null;

        _ = Task.Run(async () =>
        {
            try
            {
                if (clusterViewModel is not null)
                {
                    await clusterViewModel.DisposeAsync().ConfigureAwait(false);
                }

                if (agentSupervisor is not null)
                {
                    await agentSupervisor.DisposeAsync().ConfigureAwait(false);
                }
            }
            catch
            {
                // Best-effort cleanup during window shutdown.
            }
            finally
            {
                httpClient?.Dispose();
            }
        });
    }

    private static DesktopSettings LoadInitialSettings(ISettingsStore settingsStore)
    {
        try
        {
            return Task.Run(() => settingsStore.LoadAsync()).GetAwaiter().GetResult();
        }
        catch
        {
            return DesktopSettings.CreateDefault();
        }
    }

    private static Uri ResolveCoordinatorUri(string? configuredUrl) =>
        TryResolveCoordinatorUri(configuredUrl, out var parsed)
            ? parsed
            : new Uri(DesktopSettings.CreateDefault().CoordinatorBaseUrl);

    private static bool TryResolveCoordinatorUri(string? configuredUrl, out Uri resolvedUri)
    {
        if (!string.IsNullOrWhiteSpace(configuredUrl) &&
            Uri.TryCreate(configuredUrl.Trim(), UriKind.Absolute, out var parsed) &&
            (parsed.Scheme.Equals(Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) ||
             parsed.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)))
        {
            resolvedUri = parsed;
            return true;
        }

        resolvedUri = null!;
        return false;
    }
}
