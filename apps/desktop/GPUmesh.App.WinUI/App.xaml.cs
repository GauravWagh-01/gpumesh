using GPUmesh.Agent;
using GPUmesh.App.ViewModels;
using GPUmesh.Hardware;
using GPUmesh.Network.Clients;
using GPUmesh.Runtime;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace GPUmesh.App.WinUI;

/// <summary>
/// WinUI 3 application entry point for GPUmesh Desktop (v1.2-frozen).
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

        var settingsPath = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "GPUmesh",
            "settings.json");

        var settingsStore = new JsonFileSettingsStore(settingsPath);
        var settings = LoadInitialSettings(settingsStore);
        var coordinatorUri = ResolveCoordinatorUri(settings.CoordinatorBaseUrl);

        _httpClient = new HttpClient();
        var coordinatorClient = new CoordinatorClient(_httpClient, coordinatorUri);
        var streamController = new SessionStreamController(coordinatorClient);
        var hardwareProbe = new SystemHardwareProbe();
        var workerAgentClient = new HttpWorkerAgentClient(_httpClient, coordinatorUri);

        _agentSupervisor = new WorkerAgentSupervisor(
            hardwareProbe: hardwareProbe,
            agentClient: workerAgentClient,
            options: new WorkerAgentOptions
            {
                StagingDirectory = settings.LocalCacheDirectory
            },
            coordinatorClient: coordinatorClient);

        var promptViewModel = new PromptWorkspaceViewModel(streamController, DispatchToUi);
        promptViewModel.ApplyDefaults(settings);

        _clusterViewModel = new ClusterMonitorViewModel(coordinatorClient, dispatch: DispatchToUi);

        var settingsViewModel = new SettingsViewModel(settingsStore, _agentSupervisor, DispatchToUi)
        {
            CoordinatorUrl = settings.CoordinatorBaseUrl,
            DefaultModelId = settings.DefaultModelId,
            DefaultMaxTokens = settings.DefaultMaxTokens,
            DefaultTemperature = settings.DefaultTemperature,
            LocalCacheDirectory = settings.LocalCacheDirectory
        };
        settingsViewModel.SettingsLoadedOrSaved += (_, updated) =>
        {
            if (TryResolveCoordinatorUri(updated.CoordinatorBaseUrl, out var resolvedUri))
            {
                coordinatorClient.UpdateBaseAddress(resolvedUri);
                workerAgentClient.UpdateBaseAddress(resolvedUri);
            }

            DispatchToUi(() => promptViewModel.ApplyDefaults(updated));
        };

        _mainWindow = new MainWindow(promptViewModel, _clusterViewModel, settingsViewModel);
        _mainWindow.Closed += OnMainWindowClosed;
        _mainWindow.Activate();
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
