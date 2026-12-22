#if GPUMESH_WINUI
using GPUmesh.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace GPUmesh.App.Views;

/// <summary>
/// WinUI 3 main shell hosting Prompt Workspace, Cluster Monitor, and Settings views.
/// Compiled only when <c>GPUMESH_WINUI</c> is defined so headless <c>net10.0</c> builds and tests
/// succeed offline without Windows App SDK NuGet packages.
/// </summary>
public sealed partial class MainWindow : Window
{
    public MainWindow(
        PromptWorkspaceViewModel promptViewModel,
        ClusterMonitorViewModel clusterViewModel,
        SettingsViewModel settingsViewModel)
    {
        ArgumentNullException.ThrowIfNull(promptViewModel);
        ArgumentNullException.ThrowIfNull(clusterViewModel);
        ArgumentNullException.ThrowIfNull(settingsViewModel);

        PromptViewModel = promptViewModel;
        ClusterViewModel = clusterViewModel;
        SettingsViewModel = settingsViewModel;

        InitializeComponent();
    }

    public PromptWorkspaceViewModel PromptViewModel { get; }

    public ClusterMonitorViewModel ClusterViewModel { get; }

    public SettingsViewModel SettingsViewModel { get; }

    private void OnNavigationSelectionChanged(NavigationView sender, NavigationViewSelectionChangedEventArgs args)
    {
        if (args.SelectedItemContainer?.Tag is not string tag)
        {
            return;
        }

        PromptWorkspacePanel.Visibility = tag == "prompt" ? Visibility.Visible : Visibility.Collapsed;
        ClusterMonitorPanel.Visibility = tag == "cluster" ? Visibility.Visible : Visibility.Collapsed;
        SettingsPanel.Visibility = tag == "settings" ? Visibility.Visible : Visibility.Collapsed;
    }
}
#endif
