using System.ComponentModel;
using System.Runtime.CompilerServices;
using GPUmesh.App.ViewModels;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace GPUmesh.App.WinUI;

/// <summary>
/// Unpackaged WinUI 3 main shell hosting Prompt Workspace, Cluster Monitor, and Settings views.
/// </summary>
public sealed partial class MainWindow : Window, INotifyPropertyChanged
{
    private bool _isClosed;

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

        PromptViewModel.PropertyChanged += OnPromptViewModelPropertyChanged;
        SettingsViewModel.PropertyChanged += OnSettingsViewModelPropertyChanged;

        InitializeComponent();

        ExtendsContentIntoTitleBar = true;
        SetTitleBar(TitleBarDragRegion);

        Closed += OnClosed;
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    public PromptWorkspaceViewModel PromptViewModel { get; }

    public ClusterMonitorViewModel ClusterViewModel { get; }

    public SettingsViewModel SettingsViewModel { get; }

    public double MaxTokensValue
    {
        get => PromptViewModel.MaxTokens;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (int)Math.Clamp(Math.Round(value), 1, 32768);
            if (PromptViewModel.MaxTokens != converted)
            {
                PromptViewModel.MaxTokens = converted;
            }
        }
    }

    public double TemperatureValue
    {
        get => PromptViewModel.Temperature;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (float)Math.Clamp(value, 0.0, 2.0);
            if (Math.Abs(PromptViewModel.Temperature - converted) > float.Epsilon)
            {
                PromptViewModel.Temperature = converted;
            }
        }
    }

    public double TopPValue
    {
        get => PromptViewModel.TopP;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (float)Math.Clamp(value, 0.01, 1.0);
            if (Math.Abs(PromptViewModel.TopP - converted) > float.Epsilon)
            {
                PromptViewModel.TopP = converted;
            }
        }
    }

    public double TopKValue
    {
        get => PromptViewModel.TopK;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (int)Math.Clamp(Math.Round(value), 0, 1000);
            if (PromptViewModel.TopK != converted)
            {
                PromptViewModel.TopK = converted;
            }
        }
    }

    public double DefaultMaxTokensValue
    {
        get => SettingsViewModel.DefaultMaxTokens;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (int)Math.Clamp(Math.Round(value), 1, 32768);
            if (SettingsViewModel.DefaultMaxTokens != converted)
            {
                SettingsViewModel.DefaultMaxTokens = converted;
            }
        }
    }

    public double DefaultTemperatureValue
    {
        get => SettingsViewModel.DefaultTemperature;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (float)Math.Clamp(value, 0.0, 2.0);
            if (Math.Abs(SettingsViewModel.DefaultTemperature - converted) > float.Epsilon)
            {
                SettingsViewModel.DefaultTemperature = converted;
            }
        }
    }

    public Visibility BoolToVisibility(bool value) => value ? Visibility.Visible : Visibility.Collapsed;

    public Visibility InverseBoolToVisibility(bool value) => value ? Visibility.Collapsed : Visibility.Visible;

    private void OnPromptViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        switch (e.PropertyName)
        {
            case nameof(PromptWorkspaceViewModel.MaxTokens):
                OnPropertyChanged(nameof(MaxTokensValue));
                break;
            case nameof(PromptWorkspaceViewModel.Temperature):
                OnPropertyChanged(nameof(TemperatureValue));
                break;
            case nameof(PromptWorkspaceViewModel.TopP):
                OnPropertyChanged(nameof(TopPValue));
                break;
            case nameof(PromptWorkspaceViewModel.TopK):
                OnPropertyChanged(nameof(TopKValue));
                break;
            case nameof(PromptWorkspaceViewModel.SubmittedPrompt):
            case nameof(PromptWorkspaceViewModel.StreamedResponse):
                if (!_isClosed && DispatcherQueue is { } dispatcherQueue)
                {
                    _ = dispatcherQueue.TryEnqueue(() =>
                    {
                        if (!_isClosed && TranscriptScrollViewer is { } scrollViewer)
                        {
                            scrollViewer.ChangeView(null, scrollViewer.ScrollableHeight, null, disableAnimation: true);
                        }
                    });
                }
                break;
        }
    }

    private void OnSettingsViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        switch (e.PropertyName)
        {
            case nameof(SettingsViewModel.DefaultMaxTokens):
                OnPropertyChanged(nameof(DefaultMaxTokensValue));
                break;
            case nameof(SettingsViewModel.DefaultTemperature):
                OnPropertyChanged(nameof(DefaultTemperatureValue));
                break;
        }
    }

    private void OnNavChecked(object sender, RoutedEventArgs e)
    {
        if (PromptWorkspacePanel is null || ClusterMonitorPanel is null || SettingsPanel is null)
        {
            return;
        }

        if (sender is not RadioButton radio || radio.Tag is not string tag)
        {
            return;
        }

        PromptWorkspacePanel.Visibility = tag == "prompt" ? Visibility.Visible : Visibility.Collapsed;
        ClusterMonitorPanel.Visibility = tag == "cluster" ? Visibility.Visible : Visibility.Collapsed;
        SettingsPanel.Visibility = tag == "settings" ? Visibility.Visible : Visibility.Collapsed;

        if (PageTitleText is not null)
        {
            PageTitleText.Text = tag switch
            {
                "cluster" => "Cluster Monitor",
                "settings" => "Settings",
                _ => "Prompt Workspace"
            };
        }
    }

    private void OnClosed(object sender, WindowEventArgs args)
    {
        _isClosed = true;
        PromptViewModel.PropertyChanged -= OnPromptViewModelPropertyChanged;
        SettingsViewModel.PropertyChanged -= OnSettingsViewModelPropertyChanged;
        Closed -= OnClosed;
    }

    private void OnPropertyChanged([CallerMemberName] string? propertyName = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
}
