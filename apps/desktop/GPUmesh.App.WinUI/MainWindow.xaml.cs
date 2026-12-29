using System.ComponentModel;
using System.Runtime.CompilerServices;
using GPUmesh.App.ViewModels;
using GPUmesh.Runtime;
using Microsoft.UI;
using Microsoft.UI.Input;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.System;
using Windows.UI;
using Windows.UI.Core;

namespace GPUmesh.App.WinUI;

/// <summary>
/// Unpackaged WinUI 3 main shell hosting Prompt Workspace, Cluster Monitor, and Settings views.
/// </summary>
public sealed partial class MainWindow : Window, INotifyPropertyChanged
{
    private enum LayoutTier { Wide, Medium, Compact }

    private static readonly SolidColorBrush AccentBorderBrush = new(Color.FromArgb(0xFF, 0x10, 0xA3, 0x7F));
    private static readonly SolidColorBrush StreamingBorderBrush = new(Color.FromArgb(0xFF, 0x14, 0xB3, 0x8A));
    private static readonly SolidColorBrush InfoDotBrush = new(Color.FromArgb(0xFF, 0x38, 0xBD, 0xF8));
    private static readonly SolidColorBrush WarningDotBrush = new(Color.FromArgb(0xFF, 0xF5, 0x9E, 0x0B));
    private static readonly SolidColorBrush ErrorDotBrush = new(Color.FromArgb(0xFF, 0xEF, 0x44, 0x44));
    private static readonly SolidColorBrush DefaultBorderBrush = new(Color.FromArgb(0xFF, 0x2A, 0x2D, 0x32));
    private static readonly SolidColorBrush HoverBorderBrush = new(Color.FromArgb(0xFF, 0x3C, 0x41, 0x4A));
    private static readonly SolidColorBrush DefaultStatusBgBrush = new(Color.FromArgb(0xFF, 0x1E, 0x20, 0x24));
    private static readonly SolidColorBrush WorkingStatusBgBrush = new(Color.FromArgb(0x28, 0x38, 0xBD, 0xF8));
    private static readonly SolidColorBrush StreamingStatusBgBrush = new(Color.FromArgb(0x28, 0x10, 0xA3, 0x7F));
    private static readonly SolidColorBrush ErrorStatusBgBrush = new(Color.FromArgb(0x28, 0xEF, 0x44, 0x44));

    private bool _isClosed;
    private LayoutTier? _currentTier;
    private bool _isComposerFocused;
    private bool _isComposerHovered;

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

        Root.SizeChanged += OnRootSizeChanged;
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

    public double DefaultTopPValue
    {
        get => SettingsViewModel.DefaultTopP;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (float)Math.Clamp(value, 0.01, 1.0);
            if (Math.Abs(SettingsViewModel.DefaultTopP - converted) > float.Epsilon)
            {
                SettingsViewModel.DefaultTopP = converted;
            }
        }
    }

    public double DefaultTopKValue
    {
        get => SettingsViewModel.DefaultTopK;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (int)Math.Clamp(Math.Round(value), 0, 1000);
            if (SettingsViewModel.DefaultTopK != converted)
            {
                SettingsViewModel.DefaultTopK = converted;
            }
        }
    }

    public double WorkerP2pPortValue
    {
        get => SettingsViewModel.WorkerP2pPort;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (int)Math.Clamp(Math.Round(value), 1, 65535);
            if (SettingsViewModel.WorkerP2pPort != converted)
            {
                SettingsViewModel.WorkerP2pPort = converted;
            }
        }
    }

    public double WorkerMaxConcurrentSessionsValue
    {
        get => SettingsViewModel.WorkerMaxConcurrentSessions;
        set
        {
            if (!double.IsFinite(value))
            {
                OnPropertyChanged();
                return;
            }

            var converted = (int)Math.Clamp(Math.Round(value), 1, 64);
            if (SettingsViewModel.WorkerMaxConcurrentSessions != converted)
            {
                SettingsViewModel.WorkerMaxConcurrentSessions = converted;
            }
        }
    }

    public Visibility BoolToVisibility(bool value) => value ? Visibility.Visible : Visibility.Collapsed;

    public Visibility InverseBoolToVisibility(bool value) => value ? Visibility.Collapsed : Visibility.Visible;

    public static Visibility UserRoleVisibility(string? role) =>
        string.Equals(role, "user", StringComparison.OrdinalIgnoreCase)
            ? Visibility.Visible
            : Visibility.Collapsed;

    public static Visibility AssistantRoleVisibility(string? role) =>
        string.Equals(role, "user", StringComparison.OrdinalIgnoreCase)
            ? Visibility.Collapsed
            : Visibility.Visible;

    public static string FormatFinishReason(string? finishReason) => finishReason ?? string.Empty;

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
            case nameof(PromptWorkspaceViewModel.StatusPhase):
            case nameof(PromptWorkspaceViewModel.IsStreaming):
            case nameof(PromptWorkspaceViewModel.HasError):
                if (!_isClosed && DispatcherQueue is { } phaseQueue)
                {
                    _ = phaseQueue.TryEnqueue(UpdateDynamicStatusVisuals);
                }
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
            case nameof(SettingsViewModel.DefaultTopP):
                OnPropertyChanged(nameof(DefaultTopPValue));
                break;
            case nameof(SettingsViewModel.DefaultTopK):
                OnPropertyChanged(nameof(DefaultTopKValue));
                break;
            case nameof(SettingsViewModel.WorkerP2pPort):
                OnPropertyChanged(nameof(WorkerP2pPortValue));
                break;
            case nameof(SettingsViewModel.WorkerMaxConcurrentSessions):
                OnPropertyChanged(nameof(WorkerMaxConcurrentSessionsValue));
                break;
        }
    }

    private void OnRootSizeChanged(object sender, SizeChangedEventArgs e)
    {
        ApplyResponsiveLayout(e.NewSize.Width);
    }

    private void ApplyResponsiveLayout(double width)
    {
        var nextTier = width >= 980.0
            ? LayoutTier.Wide
            : width >= 660.0
                ? LayoutTier.Medium
                : LayoutTier.Compact;

        if (_currentTier == nextTier)
        {
            return;
        }

        var previousTier = _currentTier;
        _currentTier = nextTier;

        if (nextTier == LayoutTier.Wide)
        {
            RootSplitView.DisplayMode = SplitViewDisplayMode.Inline;
            RootSplitView.IsPaneOpen = true;
            NavToggleButton.Visibility = Visibility.Collapsed;
            TopStatusText.Visibility = Visibility.Visible;
            SamplingSummaryLabelText.Visibility = Visibility.Visible;
            TranscriptScrollViewer.Padding = new Thickness(28, 12, 28, 8);
            ComposerOuterBorder.Padding = new Thickness(28, 0, 28, 20);
            ClusterMonitorPanel.Padding = new Thickness(28, 16, 28, 24);
            SettingsPanel.Padding = new Thickness(28, 16, 28, 24);
            EmptyState.Margin = new Thickness(0, 76, 0, 0);

            SetClusterAndSettingsWideOrMedium();
            return;
        }

        RootSplitView.DisplayMode = SplitViewDisplayMode.Overlay;
        if (previousTier is null or LayoutTier.Wide)
        {
            RootSplitView.IsPaneOpen = false;
        }
        NavToggleButton.Visibility = Visibility.Visible;

        if (nextTier == LayoutTier.Medium)
        {
            TopStatusText.Visibility = Visibility.Visible;
            SamplingSummaryLabelText.Visibility = Visibility.Visible;
            TranscriptScrollViewer.Padding = new Thickness(20, 12, 20, 8);
            ComposerOuterBorder.Padding = new Thickness(20, 0, 20, 16);
            ClusterMonitorPanel.Padding = new Thickness(20, 14, 20, 20);
            SettingsPanel.Padding = new Thickness(20, 14, 20, 20);
            EmptyState.Margin = new Thickness(0, 64, 0, 0);

            SetClusterAndSettingsWideOrMedium();
            return;
        }

        TopStatusText.Visibility = Visibility.Collapsed;
        SamplingSummaryLabelText.Visibility = Visibility.Collapsed;
        TranscriptScrollViewer.Padding = new Thickness(14, 10, 14, 8);
        ComposerOuterBorder.Padding = new Thickness(14, 0, 14, 14);
        ClusterMonitorPanel.Padding = new Thickness(14, 12, 14, 18);
        SettingsPanel.Padding = new Thickness(14, 12, 14, 18);
        EmptyState.Margin = new Thickness(0, 44, 0, 0);

        ClusterKpiCol1.Width = new GridLength(0);
        ClusterKpiCol2.Width = new GridLength(0);
        SetGridCell(KpiWorkersCard, 0, 0);
        SetGridCell(KpiSessionsCard, 1, 0);
        SetGridCell(KpiUpdatedCard, 2, 0);

        ClusterBtnCol1.Width = new GridLength(0);
        ClusterBtnCol2.Width = new GridLength(0);
        SetGridCell(StartTelemetryBtn, 1, 0);
        SetGridCell(StopTelemetryBtn, 2, 0);

        SettingsDefaultsCol1.Width = new GridLength(0);
        SetGridCell(DefaultTempBox, 1, 0);
        SetGridCell(DefaultTopPBox, 2, 0);
        SetGridCell(DefaultTopKBox, 3, 0);

        WorkerGridCol1.Width = new GridLength(0);
        WorkerGridCol2.Width = new GridLength(0);
        SetGridCell(WorkerP2pPortBox, 1, 0);
        SetGridCell(WorkerMaxSessionsBox, 2, 0);
    }

    private void SetClusterAndSettingsWideOrMedium()
    {
        ClusterKpiCol1.Width = new GridLength(1, GridUnitType.Star);
        ClusterKpiCol2.Width = new GridLength(1, GridUnitType.Star);
        SetGridCell(KpiWorkersCard, 0, 0);
        SetGridCell(KpiSessionsCard, 0, 1);
        SetGridCell(KpiUpdatedCard, 0, 2);

        ClusterBtnCol1.Width = GridLength.Auto;
        ClusterBtnCol2.Width = GridLength.Auto;
        SetGridCell(StartTelemetryBtn, 0, 1);
        SetGridCell(StopTelemetryBtn, 0, 2);

        SettingsDefaultsCol1.Width = new GridLength(1, GridUnitType.Star);
        SetGridCell(DefaultTempBox, 0, 1);
        SetGridCell(DefaultTopPBox, 1, 0);
        SetGridCell(DefaultTopKBox, 1, 1);

        WorkerGridCol1.Width = new GridLength(1, GridUnitType.Star);
        WorkerGridCol2.Width = new GridLength(1, GridUnitType.Star);
        SetGridCell(WorkerP2pPortBox, 0, 1);
        SetGridCell(WorkerMaxSessionsBox, 0, 2);
    }

    private static void SetGridCell(FrameworkElement element, int row, int column, int? columnSpan = null)
    {
        Grid.SetRow(element, row);
        Grid.SetColumn(element, column);
        if (columnSpan.HasValue)
        {
            Grid.SetColumnSpan(element, columnSpan.Value);
        }
    }

    private void OnTogglePaneClicked(object sender, RoutedEventArgs e)
    {
        RootSplitView.IsPaneOpen = !RootSplitView.IsPaneOpen;
    }

    private void OnNewChatClicked(object sender, RoutedEventArgs e)
    {
        NavPrompt.IsChecked = true;
        if (RootSplitView.DisplayMode == SplitViewDisplayMode.Overlay)
        {
            RootSplitView.IsPaneOpen = false;
        }
    }

    private void OnConversationItemClicked(object sender, ItemClickEventArgs e)
    {
        if (e.ClickedItem is ChatThreadRecord thread)
        {
            PromptViewModel.SelectConversation(thread);
            NavPrompt.IsChecked = true;
            if (RootSplitView.DisplayMode == SplitViewDisplayMode.Overlay)
            {
                RootSplitView.IsPaneOpen = false;
            }
        }
    }

    private async void OnRenameConversationClicked(object sender, RoutedEventArgs e)
    {
        if (sender is not FrameworkElement { Tag: string threadId })
        {
            return;
        }

        var thread = PromptViewModel.Conversations.FirstOrDefault(t => t.ThreadId == threadId);
        if (thread is null)
        {
            return;
        }

        var titleBox = new TextBox
        {
            Text = thread.Title,
            PlaceholderText = "Chat title",
            SelectionStart = thread.Title.Length
        };
        var dialog = new ContentDialog
        {
            Title = "Rename chat",
            Content = titleBox,
            PrimaryButtonText = "Rename",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
            XamlRoot = RootSplitView.XamlRoot
        };
        var result = await dialog.ShowAsync();
        if (result == ContentDialogResult.Primary && !string.IsNullOrWhiteSpace(titleBox.Text))
        {
            await PromptViewModel.RenameConversationAsync(threadId, titleBox.Text);
        }
    }

    private void OnDeleteConversationClicked(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement { Tag: string threadId })
        {
            _ = PromptViewModel.DeleteConversationAsync(threadId);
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
        if (PromptTopControls is not null)
        {
            PromptTopControls.Visibility = tag == "prompt" ? Visibility.Visible : Visibility.Collapsed;
        }

        if (PageTitleText is not null)
        {
            PageTitleText.Text = tag switch
            {
                "cluster" => "Cluster Monitor",
                "settings" => "Settings",
                _ => "Prompt Workspace"
            };
        }

        if (RootSplitView.DisplayMode == SplitViewDisplayMode.Overlay)
        {
            RootSplitView.IsPaneOpen = false;
        }
    }

    private void OnPromptInputPreviewKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key != VirtualKey.Enter)
        {
            return;
        }

        var shiftDown = InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Shift)
            .HasFlag(CoreVirtualKeyStates.Down);
        var ctrlDown = InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control)
            .HasFlag(CoreVirtualKeyStates.Down);
        if (shiftDown || ctrlDown)
        {
            return;
        }

        e.Handled = true;
        if (PromptViewModel.SubmitCommand.CanExecute(null))
        {
            PromptViewModel.SubmitCommand.Execute(null);
        }
    }

    private void OnStarterChipClicked(object sender, RoutedEventArgs e)
    {
        if (sender is FrameworkElement { Tag: string starterPrompt })
        {
            PromptViewModel.RawPrompt = starterPrompt;
            PromptInputBox.Focus(FocusState.Programmatic);
            PromptInputBox.SelectionStart = starterPrompt.Length;
        }
    }

    private void OnPromptInputGotFocus(object sender, RoutedEventArgs e)
    {
        _isComposerFocused = true;
        UpdateComposerBorderVisual();
    }

    private void OnPromptInputLostFocus(object sender, RoutedEventArgs e)
    {
        _isComposerFocused = false;
        UpdateComposerBorderVisual();
    }

    private void OnComposerPointerEntered(object sender, PointerRoutedEventArgs e)
    {
        _isComposerHovered = true;
        UpdateComposerBorderVisual();
    }

    private void OnComposerPointerExited(object sender, PointerRoutedEventArgs e)
    {
        _isComposerHovered = false;
        UpdateComposerBorderVisual();
    }

    private void UpdateDynamicStatusVisuals()
    {
        if (_isClosed || TopStatusDot is null || TopStatusPill is null || FooterStatusDot is null)
        {
            return;
        }

        var (dotBrush, pillBorder, pillBg) = PromptViewModel.StatusPhase switch
        {
            "Working" => (InfoDotBrush, InfoDotBrush, WorkingStatusBgBrush),
            "Streaming" => (StreamingBorderBrush, AccentBorderBrush, StreamingStatusBgBrush),
            "Cancelled" => (WarningDotBrush, WarningDotBrush, DefaultStatusBgBrush),
            "Error" => (ErrorDotBrush, ErrorDotBrush, ErrorStatusBgBrush),
            _ => (AccentBorderBrush, DefaultBorderBrush, DefaultStatusBgBrush)
        };

        TopStatusDot.Background = dotBrush;
        FooterStatusDot.Background = dotBrush;
        TopStatusPill.BorderBrush = pillBorder;
        TopStatusPill.Background = pillBg;
        UpdateComposerBorderVisual();
    }

    private void UpdateComposerBorderVisual()
    {
        if (_isClosed || ComposerCardBorder is null)
        {
            return;
        }

        if (PromptViewModel.HasError)
        {
            ComposerCardBorder.BorderBrush = ErrorDotBrush;
        }
        else if (PromptViewModel.IsStreaming)
        {
            ComposerCardBorder.BorderBrush = StreamingBorderBrush;
        }
        else if (_isComposerFocused)
        {
            ComposerCardBorder.BorderBrush = AccentBorderBrush;
        }
        else if (_isComposerHovered)
        {
            ComposerCardBorder.BorderBrush = HoverBorderBrush;
        }
        else
        {
            ComposerCardBorder.BorderBrush = DefaultBorderBrush;
        }
    }

    private void OnClosed(object sender, WindowEventArgs args)
    {
        _isClosed = true;
        Root.SizeChanged -= OnRootSizeChanged;
        PromptViewModel.PropertyChanged -= OnPromptViewModelPropertyChanged;
        SettingsViewModel.PropertyChanged -= OnSettingsViewModelPropertyChanged;
        Closed -= OnClosed;
    }

    private void OnPropertyChanged([CallerMemberName] string? propertyName = null) =>
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
}
