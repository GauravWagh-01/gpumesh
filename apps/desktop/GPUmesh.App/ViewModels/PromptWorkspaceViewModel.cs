using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;
using GPUmesh.Runtime;

namespace GPUmesh.App.ViewModels;

/// <summary>
/// ViewModel for the Prompt Workspace tab.
/// Strictly adheres to ADR-013: passes raw prompt text verbatim to <see cref="SessionStreamController"/>
/// and renders already-detokenized UTF-8 chunks without client-side tokenization or chat-template parsing.
/// </summary>
public sealed class PromptWorkspaceViewModel : ObservableObject
{
    private readonly SessionStreamController _controller;
    private readonly Action<Action> _dispatch;

    private string _rawPrompt = string.Empty;
    private string _submittedPrompt = string.Empty;
    private string _modelId = "default";
    private float _temperature = 0.7f;
    private float _topP = 0.9f;
    private int _topK = 40;
    private int _maxTokens = 512;
    private string _stopSequencesText = string.Empty;
    private string _streamedResponse = string.Empty;
    private string _sessionStatusText = "Idle";
    private bool _isStreaming;
    private string? _activeSessionId;
    private string? _finishReason;
    private string? _lastError;

    public PromptWorkspaceViewModel(
        ICoordinatorClient coordinatorClient,
        Action<Action>? dispatch = null)
        : this(new SessionStreamController(coordinatorClient), dispatch)
    {
    }

    public PromptWorkspaceViewModel(
        SessionStreamController streamController,
        Action<Action>? dispatch = null)
    {
        ArgumentNullException.ThrowIfNull(streamController);
        _controller = streamController;
        _dispatch = dispatch ?? (static action => action());

        SubmitCommand = new AsyncRelayCommand(SubmitAsync, CanSubmit);
        CancelCommand = new AsyncRelayCommand(CancelAsync, CanCancel);

        _controller.StateChanged += OnControllerStateChanged;
        _controller.TokenReceived += OnControllerTokenReceived;
    }

    public string SubmittedPrompt
    {
        get => _submittedPrompt;
        private set
        {
            if (SetProperty(ref _submittedPrompt, value))
            {
                OnPropertyChanged(nameof(HasSubmittedPrompt));
            }
        }
    }

    public bool HasSubmittedPrompt => !string.IsNullOrEmpty(_submittedPrompt);

    public string RawPrompt
    {
        get => _rawPrompt;
        set
        {
            if (SetProperty(ref _rawPrompt, value))
            {
                SubmitCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public string ModelId
    {
        get => _modelId;
        set
        {
            if (SetProperty(ref _modelId, value))
            {
                SubmitCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public float Temperature
    {
        get => _temperature;
        set => SetProperty(ref _temperature, value);
    }

    public float TopP
    {
        get => _topP;
        set => SetProperty(ref _topP, value);
    }

    public int TopK
    {
        get => _topK;
        set => SetProperty(ref _topK, value);
    }

    public int MaxTokens
    {
        get => _maxTokens;
        set
        {
            if (SetProperty(ref _maxTokens, value))
            {
                SubmitCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public string StopSequencesText
    {
        get => _stopSequencesText;
        set => SetProperty(ref _stopSequencesText, value);
    }

    public string StreamedResponse
    {
        get => _streamedResponse;
        private set => SetProperty(ref _streamedResponse, value);
    }

    public string SessionStatusText
    {
        get => _sessionStatusText;
        private set => SetProperty(ref _sessionStatusText, value);
    }

    public bool IsStreaming
    {
        get => _isStreaming;
        private set
        {
            if (SetProperty(ref _isStreaming, value))
            {
                SubmitCommand.RaiseCanExecuteChanged();
                CancelCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public string? ActiveSessionId
    {
        get => _activeSessionId;
        private set => SetProperty(ref _activeSessionId, value);
    }

    public string? FinishReason
    {
        get => _finishReason;
        private set => SetProperty(ref _finishReason, value);
    }

    public string? LastError
    {
        get => _lastError;
        private set => SetProperty(ref _lastError, value);
    }

    public SessionState ControllerState => _controller.State;

    public AsyncRelayCommand SubmitCommand { get; }

    public AsyncRelayCommand CancelCommand { get; }

    /// <summary>
    /// Applies persisted settings defaults to workspace generation inputs.
    /// </summary>
    public void ApplyDefaults(DesktopSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        ModelId = settings.DefaultModelId;
        MaxTokens = settings.DefaultMaxTokens;
        Temperature = settings.DefaultTemperature;
        TopP = settings.DefaultTopP;
        TopK = settings.DefaultTopK;
        StopSequencesText = settings.DefaultStopSequences;
    }

    private bool CanSubmit() =>
        !IsStreaming &&
        !string.IsNullOrWhiteSpace(RawPrompt) &&
        !string.IsNullOrWhiteSpace(ModelId) &&
        MaxTokens > 0;

    private bool CanCancel() => IsStreaming;

    private async Task SubmitAsync()
    {
        if (!CanSubmit())
        {
            return;
        }

        _dispatch(() =>
        {
            StreamedResponse = string.Empty;
            SubmittedPrompt = RawPrompt;
            ActiveSessionId = null;
            FinishReason = null;
            LastError = null;
            IsStreaming = true;
            SessionStatusText = "Submitting";
        });

        var stopSequences = ParseStopSequences(StopSequencesText);
        var request = new PromptSubmissionRequest(
            Prompt: RawPrompt,
            ModelId: ModelId,
            SamplingConfig: new SamplingConfig(
                Temperature: Temperature,
                TopP: TopP,
                TopK: TopK),
            StopConfig: new StopConfig(
                MaxTokens: MaxTokens,
                EosTokenIds: [],
                StopSequences: stopSequences));

        try
        {
            await _controller.RunAsync(request).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            _dispatch(() => SessionStatusText = SessionState.Cancelled.ToString());
        }
        catch (Exception ex)
        {
            _dispatch(() =>
            {
                LastError = ex.Message;
                SessionStatusText = $"Error ({_controller.State}): {ex.Message}";
            });
        }
        finally
        {
            _dispatch(() =>
            {
                ActiveSessionId = _controller.SessionId;
                FinishReason = _controller.FinishReason;
                StreamedResponse = _controller.AccumulatedText;
                IsStreaming = false;
            });
        }
    }

    private Task CancelAsync() => _controller.CancelAsync();

    private void OnControllerStateChanged(object? sender, SessionState state)
    {
        _dispatch(() =>
        {
            ActiveSessionId = _controller.SessionId;
            SessionStatusText = state.ToString();
            OnPropertyChanged(nameof(ControllerState));
        });
    }

    private void OnControllerTokenReceived(object? sender, TokenChunkEvent chunk)
    {
        _dispatch(() =>
        {
            ActiveSessionId = _controller.SessionId;
            StreamedResponse = _controller.AccumulatedText;
            if (chunk.IsFinal)
            {
                FinishReason = chunk.FinishReason;
            }
        });
    }

    private static IReadOnlyList<string>? ParseStopSequences(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }

        var items = text
            .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Where(static line => line.Length > 0)
            .ToArray();

        return items.Length == 0 ? null : items;
    }
}
