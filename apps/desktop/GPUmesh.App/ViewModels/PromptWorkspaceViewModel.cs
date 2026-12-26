using System.Collections.ObjectModel;
using System.Globalization;
using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;
using GPUmesh.Runtime;

namespace GPUmesh.App.ViewModels;

/// <summary>
/// ViewModel for the Prompt Workspace tab.
/// Strictly adheres to ADR-013: passes raw prompt text verbatim to <see cref="SessionStreamController"/>
/// and renders already-detokenized UTF-8 chunks without client-side tokenization or chat-template parsing.
/// Supports Coordinator model catalog selection and persistent chat history (ADR-029).
/// </summary>
public sealed class PromptWorkspaceViewModel : ObservableObject
{
    private readonly SessionStreamController _controller;
    private readonly Action<Action> _dispatch;
    private readonly ICoordinatorClient? _coordinatorClient;
    private readonly IChatHistoryStore? _chatHistoryStore;

    private string _rawPrompt = string.Empty;
    private string _submittedPrompt = string.Empty;
    private string _modelId = "default";
    private ModelCatalogDto? _selectedModel;
    private ChatThreadRecord? _activeConversation;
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
        Action<Action>? dispatch = null,
        IChatHistoryStore? chatHistoryStore = null)
        : this(new SessionStreamController(coordinatorClient), dispatch, chatHistoryStore, coordinatorClient)
    {
    }

    public PromptWorkspaceViewModel(
        SessionStreamController streamController,
        Action<Action>? dispatch = null,
        IChatHistoryStore? chatHistoryStore = null,
        ICoordinatorClient? coordinatorClient = null)
    {
        ArgumentNullException.ThrowIfNull(streamController);
        _controller = streamController;
        _dispatch = dispatch ?? (static action => action());
        _chatHistoryStore = chatHistoryStore;
        _coordinatorClient = coordinatorClient;

        SubmitCommand = new AsyncRelayCommand(SubmitAsync, CanSubmit);
        CancelCommand = new AsyncRelayCommand(CancelAsync, CanCancel);
        RefreshModelsCommand = new AsyncRelayCommand(RefreshModelsAsync);
        LoadConversationsCommand = new AsyncRelayCommand(LoadConversationsAsync);
        NewConversationCommand = new RelayCommand(NewConversation, () => !IsStreaming);

        _controller.StateChanged += OnControllerStateChanged;
        _controller.TokenReceived += OnControllerTokenReceived;
    }

    public ObservableCollection<ModelCatalogDto> AvailableModels { get; } = [];

    public ObservableCollection<ChatThreadRecord> Conversations { get; } = [];

    public ObservableCollection<ChatMessageRecord> ActiveMessages { get; } = [];

    public ModelCatalogDto? SelectedModel
    {
        get => _selectedModel;
        set
        {
            if (SetProperty(ref _selectedModel, value))
            {
                OnPropertyChanged(nameof(SelectedModelDetails));
                if (value is not null)
                {
                    ModelId = value.ModelId;
                }
            }
        }
    }

    /// <summary>
    /// Human-readable catalog metadata for <see cref="SelectedModel"/> (architecture, layers, size, mode, tied embeddings).
    /// </summary>
    public string SelectedModelDetails => SelectedModel is null
        ? "Custom model ID (not in catalog)"
        : string.Create(
            CultureInfo.InvariantCulture,
            $"{SelectedModel.Architecture} · {SelectedModel.NumLayers} layers · {FormatModelSize(SelectedModel.SizeBytes)} · {SelectedModel.RuntimeMode} · tied embeddings: {(SelectedModel.TiedEmbeddings ? "yes" : "no")}");

    public ChatThreadRecord? ActiveConversation
    {
        get => _activeConversation;
        private set => SetProperty(ref _activeConversation, value);
    }

    public bool HasAvailableModels => AvailableModels.Count > 0;

    public bool HasConversations => Conversations.Count > 0;

    public string SubmittedPrompt
    {
        get => _submittedPrompt;
        private set
        {
            if (SetProperty(ref _submittedPrompt, value))
            {
                OnPropertyChanged(nameof(HasSubmittedPrompt));
                OnPropertyChanged(nameof(HasConversationContent));
                OnPropertyChanged(nameof(ShowLiveStreamingTurn));
            }
        }
    }

    public bool HasSubmittedPrompt => !string.IsNullOrEmpty(_submittedPrompt);

    public bool HasConversationContent => ActiveMessages.Count > 0 || HasSubmittedPrompt;

    public bool ShowLiveStreamingTurn =>
        IsStreaming || (HasSubmittedPrompt && (ActiveMessages.Count == 0 || !string.IsNullOrEmpty(LastError)));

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
                var matchingModel = FindMatchingCatalogModel(value);
                SetProperty(ref _selectedModel, matchingModel, nameof(SelectedModel));
                OnPropertyChanged(nameof(SelectedModelDetails));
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
                NewConversationCommand.RaiseCanExecuteChanged();
                OnPropertyChanged(nameof(ShowLiveStreamingTurn));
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
        private set
        {
            if (SetProperty(ref _lastError, value))
            {
                OnPropertyChanged(nameof(ShowLiveStreamingTurn));
            }
        }
    }

    public SessionState ControllerState => _controller.State;

    public AsyncRelayCommand SubmitCommand { get; }

    public AsyncRelayCommand CancelCommand { get; }

    public AsyncRelayCommand RefreshModelsCommand { get; }

    public AsyncRelayCommand LoadConversationsCommand { get; }

    public RelayCommand NewConversationCommand { get; }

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

    /// <summary>
    /// Fetches available models from the Coordinator catalog and selects the first model if <see cref="ModelId"/> is still <c>"default"</c>.
    /// </summary>
    public async Task RefreshModelsAsync()
    {
        if (_coordinatorClient is null)
        {
            return;
        }

        try
        {
            var models = await _coordinatorClient.GetModelsAsync().ConfigureAwait(false);
            _dispatch(() =>
            {
                AvailableModels.Clear();
                foreach (var model in models)
                {
                    AvailableModels.Add(model);
                }

                if (AvailableModels.Count > 0 &&
                    (string.Equals(ModelId, "default", StringComparison.OrdinalIgnoreCase) ||
                     string.IsNullOrWhiteSpace(ModelId)))
                {
                    SelectedModel = AvailableModels[0];
                }
                else
                {
                    var matchingModel = FindMatchingCatalogModel(ModelId);
                    SetProperty(ref _selectedModel, matchingModel, nameof(SelectedModel));
                }

                OnPropertyChanged(nameof(SelectedModelDetails));
                LastError = null;
                OnPropertyChanged(nameof(HasAvailableModels));
            });
        }
        catch (Exception ex)
        {
            _dispatch(() =>
            {
                LastError = ex.Message;
                if (!IsStreaming)
                {
                    SessionStatusText = $"Model refresh failed: {ex.Message}";
                }
            });
        }
    }

    /// <summary>
    /// Loads saved chat threads from the local history store (newest-first).
    /// </summary>
    public async Task LoadConversationsAsync()
    {
        if (_chatHistoryStore is null)
        {
            return;
        }

        try
        {
            var threads = await _chatHistoryStore.ListThreadsAsync().ConfigureAwait(false);
            var ordered = threads.OrderByDescending(static t => t.UpdatedAtUtc).ToList();

            _dispatch(() =>
            {
                Conversations.Clear();
                foreach (var thread in ordered)
                {
                    Conversations.Add(thread);
                }

                if (ActiveConversation is not null)
                {
                    var refreshedActive = ordered.FirstOrDefault(
                        t => string.Equals(t.ThreadId, ActiveConversation.ThreadId, StringComparison.Ordinal));
                    if (refreshedActive is not null)
                    {
                        ActiveConversation = refreshedActive;
                    }
                }

                OnPropertyChanged(nameof(HasConversations));
            });
        }
        catch (Exception ex)
        {
            _dispatch(() => LastError = ex.Message);
        }
    }

    /// <summary>
    /// Clears the active thread and prompt/response state for a fresh conversation.
    /// </summary>
    public void NewConversation()
    {
        _dispatch(() =>
        {
            ActiveConversation = null;
            ActiveMessages.Clear();
            RawPrompt = string.Empty;
            SubmittedPrompt = string.Empty;
            StreamedResponse = string.Empty;
            ActiveSessionId = null;
            FinishReason = null;
            LastError = null;
            SessionStatusText = "Idle";
            OnPropertyChanged(nameof(HasConversationContent));
            OnPropertyChanged(nameof(ShowLiveStreamingTurn));
        });
    }

    /// <summary>
    /// Restores a saved chat thread into the workspace view.
    /// </summary>
    public void SelectConversation(ChatThreadRecord? thread)
    {
        if (thread is null)
        {
            NewConversation();
            return;
        }

        _dispatch(() =>
        {
            ActiveConversation = thread;
            ActiveMessages.Clear();
            foreach (var message in thread.Messages)
            {
                ActiveMessages.Add(message);
            }

            if (!string.IsNullOrWhiteSpace(thread.ModelId))
            {
                ModelId = thread.ModelId;
            }

            var lastUser = thread.Messages.LastOrDefault(
                static m => string.Equals(m.Role, "user", StringComparison.OrdinalIgnoreCase));
            var lastAssistant = thread.Messages.LastOrDefault(
                static m => string.Equals(m.Role, "assistant", StringComparison.OrdinalIgnoreCase));

            SubmittedPrompt = lastUser?.Content ?? string.Empty;
            StreamedResponse = lastAssistant?.Content ?? string.Empty;
            FinishReason = lastAssistant?.FinishReason;
            ActiveSessionId = null;
            LastError = null;
            SessionStatusText = lastAssistant is not null ? "Loaded" : "Idle";
            OnPropertyChanged(nameof(HasConversationContent));
            OnPropertyChanged(nameof(ShowLiveStreamingTurn));
        });
    }

    /// <summary>
    /// Renames a saved chat thread on disk and updates its display in <see cref="Conversations"/>.
    /// </summary>
    public async Task RenameConversationAsync(string threadId, string newTitle)
    {
        if (string.IsNullOrWhiteSpace(threadId) || string.IsNullOrWhiteSpace(newTitle) || _chatHistoryStore is null)
        {
            return;
        }

        try
        {
            var updated = await _chatHistoryStore.RenameThreadAsync(threadId, newTitle.Trim()).ConfigureAwait(false);
            if (updated is null)
            {
                return;
            }

            _dispatch(() =>
            {
                // Rename updates UpdatedAtUtc, so the thread moves to the top of
                // the newest-first conversation list.
                for (var i = Conversations.Count - 1; i >= 0; i--)
                {
                    if (string.Equals(Conversations[i].ThreadId, threadId, StringComparison.Ordinal))
                    {
                        Conversations.RemoveAt(i);
                    }
                }

                Conversations.Insert(0, updated);

                if (ActiveConversation is not null &&
                    string.Equals(ActiveConversation.ThreadId, threadId, StringComparison.Ordinal))
                {
                    ActiveConversation = updated;
                }

                LastError = null;
                OnPropertyChanged(nameof(HasConversations));
            });
        }
        catch (Exception ex)
        {
            _dispatch(() => LastError = ex.Message);
        }
    }

    /// <summary>
    /// Deletes a saved chat thread from disk and removes it from <see cref="Conversations"/>.
    /// </summary>
    public async Task DeleteConversationAsync(string threadId)
    {
        if (string.IsNullOrWhiteSpace(threadId) || _chatHistoryStore is null)
        {
            return;
        }

        try
        {
            await _chatHistoryStore.DeleteThreadAsync(threadId).ConfigureAwait(false);
            _dispatch(() =>
            {
                for (var i = Conversations.Count - 1; i >= 0; i--)
                {
                    if (string.Equals(Conversations[i].ThreadId, threadId, StringComparison.Ordinal))
                    {
                        Conversations.RemoveAt(i);
                    }
                }

                OnPropertyChanged(nameof(HasConversations));

                if (ActiveConversation is not null &&
                    string.Equals(ActiveConversation.ThreadId, threadId, StringComparison.Ordinal))
                {
                    NewConversation();
                }
            });
        }
        catch (Exception ex)
        {
            _dispatch(() => LastError = ex.Message);
        }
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

        var promptText = RawPrompt;
        var modelId = ModelId;
        var promptTimestamp = DateTimeOffset.UtcNow;
        var existingThread = ActiveConversation;

        _dispatch(() =>
        {
            StreamedResponse = string.Empty;
            SubmittedPrompt = promptText;
            ActiveSessionId = null;
            FinishReason = null;
            LastError = null;
            IsStreaming = true;
            SessionStatusText = "Submitting";
        });

        var stopSequences = ParseStopSequences(StopSequencesText);
        var request = new PromptSubmissionRequest(
            Prompt: promptText,
            ModelId: modelId,
            SamplingConfig: new SamplingConfig(
                Temperature: Temperature,
                TopP: TopP,
                TopK: TopK),
            StopConfig: new StopConfig(
                MaxTokens: MaxTokens,
                EosTokenIds: [],
                StopSequences: stopSequences));

        Exception? submitError = null;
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
            submitError = ex;
            _dispatch(() =>
            {
                LastError = ex.Message;
                SessionStatusText = $"Error ({_controller.State}): {ex.Message}";
            });
        }
        finally
        {
            var sessionId = _controller.SessionId;
            var finishReason = _controller.FinishReason;
            var responseText = _controller.AccumulatedText;

            _dispatch(() =>
            {
                ActiveSessionId = sessionId;
                FinishReason = finishReason;
                StreamedResponse = responseText;
                IsStreaming = false;
            });

            if (_chatHistoryStore is not null &&
                !string.IsNullOrEmpty(promptText) &&
                (submitError is null || !string.IsNullOrEmpty(responseText)))
            {
                await PersistTurnAsync(
                    existingThread,
                    promptText,
                    modelId,
                    promptTimestamp,
                    responseText,
                    finishReason).ConfigureAwait(false);
            }
        }
    }

    private async Task PersistTurnAsync(
        ChatThreadRecord? existingThread,
        string promptText,
        string modelId,
        DateTimeOffset promptTimestamp,
        string responseText,
        string? finishReason)
    {
        if (_chatHistoryStore is null)
        {
            return;
        }

        var responseTimestamp = DateTimeOffset.UtcNow;
        if (responseTimestamp < promptTimestamp)
        {
            responseTimestamp = promptTimestamp;
        }

        var userMessage = new ChatMessageRecord("user", promptText, promptTimestamp);
        var assistantMessage = new ChatMessageRecord("assistant", responseText, responseTimestamp, finishReason);

        var updatedThread = existingThread is not null
            ? existingThread with
            {
                ModelId = modelId,
                UpdatedAtUtc = responseTimestamp,
                Messages = [.. existingThread.Messages, userMessage, assistantMessage]
            }
            : new ChatThreadRecord(
                ThreadId: Guid.NewGuid().ToString("N"),
                Title: BuildThreadTitle(promptText),
                ModelId: modelId,
                CreatedAtUtc: promptTimestamp,
                UpdatedAtUtc: responseTimestamp,
                Messages: [userMessage, assistantMessage]);

        try
        {
            await _chatHistoryStore.SaveThreadAsync(updatedThread).ConfigureAwait(false);
            _dispatch(() =>
            {
                ActiveConversation = updatedThread;
                ActiveMessages.Clear();
                foreach (var message in updatedThread.Messages)
                {
                    ActiveMessages.Add(message);
                }

                for (var i = Conversations.Count - 1; i >= 0; i--)
                {
                    if (string.Equals(Conversations[i].ThreadId, updatedThread.ThreadId, StringComparison.Ordinal))
                    {
                        Conversations.RemoveAt(i);
                    }
                }

                Conversations.Insert(0, updatedThread);
                OnPropertyChanged(nameof(HasConversations));
                OnPropertyChanged(nameof(HasConversationContent));
                OnPropertyChanged(nameof(ShowLiveStreamingTurn));
            });
        }
        catch (Exception ex)
        {
            _dispatch(() => LastError = ex.Message);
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

    private ModelCatalogDto? FindMatchingCatalogModel(string? modelId)
    {
        if (string.IsNullOrWhiteSpace(modelId))
        {
            return null;
        }

        return AvailableModels.FirstOrDefault(
            m => string.Equals(m.ModelId, modelId, StringComparison.Ordinal));
    }

    private static string FormatModelSize(long bytes)
    {
        const double gib = 1024.0 * 1024.0 * 1024.0;
        return bytes >= 1024L * 1024L * 1024L
            ? (bytes / gib).ToString("0.00", CultureInfo.InvariantCulture) + " GB"
            : (bytes / (1024.0 * 1024.0)).ToString("0.0", CultureInfo.InvariantCulture) + " MB";
    }

    private static string BuildThreadTitle(string promptText)
    {
        var singleLine = promptText
            .Replace('\r', ' ')
            .Replace('\n', ' ')
            .Trim();

        if (string.IsNullOrWhiteSpace(singleLine))
        {
            return "New Chat";
        }

        const int maxLength = 48;
        return singleLine.Length <= maxLength
            ? singleLine
            : string.Concat(singleLine.AsSpan(0, maxLength - 3).TrimEnd(), "...");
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
