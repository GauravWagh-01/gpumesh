using System.Collections.ObjectModel;
using System.Globalization;
using GPUmesh.Hardware;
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
    private readonly Func<IReadOnlyList<GpuSelectionOption>>? _gpuProvider;

    private string _rawPrompt = string.Empty;
    private string _submittedPrompt = string.Empty;
    private string _modelId = "default";
    private ModelCatalogDto? _selectedModel;
    private GpuSelectionOption? _selectedGpu;
    private string _preferredGpuBackend = "auto";
    private int _preferredMainGpu = -1;
    private int _preferredGpuLayers = -1;
    private ChatThreadRecord? _activeConversation;
    private float _temperature = 0.7f;
    private float _topP = 0.9f;
    private int _topK = 40;
    private float _repeatPenalty = 1.10f;
    private int _maxTokens = 512;
    private string _stopSequencesText = string.Empty;
    private string _streamedResponse = string.Empty;
    private string _sessionStatusText = "Idle";
    private string _statusPhase = "Idle";
    private string _statusDisplayText = "Ready for prompt";
    private string _processingActivityText = "Send a prompt to start distributed inference.";
    private string _liveMetricsText = string.Empty;
    private string _selectedStylePreset = "Balanced";
    private string _selectedLengthPreset = "Medium";
    private bool _syncingPresets;
    private DateTimeOffset _streamStartedAtUtc;
    private int _streamChunkCount;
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
        ICoordinatorClient? coordinatorClient = null,
        Func<IReadOnlyList<GpuSelectionOption>>? gpuProvider = null)
    {
        ArgumentNullException.ThrowIfNull(streamController);
        _controller = streamController;
        _dispatch = dispatch ?? (static action => action());
        _chatHistoryStore = chatHistoryStore;
        _coordinatorClient = coordinatorClient;
        _gpuProvider = gpuProvider;

        SubmitCommand = new AsyncRelayCommand(SubmitAsync, CanSubmit);
        CancelCommand = new AsyncRelayCommand(CancelAsync, CanCancel);
        RefreshModelsCommand = new AsyncRelayCommand(RefreshModelsAsync);
        RefreshGpusCommand = new RelayCommand(RefreshGpus);
        LoadConversationsCommand = new AsyncRelayCommand(LoadConversationsAsync);
        NewConversationCommand = new RelayCommand(NewConversation, () => !IsStreaming);

        _controller.StateChanged += OnControllerStateChanged;
        _controller.TokenReceived += OnControllerTokenReceived;

        RefreshGpus();
    }

    public ObservableCollection<ModelCatalogDto> AvailableModels { get; } = [];

    public ObservableCollection<GpuSelectionOption> AvailableGpus { get; } = [];

    public GpuSelectionOption? SelectedGpu
    {
        get => _selectedGpu;
        set
        {
            if (SetProperty(ref _selectedGpu, value))
            {
                if (value is not null)
                {
                    _preferredGpuBackend = value.Backend;
                    _preferredMainGpu = value.MainGpuIndex;
                    _preferredGpuLayers = value.GpuLayers;
                }
                OnPropertyChanged(nameof(SelectedGpuDetails));
                OnPropertyChanged(nameof(PreferredGpuBackend));
                OnPropertyChanged(nameof(PreferredMainGpu));
                OnPropertyChanged(nameof(PreferredGpuLayers));
            }
        }
    }

    public string SelectedGpuDetails => SelectedGpu is null
        ? "Auto-selects best available GPU (or CPU)."
        : SelectedGpu.Description;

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

    public RelayCommand RefreshGpusCommand { get; }

    /// <summary>
    /// Refreshes selectable GPU devices from the configured hardware probe.
    /// </summary>
    public void RefreshGpus()
    {
        IReadOnlyList<GpuSelectionOption> discovered;
        try
        {
            discovered = _gpuProvider is not null
                ? _gpuProvider()
                : [
                    new GpuSelectionOption("auto", "Auto (Prefer Discrete GPU)", "Automatically prefers your discrete GPU when available.", "auto", -1, -1, false),
                    new GpuSelectionOption("cpu", "CPU Only", "Runs all model layers on CPU threads.", "cpu", -1, 0, false)
                ];
        }
        catch
        {
            discovered = [
                new GpuSelectionOption("auto", "Auto (Prefer Discrete GPU)", "Automatically prefers your discrete GPU when available.", "auto", -1, -1, false),
                new GpuSelectionOption("cpu", "CPU Only", "Runs all model layers on CPU threads.", "cpu", -1, 0, false)
            ];
        }

        _dispatch(() =>
        {
            var prevBackend = _preferredGpuBackend;
            var prevMainGpu = _preferredMainGpu;
            AvailableGpus.Clear();
            foreach (var gpu in discovered)
            {
                AvailableGpus.Add(gpu);
            }

            GpuSelectionOption? match = null;
            if (string.Equals(prevBackend, "cpu", StringComparison.OrdinalIgnoreCase))
            {
                match = AvailableGpus.FirstOrDefault(g => string.Equals(g.Id, "cpu", StringComparison.Ordinal));
            }
            else if (prevMainGpu >= 0)
            {
                match = AvailableGpus.FirstOrDefault(g => g.MainGpuIndex == prevMainGpu && !string.Equals(g.Id, "auto", StringComparison.Ordinal));
            }

            SelectedGpu = match ?? AvailableGpus.FirstOrDefault();
        });
    }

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
                OnPropertyChanged(nameof(ModelButtonLabel));
                if (value is not null)
                {
                    ModelId = value.ModelId;
                }
            }
        }
    }

    /// <summary>
    /// Compact label for the top-right model picker button.
    /// </summary>
    public string ModelButtonLabel => string.IsNullOrWhiteSpace(ModelId) || string.Equals(ModelId, "default", StringComparison.OrdinalIgnoreCase)
        ? "Auto model"
        : ModelId;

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
                OnPropertyChanged(nameof(ModelButtonLabel));
            }
        }
    }

    public float Temperature
    {
        get => _temperature;
        set
        {
            if (SetProperty(ref _temperature, value) && !_syncingPresets)
            {
                SyncStylePresetFromSampling();
            }
        }
    }

    public float TopP
    {
        get => _topP;
        set
        {
            if (SetProperty(ref _topP, value) && !_syncingPresets)
            {
                SyncStylePresetFromSampling();
            }
        }
    }

    public int TopK
    {
        get => _topK;
        set
        {
            if (SetProperty(ref _topK, value) && !_syncingPresets)
            {
                SyncStylePresetFromSampling();
            }
        }
    }

    public float RepeatPenalty
    {
        get => _repeatPenalty;
        set => SetProperty(ref _repeatPenalty, value);
    }

    public int MaxTokens
    {
        get => _maxTokens;
        set
        {
            if (SetProperty(ref _maxTokens, value))
            {
                SubmitCommand.RaiseCanExecuteChanged();
                if (!_syncingPresets)
                {
                    SyncLengthPresetFromMaxTokens();
                }
            }
        }
    }

    /// <summary>
    /// Plain-language response style preset (<c>Precise</c>, <c>Balanced</c>, <c>Creative</c>, or <c>Custom</c>).
    /// </summary>
    public string SelectedStylePreset
    {
        get => _selectedStylePreset;
        private set
        {
            if (SetProperty(ref _selectedStylePreset, value))
            {
                OnPropertyChanged(nameof(IsPreciseStyle));
                OnPropertyChanged(nameof(IsBalancedStyle));
                OnPropertyChanged(nameof(IsCreativeStyle));
                OnPropertyChanged(nameof(StyleDescription));
                OnPropertyChanged(nameof(SamplingSummaryText));
            }
        }
    }

    /// <summary>
    /// Plain-language response length preset (<c>Short</c>, <c>Medium</c>, <c>Long</c>, or <c>Custom</c>).
    /// </summary>
    public string SelectedLengthPreset
    {
        get => _selectedLengthPreset;
        private set
        {
            if (SetProperty(ref _selectedLengthPreset, value))
            {
                OnPropertyChanged(nameof(IsShortLength));
                OnPropertyChanged(nameof(IsMediumLength));
                OnPropertyChanged(nameof(IsLongLength));
                OnPropertyChanged(nameof(LengthDescription));
                OnPropertyChanged(nameof(SamplingSummaryText));
            }
        }
    }

    public bool IsPreciseStyle
    {
        get => string.Equals(_selectedStylePreset, "Precise", StringComparison.Ordinal);
        set { if (value) ApplyStylePreset("Precise"); }
    }

    public bool IsBalancedStyle
    {
        get => string.Equals(_selectedStylePreset, "Balanced", StringComparison.Ordinal);
        set { if (value) ApplyStylePreset("Balanced"); }
    }

    public bool IsCreativeStyle
    {
        get => string.Equals(_selectedStylePreset, "Creative", StringComparison.Ordinal);
        set { if (value) ApplyStylePreset("Creative"); }
    }

    public bool IsShortLength
    {
        get => string.Equals(_selectedLengthPreset, "Short", StringComparison.Ordinal);
        set { if (value) ApplyLengthPreset("Short"); }
    }

    public bool IsMediumLength
    {
        get => string.Equals(_selectedLengthPreset, "Medium", StringComparison.Ordinal);
        set { if (value) ApplyLengthPreset("Medium"); }
    }

    public bool IsLongLength
    {
        get => string.Equals(_selectedLengthPreset, "Long", StringComparison.Ordinal);
        set { if (value) ApplyLengthPreset("Long"); }
    }

    public string StyleDescription => _selectedStylePreset switch
    {
        "Precise" => "Focused and factual (Temp 0.15) — great for code, debugging, and exact answers.",
        "Balanced" => "Clear and natural (Temp 0.70) — works well for almost every everyday question.",
        "Creative" => "Imaginative and vivid (Temp 1.15) — best for brainstorming, drafts, and ideas.",
        _ => string.Create(CultureInfo.InvariantCulture, $"Custom tuning (Temp {Temperature:0.##}, Top P {TopP:0.##}, Top K {TopK}).")
    };

    public string LengthDescription => _selectedLengthPreset switch
    {
        "Short" => "Very concise reply — 1 to 3 sentences (up to 64 tokens).",
        "Medium" => "Balanced detail — ~1–2 paragraphs (up to 512 tokens).",
        "Long" => "Deep dive or full code (up to 2,048 tokens).",
        _ => string.Create(CultureInfo.InvariantCulture, $"Custom limit (up to {MaxTokens:N0} tokens).")
    };

    public string SamplingSummaryText => $"{SelectedStylePreset} · {SelectedLengthPreset}";

    public string StopSequencesText
    {
        get => _stopSequencesText;
        set => SetProperty(ref _stopSequencesText, value);
    }

    public string StreamedResponse
    {
        get => _streamedResponse;
        private set
        {
            if (SetProperty(ref _streamedResponse, value))
            {
                OnPropertyChanged(nameof(IsWaitingForFirstToken));
            }
        }
    }

    public string SessionStatusText
    {
        get => _sessionStatusText;
        private set => SetProperty(ref _sessionStatusText, value);
    }

    /// <summary>
    /// High-level visual phase for dynamic status pills (<c>Idle</c>, <c>Working</c>, <c>Streaming</c>, <c>Completed</c>, <c>Cancelled</c>, <c>Error</c>).
    /// </summary>
    public string StatusPhase
    {
        get => _statusPhase;
        private set => SetProperty(ref _statusPhase, value);
    }

    /// <summary>
    /// Lively, user-friendly status label displayed in the top-right status badge and composer footer.
    /// </summary>
    public string StatusDisplayText
    {
        get => _statusDisplayText;
        private set => SetProperty(ref _statusDisplayText, value);
    }

    /// <summary>
    /// Live explanation of what GPUmesh is doing during prompt processing.
    /// </summary>
    public string ProcessingActivityText
    {
        get => _processingActivityText;
        private set => SetProperty(ref _processingActivityText, value);
    }

    /// <summary>
    /// Live throughput/timing telemetry shown alongside responses during and after streaming.
    /// </summary>
    public string LiveMetricsText
    {
        get => _liveMetricsText;
        private set
        {
            if (SetProperty(ref _liveMetricsText, value))
            {
                OnPropertyChanged(nameof(HasLiveMetrics));
            }
        }
    }

    public bool HasLiveMetrics => !string.IsNullOrEmpty(_liveMetricsText);

    public bool IsWaitingForFirstToken => IsStreaming && string.IsNullOrEmpty(StreamedResponse);

    public bool HasError => !string.IsNullOrEmpty(_lastError);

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
                OnPropertyChanged(nameof(IsWaitingForFirstToken));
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
                OnPropertyChanged(nameof(HasError));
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
    /// Applies a plain-language creativity preset (<c>Precise</c>, <c>Balanced</c>, or <c>Creative</c>).
    /// </summary>
    public void ApplyStylePreset(string preset)
    {
        (float temp, float topP, int topK, float repeatPenalty, string normalized) = preset switch
        {
            "Precise" => (0.15f, 0.80f, 15, 1.05f, "Precise"),
            "Balanced" => (0.70f, 0.90f, 40, 1.10f, "Balanced"),
            "Creative" => (1.15f, 0.95f, 80, 1.15f, "Creative"),
            _ => (Temperature, TopP, TopK, RepeatPenalty, "Custom")
        };

        _syncingPresets = true;
        try
        {
            Temperature = temp;
            TopP = topP;
            TopK = topK;
            RepeatPenalty = repeatPenalty;
            SelectedStylePreset = normalized;
        }
        finally
        {
            _syncingPresets = false;
        }
    }

    /// <summary>
    /// Applies a plain-language reply length preset (<c>Short</c>, <c>Medium</c>, or <c>Long</c>).
    /// </summary>
    public void ApplyLengthPreset(string preset)
    {
        (int maxTokens, string normalized) = preset switch
        {
            "Short" => (64, "Short"),
            "Medium" => (512, "Medium"),
            "Long" => (2048, "Long"),
            _ => (MaxTokens, "Custom")
        };

        _syncingPresets = true;
        try
        {
            MaxTokens = maxTokens;
            SelectedLengthPreset = normalized;
        }
        finally
        {
            _syncingPresets = false;
        }
    }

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
        PreferredGpuBackend = settings.PreferredGpuBackend;
        PreferredMainGpu = settings.PreferredMainGpu;
        PreferredGpuLayers = settings.PreferredGpuLayers;
        if (AvailableGpus.Count > 0)
        {
            GpuSelectionOption? match = string.Equals(_preferredGpuBackend, "cpu", StringComparison.OrdinalIgnoreCase)
                ? AvailableGpus.FirstOrDefault(g => string.Equals(g.Id, "cpu", StringComparison.Ordinal))
                : _preferredMainGpu >= 0
                    ? AvailableGpus.FirstOrDefault(g => g.MainGpuIndex == _preferredMainGpu && !string.Equals(g.Id, "auto", StringComparison.Ordinal))
                    : AvailableGpus.FirstOrDefault();
            SelectedGpu = match ?? AvailableGpus.FirstOrDefault();
        }
        SyncStylePresetFromSampling();
        SyncLengthPresetFromMaxTokens();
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
            _streamChunkCount = 0;
            SessionStatusText = "Idle";
            StatusPhase = "Idle";
            StatusDisplayText = "Ready for prompt";
            ProcessingActivityText = "Send a prompt to start distributed inference.";
            LiveMetricsText = string.Empty;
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
            _streamChunkCount = 0;
            SessionStatusText = lastAssistant is not null ? "Loaded" : "Idle";
            StatusPhase = "Idle";
            StatusDisplayText = lastAssistant is not null ? "History loaded · Ready" : "Ready for prompt";
            ProcessingActivityText = lastAssistant is not null
                ? "Loaded saved conversation. Type below to continue."
                : "Send a prompt to start distributed inference.";
            LiveMetricsText = string.Empty;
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
            RawPrompt = string.Empty;
            _streamStartedAtUtc = DateTimeOffset.UtcNow;
            _streamChunkCount = 0;
            StreamedResponse = string.Empty;
            SubmittedPrompt = promptText;
            ActiveSessionId = null;
            FinishReason = null;
            LastError = null;
            IsStreaming = true;
            SessionStatusText = "Submitting";
            StatusPhase = "Working";
            StatusDisplayText = "Dispatching prompt…";
            ProcessingActivityText = "Sending raw prompt to Coordinator (zero client tokenization)…";
            LiveMetricsText = "Starting…";
        });

        var stopSequences = ParseStopSequences(StopSequencesText);
        // Include full active conversation history as plain role/content messages so the
        // Coordinator can render multi-turn chat context (ADR-013: no client tokenization).
        var conversationMessages = BuildConversationMessages(existingThread, ActiveMessages, promptText);
        var request = new PromptSubmissionRequest(
            Prompt: promptText,
            ModelId: modelId,
            SamplingConfig: new SamplingConfig(
                Temperature: Temperature,
                TopP: TopP,
                TopK: TopK,
                RepeatPenalty: RepeatPenalty,
                Greedy: Temperature <= 0.0f),
            StopConfig: new StopConfig(
                MaxTokens: MaxTokens,
                EosTokenIds: [],
                StopSequences: stopSequences),
            MainGpu: SelectedGpu?.MainGpuIndex ?? (PreferredMainGpu >= 0 ? PreferredMainGpu : null),
            GpuLayers: SelectedGpu?.GpuLayers ?? PreferredGpuLayers,
            GpuBackend: SelectedGpu?.Backend ?? PreferredGpuBackend,
            Messages: conversationMessages);

        Exception? submitError = null;
        try
        {
            await _controller.RunAsync(request).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            _dispatch(() =>
            {
                SessionStatusText = SessionState.Cancelled.ToString();
                StatusPhase = "Cancelled";
                StatusDisplayText = "Stopped · partial kept";
                ProcessingActivityText = "Generation paused by user — partial response preserved.";
            });
        }
        catch (Exception ex)
        {
            submitError = ex;
            _dispatch(() =>
            {
                LastError = ex.Message;
                SessionStatusText = $"Error ({_controller.State}): {ex.Message}";
                StatusPhase = "Error";
                StatusDisplayText = "Pipeline interrupted";
                ProcessingActivityText = ex.Message;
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
            UpdateDynamicState(state);
            OnPropertyChanged(nameof(ControllerState));
        });
    }

    private void OnControllerTokenReceived(object? sender, TokenChunkEvent chunk)
    {
        _dispatch(() =>
        {
            ActiveSessionId = _controller.SessionId;
            if (!string.IsNullOrEmpty(chunk.TextChunk))
            {
                _streamChunkCount++;
            }

            StreamedResponse = _controller.AccumulatedText;
            UpdateLiveStreamingTelemetry();

            if (chunk.IsFinal)
            {
                FinishReason = chunk.FinishReason;
            }
        });
    }

    private void UpdateDynamicState(SessionState state)
    {
        var elapsedSeconds = Math.Max(0.0, (DateTimeOffset.UtcNow - _streamStartedAtUtc).TotalSeconds);
        switch (state)
        {
            case SessionState.Allocating:
                StatusPhase = "Working";
                StatusDisplayText = "Spinning up GPU pipeline…";
                ProcessingActivityText = "Reserving model layers & KV cache across GPU workers…";
                LiveMetricsText = "Allocating…";
                break;

            case SessionState.Prefilling:
                StatusPhase = "Working";
                StatusDisplayText = "Warming context & thinking…";
                ProcessingActivityText = "Reading prompt context & computing first token…";
                LiveMetricsText = elapsedSeconds >= 0.2
                    ? string.Create(CultureInfo.InvariantCulture, $"Prefilling · {elapsedSeconds:0.0}s")
                    : "Prefilling…";
                break;

            case SessionState.Decoding:
                StatusPhase = "Streaming";
                UpdateLiveStreamingTelemetry();
                break;

            case SessionState.Completed:
                StatusPhase = "Completed";
                StatusDisplayText = _streamChunkCount > 0
                    ? string.Create(CultureInfo.InvariantCulture, $"Done · {_streamChunkCount} chunks in {elapsedSeconds:0.0}s")
                    : "Done · Ready";
                ProcessingActivityText = string.Create(
                    CultureInfo.InvariantCulture,
                    $"Completed in {elapsedSeconds:0.0}s · {_streamChunkCount} chunks streamed.");
                LiveMetricsText = FormatMetrics(_streamChunkCount, elapsedSeconds);
                break;

            case SessionState.Cancelled:
                StatusPhase = "Cancelled";
                StatusDisplayText = "Stopped · partial kept";
                ProcessingActivityText = "Generation paused by user — partial response preserved.";
                LiveMetricsText = FormatMetrics(_streamChunkCount, elapsedSeconds);
                break;

            case SessionState.AllocationFailed:
            case SessionState.PrefillFailed:
            case SessionState.WorkerLost:
                StatusPhase = "Error";
                StatusDisplayText = "Pipeline interrupted";
                ProcessingActivityText = state switch
                {
                    SessionState.AllocationFailed => "No GPU worker could allocate the model layers.",
                    SessionState.PrefillFailed => "Worker failed while processing the prompt context.",
                    _ => "A worker disconnected mid-generation."
                };
                LiveMetricsText = FormatMetrics(_streamChunkCount, elapsedSeconds);
                break;

            default:
                StatusPhase = "Idle";
                StatusDisplayText = "Ready for prompt";
                ProcessingActivityText = "Send a prompt to start distributed inference.";
                LiveMetricsText = string.Empty;
                break;
        }
    }

    private void UpdateLiveStreamingTelemetry()
    {
        var elapsedSeconds = Math.Max(0.0, (DateTimeOffset.UtcNow - _streamStartedAtUtc).TotalSeconds);
        StatusPhase = "Streaming";
        StatusDisplayText = string.Create(CultureInfo.InvariantCulture, $"Streaming live · {_streamChunkCount} chunks");
        ProcessingActivityText = "Streaming response tokens live from GPU cluster…";
        LiveMetricsText = FormatMetrics(_streamChunkCount, elapsedSeconds);
    }

    private static string FormatMetrics(int chunks, double elapsedSeconds)
    {
        if (chunks <= 0)
        {
            return elapsedSeconds >= 0.1
                ? string.Create(CultureInfo.InvariantCulture, $"{elapsedSeconds:0.0}s")
                : string.Empty;
        }

        if (elapsedSeconds >= 0.15)
        {
            var rate = chunks / elapsedSeconds;
            return string.Create(CultureInfo.InvariantCulture, $"{chunks} chunks · {rate:0.0}/s · {elapsedSeconds:0.0}s");
        }

        return string.Create(CultureInfo.InvariantCulture, $"{chunks} chunks");
    }

    private void SyncStylePresetFromSampling()
    {
        const float eps = 0.01f;
        if (Math.Abs(_temperature - 0.15f) < eps && Math.Abs(_topP - 0.80f) < eps && _topK == 15)
        {
            SelectedStylePreset = "Precise";
        }
        else if (Math.Abs(_temperature - 0.70f) < eps && Math.Abs(_topP - 0.90f) < eps && _topK == 40)
        {
            SelectedStylePreset = "Balanced";
        }
        else if (Math.Abs(_temperature - 1.15f) < eps && Math.Abs(_topP - 0.95f) < eps && _topK == 80)
        {
            SelectedStylePreset = "Creative";
        }
        else
        {
            SelectedStylePreset = "Custom";
            OnPropertyChanged(nameof(StyleDescription));
        }
    }

    private void SyncLengthPresetFromMaxTokens()
    {
        SelectedLengthPreset = _maxTokens switch
        {
            64 => "Short",
            512 => "Medium",
            2048 => "Long",
            _ => "Custom"
        };
        if (string.Equals(SelectedLengthPreset, "Custom", StringComparison.Ordinal))
        {
            OnPropertyChanged(nameof(LengthDescription));
        }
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

    private static IReadOnlyList<ChatMessageInput> BuildConversationMessages(
        ChatThreadRecord? existingThread,
        ObservableCollection<ChatMessageRecord> activeMessages,
        string currentUserPrompt)
    {
        var messages = new List<ChatMessageInput>();
        IEnumerable<ChatMessageRecord> prior = activeMessages.Count > 0
            ? activeMessages
            : (existingThread?.Messages ?? []);

        foreach (var msg in prior)
        {
            if (string.IsNullOrWhiteSpace(msg.Content))
            {
                continue;
            }

            var role = msg.Role?.Trim().ToLowerInvariant() switch
            {
                "assistant" => "assistant",
                "system" => "system",
                _ => "user"
            };
            messages.Add(new ChatMessageInput(role, msg.Content));
        }

        messages.Add(new ChatMessageInput("user", currentUserPrompt));
        return messages;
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
