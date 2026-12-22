using System.Text;
using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;

namespace GPUmesh.Runtime;

/// <summary>
/// Orchestrates a single raw-prompt inference session over <see cref="ICoordinatorClient"/>.
/// Performs no client-side tokenization (ADR-013) and safely discards up to one in-flight token
/// received after cancellation (ADR-022).
/// </summary>
public sealed class SessionStreamController
{
    private readonly ICoordinatorClient _client;
    private readonly Lock _gate = new();
    private readonly StringBuilder _accumulated = new();

    private SessionState _state = SessionState.Created;
    private string? _sessionId;
    private string? _jobId;
    private string? _finishReason;
    private CancellationTokenSource? _streamCts;
    private bool _isRunning;
    private int _cancelRequested;
    private int _cancelRpcSent;
    private int _discardedPostCancelTokens;

    public SessionStreamController(ICoordinatorClient client)
    {
        ArgumentNullException.ThrowIfNull(client);
        _client = client;
    }

    public SessionState State
    {
        get
        {
            lock (_gate)
            {
                return _state;
            }
        }
    }

    public string? SessionId
    {
        get
        {
            lock (_gate)
            {
                return _sessionId;
            }
        }
    }

    public string? JobId
    {
        get
        {
            lock (_gate)
            {
                return _jobId;
            }
        }
    }

    public string? FinishReason
    {
        get
        {
            lock (_gate)
            {
                return _finishReason;
            }
        }
    }

    public int DiscardedPostCancelTokens => Volatile.Read(ref _discardedPostCancelTokens);

    public string AccumulatedText
    {
        get
        {
            lock (_gate)
            {
                return _accumulated.ToString();
            }
        }
    }

    public event EventHandler<SessionState>? StateChanged;

    public event EventHandler<TokenChunkEvent>? TokenReceived;

    /// <summary>
    /// Submits the raw prompt as-is (without tokenization or chat-template rewriting)
    /// and streams detokenized UTF-8 chunks until completion or cancellation.
    /// </summary>
    public async Task RunAsync(PromptSubmissionRequest request, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        request.Validate();

        CancellationTokenSource runCts;
        lock (_gate)
        {
            if (_isRunning)
            {
                throw new InvalidOperationException("A session stream is already running on this controller.");
            }

            _isRunning = true;
            _accumulated.Clear();
            _sessionId = null;
            _jobId = null;
            _finishReason = null;
            Volatile.Write(ref _cancelRequested, 0);
            Volatile.Write(ref _cancelRpcSent, 0);
            Volatile.Write(ref _discardedPostCancelTokens, 0);

            runCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            _streamCts = runCts;
        }

        try
        {
            TransitionState(SessionState.Allocating);

            var response = await _client.SubmitPromptAsync(request, runCts.Token).ConfigureAwait(false);
            lock (_gate)
            {
                _sessionId = response.SessionId;
                _jobId = response.JobId;
            }

            if (Volatile.Read(ref _cancelRequested) != 0 || runCts.IsCancellationRequested)
            {
                await TrySendCancelOnceAsync(response.SessionId, CancellationToken.None).ConfigureAwait(false);
                TransitionState(SessionState.Cancelled);
                return;
            }

            var initialState = response.SessionState == SessionState.Unspecified
                ? SessionState.Prefilling
                : response.SessionState;
            TransitionState(initialState);

            await foreach (var chunk in _client.StreamTokensAsync(response.SessionId, runCts.Token).ConfigureAwait(false))
            {
                // ADR-022: allow and discard up to one in-flight token after cancellation, then stop.
                if (Volatile.Read(ref _cancelRequested) != 0)
                {
                    Interlocked.Increment(ref _discardedPostCancelTokens);
                    break;
                }

                if (!chunk.IsFinal && State != SessionState.Decoding)
                {
                    TransitionState(SessionState.Decoding);
                }

                if (!string.IsNullOrEmpty(chunk.TextChunk))
                {
                    lock (_gate)
                    {
                        _accumulated.Append(chunk.TextChunk);
                    }
                }

                if (chunk.IsFinal)
                {
                    lock (_gate)
                    {
                        _finishReason = chunk.FinishReason;
                    }
                }

                TokenReceived?.Invoke(this, chunk);

                if (Volatile.Read(ref _cancelRequested) != 0)
                {
                    // Wait for cancellation semantics if caller cancelled inside TokenReceived;
                    // allow loop to observe at most one in-flight token if the stream yields one.
                    continue;
                }

                if (chunk.IsFinal)
                {
                    TransitionState(SessionState.Completed);
                    return;
                }
            }

            if (Volatile.Read(ref _cancelRequested) != 0 || runCts.IsCancellationRequested)
            {
                TransitionState(SessionState.Cancelled);
            }
            else if (!IsTerminalState(State))
            {
                TransitionState(SessionState.Completed);
            }
        }
        catch (OperationCanceledException) when (Volatile.Read(ref _cancelRequested) != 0 || ct.IsCancellationRequested)
        {
            TransitionState(SessionState.Cancelled);
        }
        catch
        {
            var failureState = State switch
            {
                SessionState.Allocating => SessionState.AllocationFailed,
                SessionState.Prefilling => SessionState.PrefillFailed,
                _ => SessionState.WorkerLost
            };
            TransitionState(failureState);
            throw;
        }
        finally
        {
            lock (_gate)
            {
                _isRunning = false;
                _streamCts = null;
            }
            runCts.Dispose();
        }
    }

    /// <summary>
    /// Requests cancellation of the active session. Idempotent and safe to invoke concurrently
    /// or from within <see cref="TokenReceived"/>.
    /// </summary>
    public async Task CancelAsync(CancellationToken ct = default)
    {
        if (IsTerminalState(State))
        {
            return;
        }

        Volatile.Write(ref _cancelRequested, 1);

        string? sessionId;
        CancellationTokenSource? streamCts;
        lock (_gate)
        {
            sessionId = _sessionId;
            streamCts = _streamCts;
        }

        if (!string.IsNullOrWhiteSpace(sessionId))
        {
            await TrySendCancelOnceAsync(sessionId, ct).ConfigureAwait(false);
        }

        try
        {
            streamCts?.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // Stream already completed and disposed its token source.
        }
    }

    private async Task TrySendCancelOnceAsync(string sessionId, CancellationToken ct)
    {
        if (Interlocked.Exchange(ref _cancelRpcSent, 1) != 0)
        {
            return;
        }

        await _client.CancelSessionAsync(sessionId, ct).ConfigureAwait(false);
    }

    private void TransitionState(SessionState nextState)
    {
        bool changed;
        lock (_gate)
        {
            changed = _state != nextState;
            _state = nextState;
        }

        if (changed)
        {
            StateChanged?.Invoke(this, nextState);
        }
    }

    private static bool IsTerminalState(SessionState state) => state is
        SessionState.Completed or
        SessionState.Evicted or
        SessionState.AllocationFailed or
        SessionState.PrefillFailed or
        SessionState.WorkerLost or
        SessionState.RecoveryRequired or
        SessionState.Cancelled or
        SessionState.Expired;
}
