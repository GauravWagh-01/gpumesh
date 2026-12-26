using System.Runtime.CompilerServices;
using System.Text;
using GPUmesh.Hardware;
using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;
using GPUmesh.Runtime;
using GPUmesh.Security;

var tests = new (string Name, Func<Task> Run)[]
{
    ("NvidiaSmiParser_MultiGpu_ParsesMiBToBytesAndFields", () => Task.Run(TestNvidiaSmiMultiGpu)),
    ("NvidiaSmiParser_EmptyAndWhitespace_ReturnsEmpty", () => Task.Run(TestNvidiaSmiEmpty)),
    ("NvidiaSmiParser_MalformedLines_SkipsBadAndKeepsValid", () => Task.Run(TestNvidiaSmiMalformed)),
    ("SystemHardwareProbe_LiveHostAndPluggableGpu_ReturnsSaneSnapshot", () => Task.Run(TestHardwareProbeLive)),
    ("SystemHardwareProbe_NullOrThrowingGpuProvider_ReturnsEmptyGpus", () => Task.Run(TestHardwareProbeNoGpu)),
    ("SessionStreamController_StreamsAndCompletesOnIsFinal", TestSessionStreamCompletes),
    ("SessionStreamController_CancelDiscardsOneInFlightToken", TestSessionStreamCancelDiscardsInFlight),
    ("SessionStreamController_CancelDuringWait_TransitionsToCancelled", TestSessionStreamCancelDuringWait),
    ("JsonFileSettingsStore_RoundTripSaveAndLoad", TestSettingsRoundTrip),
    ("JsonFileSettingsStore_MissingFile_ReturnsDefaults", TestSettingsMissingFileDefaults),
    ("JsonFileSettingsStore_AtomicSave_LeavesNoTmpFiles", TestSettingsAtomicNoTmp),
    ("JsonChatHistoryStore_RoundTripSortAndDelete", TestChatHistoryStoreRoundTripSortAndDelete),
    ("JsonChatHistoryStore_RenamePersistsAndRejectsTraversal", TestChatHistoryStoreRename),
    ("ArtifactIntegrity_FipsAbcVector_MatchesExpected", () => Task.Run(TestArtifactIntegrityFipsVector)),
    ("ArtifactIntegrity_Verify_CaseInsensitiveAndRejectsTamperAndBadHex", () => Task.Run(TestArtifactIntegrityVerifyCases)),
    ("HmacManifestVerifier_ValidTamperedAndWrongKey", () => Task.Run(TestHmacManifestVerifier)),
    ("WorkerTokenAuth_GeneratesUnique32ByteTokensAndVerifiesConstantTime", () => Task.Run(TestWorkerTokenAuth))
};

var passed = 0;
var failed = 0;

foreach (var (name, run) in tests)
{
    try
    {
        await run();
        Console.WriteLine($"[PASS] {name}");
        passed++;
    }
    catch (Exception ex)
    {
        Console.Error.WriteLine($"[FAIL] {name}: {ex.Message}");
        failed++;
    }
}

Console.WriteLine($"Summary: {passed} passed, {failed} failed ({tests.Length} total).");
return failed == 0 ? 0 : 1;

static void Assert(bool condition, string message)
{
    if (!condition)
    {
        throw new InvalidOperationException(message);
    }
}

static void AssertEqual<T>(T expected, T actual, string message)
{
    if (!EqualityComparer<T>.Default.Equals(expected, actual))
    {
        throw new InvalidOperationException($"{message}. Expected: '{expected}', Actual: '{actual}'.");
    }
}

static void TestNvidiaSmiMultiGpu()
{
    const string csv = """
        NVIDIA GeForce RTX 4090, 24564, 20000, 12, 560.94
        NVIDIA RTX A6000, 49140, 48000, 0.5, 555.42
        """;

    var gpus = NvidiaSmiParser.ParseCsv(csv);
    AssertEqual(2, gpus.Count, "GPU count");

    AssertEqual("NVIDIA GeForce RTX 4090", gpus[0].Name, "GPU 0 name");
    AssertEqual(24564UL * 1024UL * 1024UL, gpus[0].TotalVramBytes, "GPU 0 total VRAM bytes");
    AssertEqual(20000UL * 1024UL * 1024UL, gpus[0].FreeVramBytes, "GPU 0 free VRAM bytes");
    AssertEqual(12.0, gpus[0].UtilizationPercent, "GPU 0 utilization");
    AssertEqual("560.94", gpus[0].DriverVersion, "GPU 0 driver");

    AssertEqual("NVIDIA RTX A6000", gpus[1].Name, "GPU 1 name");
    AssertEqual(49140UL * 1024UL * 1024UL, gpus[1].TotalVramBytes, "GPU 1 total VRAM bytes");
    AssertEqual(48000UL * 1024UL * 1024UL, gpus[1].FreeVramBytes, "GPU 1 free VRAM bytes");
    AssertEqual(0.5, gpus[1].UtilizationPercent, "GPU 1 utilization");
    AssertEqual("555.42", gpus[1].DriverVersion, "GPU 1 driver");
}

static void TestNvidiaSmiEmpty()
{
    AssertEqual(0, NvidiaSmiParser.ParseCsv(string.Empty).Count, "Empty string");
    AssertEqual(0, NvidiaSmiParser.ParseCsv("   \r\n\t\n  ").Count, "Whitespace string");
    AssertEqual(0, NvidiaSmiParser.ParseCsv(null!).Count, "Null string");
}

static void TestNvidiaSmiMalformed()
{
    const string csv = """
        not,enough,columns
        BadNumbers, abc, 1024, 50, 560.10
        NegUtil, 8192, 4096, -5, 560.10
        OverUtil, 8192, 4096, 150, 560.10
        , 8192, 4096, 10, 560.10
        Extra, 8192, 4096, 10, 560.10, bogus
        NVIDIA GeForce RTX 3080, 10240, 9000, 33, 560.94
        """;

    var gpus = NvidiaSmiParser.ParseCsv(csv);
    AssertEqual(1, gpus.Count, "Only valid line should be parsed");
    AssertEqual("NVIDIA GeForce RTX 3080", gpus[0].Name, "Valid GPU name");
}

static void TestHardwareProbeLive()
{
    var probe = new SystemHardwareProbe(() => "NVIDIA T4, 15360, 14000, 7, 535.183");
    var snapshot = probe.CaptureSnapshot();

    Assert(!string.IsNullOrWhiteSpace(snapshot.Hostname), "Hostname should be populated");
    Assert(!string.IsNullOrWhiteSpace(snapshot.OsDescription), "OS description should be populated");
    Assert(snapshot.CpuCores >= 1, "CPU cores should be >= 1");
    Assert(snapshot.TotalRamBytes > 0, "Total RAM should be > 0");
    Assert(snapshot.AvailableRamBytes <= snapshot.TotalRamBytes, "Available RAM should not exceed total RAM");
    AssertEqual(1, snapshot.Gpus.Count, "Pluggable GPU count");
}

static void TestHardwareProbeNoGpu()
{
    var nullProbe = new SystemHardwareProbe(() => null);
    AssertEqual(0, nullProbe.CaptureSnapshot().Gpus.Count, "Null GPU provider yields 0 GPUs");

    var throwingProbe = new SystemHardwareProbe(() => throw new InvalidOperationException("no gpu"));
    AssertEqual(0, throwingProbe.CaptureSnapshot().Gpus.Count, "Throwing GPU provider yields 0 GPUs");
}

static async Task TestSessionStreamCompletes()
{
    const string rawPrompt = "  <|system|>Keep raw whitespace!\nHello";
    var chunks = new[]
    {
        new TokenChunkEvent("sess-1", 0, "Hello", IsFinal: false),
        new TokenChunkEvent("sess-1", 1, ", ", IsFinal: false),
        new TokenChunkEvent("sess-1", 2, "world!", IsFinal: true, FinishReason: "eos")
    };

    var client = new FakeCoordinatorClient(chunks);
    var controller = new SessionStreamController(client);
    var states = new List<SessionState>();
    var receivedChunks = new List<TokenChunkEvent>();

    controller.StateChanged += (_, state) => states.Add(state);
    controller.TokenReceived += (_, chunk) => receivedChunks.Add(chunk);

    var request = new PromptSubmissionRequest(
        Prompt: rawPrompt,
        ModelId: "llama-3-8b",
        SamplingConfig: new SamplingConfig(),
        StopConfig: new StopConfig(MaxTokens: 64, EosTokenIds: [2]));

    await controller.RunAsync(request);

    AssertEqual(rawPrompt, client.LastSubmittedRequest?.Prompt, "Raw prompt must not be mutated or tokenized");
    AssertEqual("sess-1", controller.SessionId, "SessionId");
    AssertEqual("job-1", controller.JobId, "JobId");
    AssertEqual("Hello, world!", controller.AccumulatedText, "AccumulatedText");
    AssertEqual(3, receivedChunks.Count, "Received chunk count");
    AssertEqual("eos", controller.FinishReason, "FinishReason");
    AssertEqual(0, controller.DiscardedPostCancelTokens, "DiscardedPostCancelTokens");
    AssertEqual(SessionState.Completed, controller.State, "Final state");
    Assert(states.Contains(SessionState.Allocating), "Observed Allocating state");
    Assert(states.Contains(SessionState.Decoding), "Observed Decoding state");
    AssertEqual(SessionState.Completed, states[^1], "Last state event is Completed");
}

static async Task TestSessionStreamCancelDiscardsInFlight()
{
    var chunks = new[]
    {
        new TokenChunkEvent("sess-2", 0, "First", IsFinal: false),
        new TokenChunkEvent("sess-2", 1, "-INFLIGHT", IsFinal: false),
        new TokenChunkEvent("sess-2", 2, "-NEVER", IsFinal: true, FinishReason: "length")
    };

    var client = new FakeCoordinatorClient(chunks, ignoreCancellationForInFlightToken: true);
    var controller = new SessionStreamController(client);
    var received = new List<string>();

    controller.TokenReceived += (_, chunk) =>
    {
        received.Add(chunk.TextChunk);
        if (chunk.SequencePos == 0)
        {
            controller.CancelAsync().GetAwaiter().GetResult();
        }
    };

    var request = new PromptSubmissionRequest(
        Prompt: "Count slowly",
        ModelId: "llama-3-8b",
        SamplingConfig: new SamplingConfig(),
        StopConfig: new StopConfig(MaxTokens: 32, EosTokenIds: [2]));

    await controller.RunAsync(request);

    AssertEqual("First", controller.AccumulatedText, "In-flight post-cancel token must be discarded");
    AssertEqual(1, received.Count, "Only pre-cancel token should raise TokenReceived");
    AssertEqual(1, controller.DiscardedPostCancelTokens, "Exactly one in-flight token discarded");
    AssertEqual(1, client.CancelCallCount, "CancelSessionAsync called once");
    AssertEqual(SessionState.Cancelled, controller.State, "Final state is Cancelled");
}

static async Task TestSessionStreamCancelDuringWait()
{
    var firstTokenSeen = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
    var client = new BlockingCoordinatorClient(firstTokenSeen);
    var controller = new SessionStreamController(client);

    var request = new PromptSubmissionRequest(
        Prompt: "Block after first",
        ModelId: "llama-3-8b",
        SamplingConfig: new SamplingConfig(),
        StopConfig: new StopConfig(MaxTokens: 32, EosTokenIds: [2]));

    var runTask = controller.RunAsync(request);
    await firstTokenSeen.Task.WaitAsync(TimeSpan.FromSeconds(5));
    await controller.CancelAsync();
    await runTask.WaitAsync(TimeSpan.FromSeconds(5));

    AssertEqual("Partial", controller.AccumulatedText, "Accumulated partial output retained");
    AssertEqual(1, client.CancelCallCount, "CancelSessionAsync called once");
    AssertEqual(SessionState.Cancelled, controller.State, "Final state is Cancelled");
}

static async Task TestSettingsRoundTrip()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-settings-{Guid.NewGuid():N}");
    var filePath = Path.Combine(tempDir, "settings.json");
    try
    {
        var store = new JsonFileSettingsStore(filePath);
        var expected = new DesktopSettings(
            CoordinatorBaseUrl: "https://coordinator.local:9443",
            DefaultModelId: "qwen2.5-32b",
            DefaultMaxTokens: 2048,
            DefaultTemperature: 0.35f,
            LocalCacheDirectory: Path.Combine(tempDir, "models"));

        await store.SaveAsync(expected);
        var actual = await store.LoadAsync();
        AssertEqual(expected, actual, "Settings round-trip");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static async Task TestSettingsMissingFileDefaults()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-missing-{Guid.NewGuid():N}");
    var filePath = Path.Combine(tempDir, "does-not-exist.json");
    var defaults = DesktopSettings.CreateDefault(Path.Combine(tempDir, "cache"));
    var store = new JsonFileSettingsStore(filePath, defaults);

    var loaded = await store.LoadAsync();
    AssertEqual(defaults, loaded, "Missing file returns configured defaults");
    Assert(!Directory.Exists(tempDir), "LoadAsync must not create missing directory");
}

static async Task TestSettingsAtomicNoTmp()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-atomic-{Guid.NewGuid():N}");
    var filePath = Path.Combine(tempDir, "settings.json");
    try
    {
        var store = new JsonFileSettingsStore(filePath);
        var first = DesktopSettings.CreateDefault(Path.Combine(tempDir, "cache1"));
        var second = first with { DefaultMaxTokens = 1024, DefaultModelId = "updated-model" };

        await store.SaveAsync(first);
        await store.SaveAsync(second);

        var files = Directory.GetFiles(tempDir);
        AssertEqual(1, files.Length, "Only final settings file should remain");
        Assert(!files.Any(f => f.EndsWith(".tmp", StringComparison.OrdinalIgnoreCase)), "No leftover .tmp files");
        AssertEqual(second, await store.LoadAsync(), "Overwritten settings match latest save");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static async Task TestChatHistoryStoreRoundTripSortAndDelete()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-chathistory-{Guid.NewGuid():N}");
    try
    {
        var store = new JsonChatHistoryStore(tempDir);

        // Missing directory returns empty list without creating it
        var initial = await store.ListThreadsAsync();
        AssertEqual(0, initial.Count, "Initial empty thread list");
        Assert(!Directory.Exists(tempDir), "ListThreadsAsync must not create missing directory");

        var t0 = new DateTimeOffset(2026, 12, 23, 8, 0, 0, TimeSpan.Zero);
        var older = new ChatThreadRecord(
            ThreadId: "thread-older",
            Title: "Older Chat",
            ModelId: "llama-3.2-3b",
            CreatedAtUtc: t0,
            UpdatedAtUtc: t0.AddMinutes(5),
            Messages: [new ChatMessageRecord("user", "hi", t0)]);

        var newer = new ChatThreadRecord(
            ThreadId: "thread-newer",
            Title: "Newer Chat",
            ModelId: "qwen2.5-7b",
            CreatedAtUtc: t0.AddMinutes(10),
            UpdatedAtUtc: t0.AddMinutes(20),
            Messages:
            [
                new ChatMessageRecord("user", "hello", t0.AddMinutes(10)),
                new ChatMessageRecord("assistant", "world", t0.AddMinutes(11), FinishReason: "EOS_TOKEN")
            ]);

        await store.SaveThreadAsync(older);
        await store.SaveThreadAsync(newer);

        // No .tmp files left behind
        var files = Directory.GetFiles(tempDir);
        AssertEqual(2, files.Length, "Two thread json files expected");
        Assert(!files.Any(f => f.EndsWith(".tmp", StringComparison.OrdinalIgnoreCase)), "No leftover .tmp files");

        // ListThreadsAsync sorted newest-first by UpdatedAtUtc
        var listed = await store.ListThreadsAsync();
        AssertEqual(2, listed.Count, "Listed thread count");
        AssertEqual("thread-newer", listed[0].ThreadId, "Newest thread should be first");
        AssertEqual("thread-older", listed[1].ThreadId, "Older thread should be second");

        // LoadThreadAsync round-trip
        var loaded = await store.LoadThreadAsync("thread-newer");
        Assert(loaded is not null, "Loaded thread should not be null");
        AssertEqual(newer.Title, loaded!.Title, "Loaded title");
        AssertEqual(newer.ModelId, loaded.ModelId, "Loaded modelId");
        AssertEqual(2, loaded.Messages.Count, "Loaded message count");
        AssertEqual("EOS_TOKEN", loaded.Messages[1].FinishReason, "Loaded finishReason");

        var missing = await store.LoadThreadAsync("does-not-exist");
        Assert(missing is null, "Missing thread should return null");

        // DeleteThreadAsync removes thread
        await store.DeleteThreadAsync("thread-older");
        var afterDelete = await store.ListThreadsAsync();
        AssertEqual(1, afterDelete.Count, "Remaining thread count after delete");
        AssertEqual("thread-newer", afterDelete[0].ThreadId, "Remaining thread ID");

        // Path traversal rejection across Load, Save, Delete
        foreach (var badId in new[] { "../escape", "..\\escape", "sub/thread", "sub\\thread", "..", ".", "a..b", " " })
        {
            await AssertThrowsArgumentAsync(() => store.LoadThreadAsync(badId), $"LoadThreadAsync({badId})");
            await AssertThrowsArgumentAsync(() => store.DeleteThreadAsync(badId), $"DeleteThreadAsync({badId})");
            await AssertThrowsArgumentAsync(() => store.SaveThreadAsync(newer with { ThreadId = badId }), $"SaveThreadAsync({badId})");
        }
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static async Task TestChatHistoryStoreRename()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-chat-rename-{Guid.NewGuid():N}");
    try
    {
        var store = new JsonChatHistoryStore(tempDir);
        var t0 = new DateTimeOffset(2026, 12, 26, 8, 0, 0, TimeSpan.Zero);
        var thread = new ChatThreadRecord(
            ThreadId: "thread-rename",
            Title: "Original Title",
            ModelId: "llama-3.2-3b",
            CreatedAtUtc: t0,
            UpdatedAtUtc: t0,
            Messages: [new ChatMessageRecord("user", "hi", t0)]);
        await store.SaveThreadAsync(thread);

        var renamed = await store.RenameThreadAsync("thread-rename", "  New Title  ");
        Assert(renamed is not null, "RenameThreadAsync returns updated thread");
        AssertEqual("New Title", renamed!.Title, "RenameThreadAsync trims and updates title");
        Assert(renamed.UpdatedAtUtc >= t0, "RenameThreadAsync advances UpdatedAtUtc");
        AssertEqual("New Title", (await store.LoadThreadAsync("thread-rename"))?.Title, "Renamed title persisted");

        Assert(await store.RenameThreadAsync("missing-thread", "New Title") is null, "Renaming missing thread returns null");

        foreach (var badId in new[] { "../escape", "..\\escape", "sub/thread", "..", " " })
        {
            await AssertThrowsArgumentAsync(() => store.RenameThreadAsync(badId, "New Title"), $"RenameThreadAsync({badId})");
        }
        await AssertThrowsArgumentAsync(() => store.RenameThreadAsync("thread-rename", "  "), "RenameThreadAsync(blank title)");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static async Task AssertThrowsArgumentAsync(Func<Task> action, string label)
{
    try
    {
        await action();
    }
    catch (ArgumentException)
    {
        return;
    }

    throw new InvalidOperationException($"{label}: expected ArgumentException, but none was thrown.");
}

static void TestArtifactIntegrityFipsVector()
{
    // FIPS 180-4 SHA-256 test vector for "abc"
    const string expectedHex = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    var data = Encoding.ASCII.GetBytes("abc");

    var actualHex = ArtifactIntegrity.ComputeSha256Hex(data);
    AssertEqual(expectedHex, actualHex, "FIPS 180-4 'abc' SHA-256 vector");
    Assert(ArtifactIntegrity.VerifySha256Hex(data, expectedHex), "Verify exact lowercase vector");
}

static void TestArtifactIntegrityVerifyCases()
{
    const string expectedUpper = "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD";
    var data = Encoding.ASCII.GetBytes("abc");
    var tampered = Encoding.ASCII.GetBytes("abd");

    Assert(ArtifactIntegrity.VerifySha256Hex(data, expectedUpper), "Case-insensitive uppercase hex must verify");
    Assert(!ArtifactIntegrity.VerifySha256Hex(tampered, expectedUpper), "Tampered data must fail verification");
    Assert(!ArtifactIntegrity.VerifySha256Hex(data, "abcd"), "Short hex must fail verification");
    Assert(!ArtifactIntegrity.VerifySha256Hex(data, new string('z', 64)), "Non-hex chars must fail verification");
    Assert(!ArtifactIntegrity.VerifySha256Hex(data, string.Empty), "Empty hex must fail verification");
}

static void TestHmacManifestVerifier()
{
    var key = Encoding.UTF8.GetBytes("gpumesh-manifest-signing-key-v1");
    var wrongKey = Encoding.UTF8.GetBytes("gpumesh-manifest-signing-key-v2");
    var manifest = Encoding.UTF8.GetBytes("""{"model":"llama-3-8b","shards":2}""");
    var tampered = Encoding.UTF8.GetBytes("""{"model":"llama-3-8b","shards":3}""");

    var verifier = new HmacManifestVerifier(key);
    var otherVerifier = new HmacManifestVerifier(wrongKey);

    var signature = verifier.SignManifest(manifest);
    AssertEqual(64, signature.Length, "HMAC-SHA256 hex length");
    Assert(verifier.VerifyManifest(manifest, signature), "Valid signature must verify");
    Assert(verifier.VerifyManifest(manifest, signature.ToUpperInvariant()), "Uppercase signature must verify");
    Assert(!verifier.VerifyManifest(tampered, signature), "Tampered manifest must be rejected");
    Assert(!otherVerifier.VerifyManifest(manifest, signature), "Wrong key must reject signature");
    Assert(!verifier.VerifyManifest(manifest, "not-valid-hex"), "Malformed signature must be rejected");
}

static void TestWorkerTokenAuth()
{
    var tokenA = WorkerTokenAuth.GenerateBearerToken();
    var tokenB = WorkerTokenAuth.GenerateBearerToken();

    AssertEqual(WorkerTokenAuth.TokenByteLength * 2, tokenA.Length, "Token hex length matches 32 bytes");
    Assert(tokenA != tokenB, "Generated CSPRNG tokens must be distinct");
    Assert(WorkerTokenAuth.VerifyBearerToken(tokenA, tokenA), "Matching token must verify");
    Assert(!WorkerTokenAuth.VerifyBearerToken(tokenA, tokenB), "Different token must be rejected");
    Assert(!WorkerTokenAuth.VerifyBearerToken(tokenA, tokenA.ToUpperInvariant()), "Token check must be exact");
    Assert(!WorkerTokenAuth.VerifyBearerToken(null, tokenA), "Null provided token must fail");
    Assert(!WorkerTokenAuth.VerifyBearerToken(tokenA, null), "Null expected token must fail");
    Assert(!WorkerTokenAuth.VerifyBearerToken(string.Empty, string.Empty), "Empty tokens must fail");
}

sealed class FakeCoordinatorClient(
    IReadOnlyList<TokenChunkEvent> chunks,
    bool ignoreCancellationForInFlightToken = false) : ICoordinatorClient
{
    private int _cancelCount;

    public PromptSubmissionRequest? LastSubmittedRequest { get; private set; }

    public int CancelCallCount => Volatile.Read(ref _cancelCount);

    public Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default)
    {
        LastSubmittedRequest = request;
        var sessionId = chunks.Count > 0 ? chunks[0].SessionId : "sess-empty";
        return Task.FromResult(new PromptSubmissionResponse(sessionId, "job-1", SessionState.Prefilling));
    }

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        Interlocked.Increment(ref _cancelCount);
        return Task.CompletedTask;
    }

    public Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<WorkerSnapshot>>([]);

    public Task<IReadOnlyList<ExecutionSummaryDto>> GetSessionsAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<ExecutionSummaryDto>>([]);

    public async IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        foreach (var chunk in chunks)
        {
            if (!ignoreCancellationForInFlightToken)
            {
                ct.ThrowIfCancellationRequested();
            }

            await Task.Yield();
            yield return chunk;
        }
    }
}

sealed class BlockingCoordinatorClient(TaskCompletionSource firstTokenSeen) : ICoordinatorClient
{
    private int _cancelCount;

    public int CancelCallCount => Volatile.Read(ref _cancelCount);

    public Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default) =>
        Task.FromResult(new PromptSubmissionResponse("sess-block", "job-block", SessionState.Prefilling));

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        Interlocked.Increment(ref _cancelCount);
        return Task.CompletedTask;
    }

    public Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<WorkerSnapshot>>([]);

    public Task<IReadOnlyList<ExecutionSummaryDto>> GetSessionsAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<ExecutionSummaryDto>>([]);

    public async IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        yield return new TokenChunkEvent(sessionId, 0, "Partial", IsFinal: false);
        firstTokenSeen.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, ct);
    }
}
