using System.Net;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using GPUmesh.Agent;
using GPUmesh.App.ViewModels;
using GPUmesh.Hardware;
using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;
using GPUmesh.Runtime;
using GPUmesh.Security;

var tests = new (string Name, Func<Task> Run)[]
{
    ("WorkerAgentSupervisor_RegistersWithHardwareSnapshotAndBearerToken", TestAgentRegistersAsync),
    ("WorkerAgentSupervisor_SendHeartbeatOnceUpdatesTelemetry", TestAgentHeartbeatOnceAsync),
    ("WorkerAgentSupervisor_StartAndStopRunsPeriodicLoopCleanly", TestAgentStartStopLoopAsync),
    ("WorkerAgentSupervisor_VerifiesManifestHmacAndRejectsTampering", TestAgentManifestVerificationAsync),
    ("WorkerAgentSupervisor_InvalidExpectedBearerTokenEntersErrorState", TestAgentBearerTokenMismatchAsync),
    ("PromptWorkspaceViewModel_SubmitsRawPromptAndStreamsUtf8Chunks", TestPromptWorkspaceSubmitAndStreamAsync),
    ("PromptWorkspaceViewModel_CancelCommandStopsStreamAndKeepsPartialOutput", TestPromptWorkspaceCancelAsync),
    ("PromptWorkspaceViewModel_SubmittedPromptTracksSubmitAndPreservesOnCancel", TestPromptWorkspaceSubmittedPromptAsync),
    ("PromptWorkspaceViewModel_RefreshModelsPopulatesCatalogAndSelectsDefaultModel", TestPromptWorkspaceRefreshModelsAsync),
    ("PromptWorkspaceViewModel_PersistsLoadsSelectsAndDeletesChatHistory", TestPromptWorkspaceChatHistoryAsync),
    ("PromptWorkspaceViewModel_ClearsPromptTracksActivityAndSyncsPresets", TestPromptWorkspacePromptClearActivityAndPresetsAsync),
    ("PromptWorkspaceViewModel_SelectsGpuAndSendsPreference", TestPromptWorkspaceGpuSelectionAsync),
    ("PromptWorkspaceViewModel_SendsFullConversationContextAcrossTurns", TestPromptWorkspaceMultiTurnContextAsync),
    ("ChatHistory_RenameNormalizesReordersAndIgnoresBlank", TestChatHistoryRenameEdgeCasesAsync),
    ("Adr013_NoTokenizationOrChatTemplateTypesInAppOrAgent", () => Task.Run(TestAdr013NoTokenizationInAppOrAgent)),
    ("ClusterMonitorViewModel_RefreshPopulatesWorkersAndTelemetry", TestClusterMonitorRefreshAsync),
    ("ClusterMonitorViewModel_RefreshPopulatesNodesAndClusterStatus", TestClusterMonitorNodesAndStatusAsync),
    ("ClusterMonitorViewModel_TopologyGpuCardsLinksAndDrainResume", TestClusterMonitorTopologyAndGpuAsync),
    ("ClusterMonitorViewModel_Handles404ForV2EndpointsGracefully", TestClusterMonitorHandlesNotFoundAsync),
    ("ClusterMonitorViewModel_TelemetryStreamStartsUpdatesAndStopsCleanly", TestClusterMonitorStreamAsync),
    ("ClusterMonitorViewModel_StreamRestartsAndDisposeIsIdempotent", TestClusterMonitorStreamRestartAndDisposeAsync),
    ("SettingsViewModel_RoundTripsSettingsAndControlsLocalAgent", TestSettingsViewModelRoundTripAndAgentAsync),
    ("SettingsViewModel_SaveCommandValidatesCoordinatorUrl", () => Task.Run(TestSettingsViewModelSaveCommandUrlValidation)),
    ("SettingsViewModel_PersistsStaticRuntimeSettingsAndResetsDefaults", TestSettingsViewModelStaticRuntimeAndResetAsync)
};

var passed = 0;
var failed = 0;

foreach (var (name, run) in tests)
{
    try
    {
        await run().ConfigureAwait(false);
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

static async Task TestAgentRegistersAsync()
{
    var probe = new StubHardwareProbe(new HostHardwareSnapshot(
        Hostname: "desktop-node-01",
        OsDescription: "Windows 11",
        CpuCores: 16,
        TotalRamBytes: 32UL * 1024 * 1024 * 1024,
        AvailableRamBytes: 24UL * 1024 * 1024 * 1024,
        Gpus:
        [
            new GpuDeviceInfo("NVIDIA RTX 4090", 24UL * 1024 * 1024 * 1024, 20UL * 1024 * 1024 * 1024, 15.0, "560.94")
        ]));

    var client = new FakeWorkerAgentClient();
    var supervisor = new WorkerAgentSupervisor(
        probe,
        client,
        options: new WorkerAgentOptions
        {
            WorkerId = "worker-desktop-1",
            P2pPort = 5123,
            MaxConcurrentSessions = 2
        });

    var snapshot = await supervisor.RegisterAsync();
    Assert(supervisor.IsRegistered, "Supervisor should be registered");
    AssertEqual(1, client.RegisterCalls, "RegisterWorkerAsync call count");
    Assert(supervisor.ValidateBearerToken(client.LastBearerToken), "Sent bearer token must match supervisor token");
    AssertEqual(WorkerTokenAuth.TokenByteLength * 2, supervisor.BearerToken.Length, "CSPRNG bearer token hex length");
    AssertEqual("worker-desktop-1", client.LastRegistration?.WorkerId, "Registered WorkerId");
    AssertEqual("cuda", client.LastRegistration?.ComputeBackend, "GPU host defaults to cuda backend");
    AssertEqual(24UL * 1024 * 1024 * 1024, client.LastRegistration?.VramTotalBytes, "VRAM total bytes");
    AssertEqual(4UL * 1024 * 1024 * 1024, client.LastRegistration?.VramUsedBytes, "VRAM used bytes");
    AssertEqual(5123, client.LastRegistration?.P2pPort, "P2P port");
    AssertEqual("worker-desktop-1", snapshot.WorkerId, "Returned snapshot WorkerId");
}

static async Task TestAgentHeartbeatOnceAsync()
{
    var probe = new StubHardwareProbe(new HostHardwareSnapshot(
        Hostname: "desktop-node-02",
        OsDescription: "Windows 11",
        CpuCores: 8,
        TotalRamBytes: 16UL * 1024 * 1024 * 1024,
        AvailableRamBytes: 12UL * 1024 * 1024 * 1024,
        Gpus:
        [
            new GpuDeviceInfo("NVIDIA RTX 3080", 10UL * 1024 * 1024 * 1024, 6UL * 1024 * 1024 * 1024, 42.5, "560.94")
        ]));

    var client = new FakeWorkerAgentClient();
    var supervisor = new WorkerAgentSupervisor(
        probe,
        client,
        options: new WorkerAgentOptions { WorkerId = "worker-hb-1" });

    WorkerSnapshot? raisedSnapshot = null;
    supervisor.HeartbeatSent += (_, snap) => raisedSnapshot = snap;

    var updated = await supervisor.SendHeartbeatOnceAsync();
    AssertEqual(1L, supervisor.HeartbeatCount, "HeartbeatCount");
    Assert(supervisor.LastHeartbeatUtc is not null, "LastHeartbeatUtc populated");
    AssertEqual(42.5, client.LastHeartbeat?.GpuUtilizationPct, "GPU utilization pct");
    AssertEqual(4UL * 1024 * 1024 * 1024, client.LastHeartbeat?.VramUsedBytes, "VRAM used bytes in heartbeat");
    AssertEqual(updated, raisedSnapshot, "HeartbeatSent event snapshot");
}

static async Task TestAgentStartStopLoopAsync()
{
    var probe = new StubHardwareProbe(new HostHardwareSnapshot(
        Hostname: "loop-node",
        OsDescription: "Windows 11",
        CpuCores: 8,
        TotalRamBytes: 16_000_000_000UL,
        AvailableRamBytes: 8_000_000_000UL,
        Gpus: []));

    var client = new FakeWorkerAgentClient();
    await using var supervisor = new WorkerAgentSupervisor(
        probe,
        client,
        options: new WorkerAgentOptions
        {
            WorkerId = "worker-loop",
            HeartbeatInterval = TimeSpan.FromMilliseconds(20)
        });

    var statuses = new List<AgentStatus>();
    supervisor.StatusChanged += (_, s) => statuses.Add(s);

    await supervisor.StartAsync();
    AssertEqual(AgentStatus.Running, supervisor.Status, "Status after StartAsync");
    AssertEqual(1, client.RegisterCalls, "StartAsync registers once");

    var deadline = DateTime.UtcNow.AddSeconds(3);
    while (supervisor.HeartbeatCount < 2 && DateTime.UtcNow < deadline)
    {
        await Task.Delay(15);
    }

    Assert(supervisor.HeartbeatCount >= 2, $"Expected >= 2 background heartbeats, got {supervisor.HeartbeatCount}");

    await supervisor.StopAsync();
    AssertEqual(AgentStatus.Stopped, supervisor.Status, "Status after StopAsync");
    Assert(statuses.Contains(AgentStatus.Starting), "Observed Starting");
    Assert(statuses.Contains(AgentStatus.Registering), "Observed Registering");
    Assert(statuses.Contains(AgentStatus.Running), "Observed Running");
    AssertEqual(AgentStatus.Stopped, statuses[^1], "Final status is Stopped");
}

static async Task TestAgentManifestVerificationAsync()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-agent-stage-{Guid.NewGuid():N}");
    try
    {
        var key = Encoding.UTF8.GetBytes("test-cluster-manifest-hmac-key");
        var verifier = new HmacManifestVerifier(key);
        var manifestBytes = Encoding.UTF8.GetBytes("""{"modelId":"llama-3.2-3b","layers":28}""");
        var signatureHex = verifier.SignManifest(manifestBytes);
        var artifactBytes = Encoding.UTF8.GetBytes("gguf-shard-payload");
        var artifactSha = ArtifactIntegrity.ComputeSha256Hex(artifactBytes);

        var supervisor = new WorkerAgentSupervisor(
            new StubHardwareProbe(DefaultSnapshot()),
            new FakeWorkerAgentClient(),
            manifestVerifier: verifier,
            options: new WorkerAgentOptions
            {
                WorkerId = "worker-stage",
                StagingDirectory = tempDir
            });

        var ok = await supervisor.VerifyAndStageManifestAsync(
            "llama-3.2-3b",
            manifestBytes,
            signatureHex,
            artifactBytes,
            artifactSha);
        Assert(ok.Verified, "Valid HMAC and artifact SHA-256 must verify");
        Assert(ok.StagedManifestPath is not null && File.Exists(ok.StagedManifestPath), "Manifest file staged on disk");
        Assert(supervisor.StagedModels.Contains("llama-3.2-3b"), "StagedModels contains verified model");

        var tamperedManifest = Encoding.UTF8.GetBytes("""{"modelId":"llama-3.2-3b","layers":99}""");
        var badHmac = await supervisor.VerifyAndStageManifestAsync(
            "tampered-model",
            tamperedManifest,
            signatureHex);
        Assert(!badHmac.Verified, "Tampered manifest must fail HMAC verification");
        Assert(badHmac.StagedManifestPath is null, "Tampered manifest must not be staged");
        Assert(!supervisor.StagedModels.Contains("tampered-model"), "Tampered model must not enter StagedModels");

        var badArtifact = await supervisor.VerifyAndStageManifestAsync(
            "bad-artifact-model",
            manifestBytes,
            signatureHex,
            Encoding.UTF8.GetBytes("corrupted-bytes"),
            artifactSha);
        Assert(!badArtifact.Verified, "Tampered artifact bytes must fail SHA-256 check");
        Assert(!supervisor.StagedModels.Contains("bad-artifact-model"), "Corrupted artifact model must not be staged");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static async Task TestAgentBearerTokenMismatchAsync()
{
    var expected = WorkerTokenAuth.GenerateBearerToken();
    var actual = WorkerTokenAuth.GenerateBearerToken();
    var client = new FakeWorkerAgentClient();

    var supervisor = new WorkerAgentSupervisor(
        new StubHardwareProbe(DefaultSnapshot()),
        client,
        options: new WorkerAgentOptions
        {
            WorkerId = "worker-auth-fail",
            BearerToken = actual,
            ExpectedBearerToken = expected
        });

    var threw = false;
    try
    {
        await supervisor.RegisterAsync();
    }
    catch (UnauthorizedAccessException)
    {
        threw = true;
    }

    Assert(threw, "Mismatched bearer token must throw UnauthorizedAccessException");
    AssertEqual(AgentStatus.Error, supervisor.Status, "Supervisor transitions to Error");
    AssertEqual(0, client.RegisterCalls, "Failed auth must not call RegisterWorkerAsync");
}

static async Task TestPromptWorkspaceSubmitAndStreamAsync()
{
    const string rawPrompt = "  <|begin_of_text|>User: Explain GPUmesh.\n  ";
    var chunks = new[]
    {
        new TokenChunkEvent("sess-app-1", 0, "GPUmesh ", IsFinal: false),
        new TokenChunkEvent("sess-app-1", 1, "streams ", IsFinal: false),
        new TokenChunkEvent("sess-app-1", 2, "UTF-8.", IsFinal: true, FinishReason: "EOS_TOKEN")
    };

    var coordinator = new FakeAppCoordinatorClient(chunks);
    var vm = new PromptWorkspaceViewModel(coordinator)
    {
        RawPrompt = rawPrompt,
        ModelId = "llama-3.2-3b",
        Temperature = 0.4f,
        TopP = 0.85f,
        TopK = 20,
        MaxTokens = 256,
        StopSequencesText = "END\nSTOP"
    };

    Assert(vm.SubmitCommand.CanExecute(null), "SubmitCommand should be enabled with valid prompt");
    await vm.SubmitCommand.ExecuteAsync();

    AssertEqual(rawPrompt, coordinator.LastSubmittedRequest?.Prompt, "RawPrompt must pass verbatim (ADR-013)");
    AssertEqual("llama-3.2-3b", coordinator.LastSubmittedRequest?.ModelId, "ModelId");
    AssertEqual(0.4f, coordinator.LastSubmittedRequest?.SamplingConfig.Temperature, "Temperature");
    AssertEqual(0.85f, coordinator.LastSubmittedRequest?.SamplingConfig.TopP, "TopP");
    AssertEqual(20, coordinator.LastSubmittedRequest?.SamplingConfig.TopK, "TopK");
    AssertEqual(256, coordinator.LastSubmittedRequest?.StopConfig.MaxTokens, "MaxTokens");
    AssertEqual(0, coordinator.LastSubmittedRequest?.StopConfig.EosTokenIds.Count, "Client must not supply EOS token IDs");
    AssertEqual(2, coordinator.LastSubmittedRequest?.StopConfig.StopSequences?.Count, "StopSequences count");
    AssertEqual("GPUmesh streams UTF-8.", vm.StreamedResponse, "StreamedResponse");
    AssertEqual("EOS_TOKEN", vm.FinishReason, "FinishReason");
    AssertEqual("Completed", vm.SessionStatusText, "SessionStatusText");
    Assert(!vm.IsStreaming, "IsStreaming false after completion");
}

static async Task TestPromptWorkspaceCancelAsync()
{
    var firstChunkSeen = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
    var coordinator = new BlockingAppCoordinatorClient(firstChunkSeen);
    var vm = new PromptWorkspaceViewModel(coordinator)
    {
        RawPrompt = "Stream until cancelled",
        ModelId = "llama-3.2-3b"
    };

    var runTask = vm.SubmitCommand.ExecuteAsync();
    await firstChunkSeen.Task.WaitAsync(TimeSpan.FromSeconds(5));
    Assert(vm.IsStreaming, "IsStreaming should be true while streaming");
    Assert(vm.CancelCommand.CanExecute(null), "CancelCommand should be enabled while streaming");

    await vm.CancelCommand.ExecuteAsync();
    await runTask.WaitAsync(TimeSpan.FromSeconds(5));

    AssertEqual(1, coordinator.CancelCalls, "CancelSessionAsync called once");
    AssertEqual("Partial", vm.StreamedResponse, "Partial response preserved");
    AssertEqual("Cancelled", vm.SessionStatusText, "SessionStatusText");
    Assert(!vm.IsStreaming, "IsStreaming false after cancel");
}

static async Task TestPromptWorkspaceSubmittedPromptAsync()
{
    var firstChunkSeen = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
    var blockingCoordinator = new BlockingAppCoordinatorClient(firstChunkSeen);
    const string submittedText = "Explain tensor parallelism.";
    var vm = new PromptWorkspaceViewModel(blockingCoordinator)
    {
        RawPrompt = submittedText,
        ModelId = "llama-3.2-3b"
    };

    AssertEqual(string.Empty, vm.SubmittedPrompt, "SubmittedPrompt initially empty");
    Assert(!vm.HasSubmittedPrompt, "HasSubmittedPrompt initially false");

    var runTask = vm.SubmitCommand.ExecuteAsync();
    await firstChunkSeen.Task.WaitAsync(TimeSpan.FromSeconds(5));

    Assert(vm.HasSubmittedPrompt, "HasSubmittedPrompt true after submit");
    AssertEqual(submittedText, vm.SubmittedPrompt, "SubmittedPrompt matches submitted RawPrompt");

    await vm.CancelCommand.ExecuteAsync();
    await runTask.WaitAsync(TimeSpan.FromSeconds(5));

    Assert(vm.HasSubmittedPrompt, "HasSubmittedPrompt preserved on cancel");
    AssertEqual(submittedText, vm.SubmittedPrompt, "SubmittedPrompt preserved on cancel");
}

static async Task TestPromptWorkspaceRefreshModelsAsync()
{
    var models = new[]
    {
        new ModelCatalogDto(
            ModelId: "llama-3.2-3b",
            ModelVersion: "1.0.0",
            Architecture: "llama",
            NumLayers: 28,
            TiedEmbeddings: true,
            SizeBytes: 2_400_000_000,
            ManifestSha256: "abc123",
            RuntimeMode: "distributed",
            RegisteredAtUtc: DateTimeOffset.UtcNow),
        new ModelCatalogDto(
            ModelId: "qwen2.5-7b",
            ModelVersion: "1.0.0",
            Architecture: "qwen2",
            NumLayers: 28,
            TiedEmbeddings: false,
            SizeBytes: 5_100_000_000,
            ManifestSha256: "def456",
            RuntimeMode: "single",
            RegisteredAtUtc: DateTimeOffset.UtcNow)
    };

    var coordinator = new FakeAppCoordinatorClient([], models: models);
    var vm = new PromptWorkspaceViewModel(coordinator);

    AssertEqual("default", vm.ModelId, "Initial ModelId should be default");
    await vm.RefreshModelsAsync();

    AssertEqual(2, vm.AvailableModels.Count, "AvailableModels count after refresh");
    AssertEqual("llama-3.2-3b", vm.ModelId, "ModelId updated from default to first catalog model");
    AssertEqual("llama-3.2-3b", vm.SelectedModel?.ModelId, "SelectedModel matches first catalog model");
    Assert(vm.SelectedModelDetails.Contains("llama", StringComparison.Ordinal), "SelectedModelDetails shows architecture");
    Assert(vm.SelectedModelDetails.Contains("28 layers", StringComparison.Ordinal), "SelectedModelDetails shows layers");
    Assert(vm.SelectedModelDetails.Contains("GB", StringComparison.Ordinal), "SelectedModelDetails shows size");
    Assert(vm.SelectedModelDetails.Contains("distributed", StringComparison.Ordinal), "SelectedModelDetails shows runtime mode");
    Assert(vm.SelectedModelDetails.Contains("tied embeddings: yes", StringComparison.Ordinal), "SelectedModelDetails shows tied embeddings");

    // Verify custom ModelId is preserved when not "default"
    vm.ModelId = "qwen2.5-7b";
    await vm.RefreshModelsCommand.ExecuteAsync();
    AssertEqual("qwen2.5-7b", vm.ModelId, "Non-default ModelId preserved after refresh");
    AssertEqual("qwen2.5-7b", vm.SelectedModel?.ModelId, "SelectedModel synced to non-default ModelId");
    Assert(vm.SelectedModelDetails.Contains("qwen2", StringComparison.Ordinal), "SelectedModelDetails updates for qwen2");
    Assert(vm.SelectedModelDetails.Contains("single", StringComparison.Ordinal), "SelectedModelDetails updates runtime mode");
    Assert(vm.SelectedModelDetails.Contains("tied embeddings: no", StringComparison.Ordinal), "SelectedModelDetails updates tied embeddings");

    // Verify exception handling when Coordinator is offline
    var failingVm = new PromptWorkspaceViewModel(new ThrowingModelsCoordinatorClient());
    await failingVm.RefreshModelsAsync();
    AssertEqual(0, failingVm.AvailableModels.Count, "AvailableModels remains empty on refresh error");
    Assert(!string.IsNullOrWhiteSpace(failingVm.LastError), "LastError captures model refresh exception");
}

static async Task TestPromptWorkspacePromptClearActivityAndPresetsAsync()
{
    var firstChunkSeen = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
    var coordinator = new BlockingAppCoordinatorClient(firstChunkSeen);
    var vm = new PromptWorkspaceViewModel(coordinator)
    {
        RawPrompt = "Clear me immediately on submit",
        ModelId = "default"
    };

    // Preset defaults
    AssertEqual("Balanced", vm.SelectedStylePreset, "Default style preset");
    AssertEqual("Medium", vm.SelectedLengthPreset, "Default length preset");
    AssertEqual("Balanced · Medium", vm.SamplingSummaryText, "Default sampling summary");
    AssertEqual("Auto model", vm.ModelButtonLabel, "Default ModelButtonLabel");

    // Bidirectional style & length preset sync
    vm.IsPreciseStyle = true;
    AssertEqual("Precise", vm.SelectedStylePreset, "Style preset switches to Precise");
    Assert(Math.Abs(vm.Temperature - 0.15f) < 0.01f, "Precise preset updates Temperature");
    AssertEqual(15, vm.TopK, "Precise preset updates TopK");
    Assert(Math.Abs(vm.RepeatPenalty - 1.05f) < 0.01f, "Precise preset updates RepeatPenalty");

    vm.IsShortLength = true;
    AssertEqual("Short", vm.SelectedLengthPreset, "Length preset switches to Short");
    AssertEqual(64, vm.MaxTokens, "Short preset updates MaxTokens");
    AssertEqual("Precise · Short", vm.SamplingSummaryText, "Summary reflects Precise Short presets");

    vm.IsLongLength = true;
    AssertEqual("Long", vm.SelectedLengthPreset, "Length preset switches to Long");
    AssertEqual(2048, vm.MaxTokens, "Long preset updates MaxTokens");
    AssertEqual("Precise · Long", vm.SamplingSummaryText, "Summary reflects updated presets");

    vm.Temperature = 1.4f;
    AssertEqual("Custom", vm.SelectedStylePreset, "Manual Temperature switches style preset to Custom");

    vm.MaxTokens = 777;
    AssertEqual("Custom", vm.SelectedLengthPreset, "Manual MaxTokens switches length preset to Custom");

    // Prompt clears immediately on submit and tracks live activity
    var runTask = vm.SubmitCommand.ExecuteAsync();
    await firstChunkSeen.Task.WaitAsync(TimeSpan.FromSeconds(5));

    AssertEqual(string.Empty, vm.RawPrompt, "RawPrompt must clear immediately on submit");
    AssertEqual("Clear me immediately on submit", vm.SubmittedPrompt, "SubmittedPrompt keeps sent text");
    AssertEqual(777, vm.MaxTokens, "ViewModel retains updated MaxTokens");
    Assert(Math.Abs(vm.RepeatPenalty - 1.05f) < 0.01f, "ViewModel retains updated RepeatPenalty");
    AssertEqual("Streaming", vm.StatusPhase, "StatusPhase updates to Streaming while tokens arrive");
    Assert(vm.StatusDisplayText.Contains("Streaming live", StringComparison.Ordinal), "StatusDisplayText shows live progress");
    Assert(vm.ProcessingActivityText.Contains("Streaming", StringComparison.Ordinal), "ProcessingActivityText describes active step");
    Assert(vm.HasLiveMetrics, "HasLiveMetrics is true while streaming");

    await vm.CancelCommand.ExecuteAsync();
    await runTask.WaitAsync(TimeSpan.FromSeconds(5));

    AssertEqual("Cancelled", vm.StatusPhase, "StatusPhase updates to Cancelled after stop");
    AssertEqual("Stopped · partial kept", vm.StatusDisplayText, "StatusDisplayText shows cancelled summary");
}

static async Task TestPromptWorkspaceGpuSelectionAsync()
{
    var sampleVulkan = """
        Devices:
        ========
        GPU0:
            deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
            deviceName         = Intel(R) UHD Graphics
        GPU1:
            deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
            deviceName         = NVIDIA GeForce GTX 1650
        """;
    var parsed = VulkanDeviceParser.ParseSummary(sampleVulkan);
    AssertEqual(2, parsed.Count, "VulkanDeviceParser finds both GPUs");
    Assert(!parsed[0].IsDiscrete, "GPU0 is integrated");
    Assert(parsed[1].IsDiscrete, "GPU1 is discrete");

    var probe = new SystemHardwareProbe(
        gpuCsvProvider: () => "NVIDIA GeForce GTX 1650, 4096, 3900, 5, 617.14",
        vulkanSummaryProvider: () => sampleVulkan);
    var options = probe.DiscoverSelectableGpus();
    Assert(options.Count == 4, "Options include Auto, GPU0, GPU1, CPU Only");
    AssertEqual(1, options[0].MainGpuIndex, "Auto prefers discrete GPU1");

    var coordinator = new FakeAppCoordinatorClient([
        new TokenChunkEvent("sess-gpu-1", 0, "ok", IsFinal: true, FinishReason: "EOS_TOKEN")
    ]);
    var controller = new SessionStreamController(coordinator);
    var vm = new PromptWorkspaceViewModel(controller, null, null, coordinator, () => options)
    {
        RawPrompt = "Run on GTX 1650",
        ModelId = "llama-3.2-1b"
    };

    var gtx = options.First(o => o.Id == "gpu:1");
    vm.SelectedGpu = gtx;
    await vm.SubmitCommand.ExecuteAsync();

    AssertEqual(1, coordinator.LastSubmittedRequest?.MainGpu, "MainGpu forwarded");
    AssertEqual(-1, coordinator.LastSubmittedRequest?.GpuLayers, "GpuLayers forwarded");
    AssertEqual("auto", coordinator.LastSubmittedRequest?.GpuBackend, "GpuBackend forwarded");

    var cpu = options.First(o => o.Id == "cpu");
    vm.SelectedGpu = cpu;
    vm.RawPrompt = "Run on CPU";
    await vm.SubmitCommand.ExecuteAsync();

    AssertEqual(-1, coordinator.LastSubmittedRequest?.MainGpu, "CPU MainGpu is -1");
    AssertEqual(0, coordinator.LastSubmittedRequest?.GpuLayers, "CPU GpuLayers is 0");
    AssertEqual("cpu", coordinator.LastSubmittedRequest?.GpuBackend, "CPU GpuBackend is cpu");
}

static async Task TestPromptWorkspaceMultiTurnContextAsync()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-multiturn-{Guid.NewGuid():N}");
    try
    {
        var store = new JsonChatHistoryStore(tempDir);
        var coordinator = new FakeAppCoordinatorClient([
            new TokenChunkEvent("sess-mt-1", 0, "Your name is Alex.", IsFinal: true, FinishReason: "EOS_TOKEN")
        ]);
        var vm = new PromptWorkspaceViewModel(coordinator, chatHistoryStore: store)
        {
            RawPrompt = "My name is Alex.",
            ModelId = "llama-3.2-1b"
        };

        await vm.SubmitCommand.ExecuteAsync();
        AssertEqual(1, coordinator.LastSubmittedRequest?.Messages?.Count, "Turn 1 has 1 message");
        AssertEqual("user", coordinator.LastSubmittedRequest?.Messages?[0].Role, "Turn 1 role");
        AssertEqual("My name is Alex.", coordinator.LastSubmittedRequest?.Messages?[0].Content, "Turn 1 content");

        vm.RawPrompt = "What is my name?";
        await vm.SubmitCommand.ExecuteAsync();
        AssertEqual(3, coordinator.LastSubmittedRequest?.Messages?.Count, "Turn 2 carries prior user+assistant plus new user");
        AssertEqual("user", coordinator.LastSubmittedRequest?.Messages?[0].Role, "Turn 2 msg 0 role");
        AssertEqual("My name is Alex.", coordinator.LastSubmittedRequest?.Messages?[0].Content, "Turn 2 msg 0 content");
        AssertEqual("assistant", coordinator.LastSubmittedRequest?.Messages?[1].Role, "Turn 2 msg 1 role");
        AssertEqual("Your name is Alex.", coordinator.LastSubmittedRequest?.Messages?[1].Content, "Turn 2 msg 1 content");
        AssertEqual("user", coordinator.LastSubmittedRequest?.Messages?[2].Role, "Turn 2 msg 2 role");
        AssertEqual("What is my name?", coordinator.LastSubmittedRequest?.Messages?[2].Content, "Turn 2 msg 2 content");

        vm.NewConversationCommand.Execute(null);
        vm.RawPrompt = "Fresh chat.";
        await vm.SubmitCommand.ExecuteAsync();
        AssertEqual(1, coordinator.LastSubmittedRequest?.Messages?.Count, "New chat resets conversation context");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static async Task TestPromptWorkspaceChatHistoryAsync()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-chat-history-{Guid.NewGuid():N}");
    try
    {
        var store = new JsonChatHistoryStore(tempDir);
        var chunks = new[]
        {
            new TokenChunkEvent("sess-chat-1", 0, "Hello ", IsFinal: false),
            new TokenChunkEvent("sess-chat-1", 1, "from GPUmesh!", IsFinal: true, FinishReason: "EOS_TOKEN")
        };

        var coordinator = new FakeAppCoordinatorClient(chunks);
        var vm = new PromptWorkspaceViewModel(coordinator, chatHistoryStore: store)
        {
            RawPrompt = "Say hello",
            ModelId = "llama-3.2-3b"
        };

        await vm.SubmitCommand.ExecuteAsync();

        Assert(vm.ActiveConversation is not null, "ActiveConversation should be created on submit");
        AssertEqual(1, vm.Conversations.Count, "Conversations count after first submit");
        AssertEqual(2, vm.ActiveMessages.Count, "ActiveMessages count after first submit");
        AssertEqual("user", vm.ActiveMessages[0].Role, "First message role");
        AssertEqual("Say hello", vm.ActiveMessages[0].Content, "First message content");
        AssertEqual("assistant", vm.ActiveMessages[1].Role, "Second message role");
        AssertEqual("Hello from GPUmesh!", vm.ActiveMessages[1].Content, "Second message content");
        AssertEqual("EOS_TOKEN", vm.ActiveMessages[1].FinishReason, "Assistant FinishReason");

        var savedThreadId = vm.ActiveConversation!.ThreadId;
        var persisted = await store.LoadThreadAsync(savedThreadId);
        Assert(persisted is not null, "Thread should be persisted to JsonChatHistoryStore");
        AssertEqual(2, persisted!.Messages.Count, "Persisted message count");

        // Start a fresh conversation, then reload from disk and restore via SelectConversation
        vm.NewConversationCommand.Execute(null);
        Assert(vm.ActiveConversation is null, "ActiveConversation cleared by NewConversationCommand");
        AssertEqual(0, vm.ActiveMessages.Count, "ActiveMessages cleared by NewConversationCommand");
        AssertEqual(string.Empty, vm.StreamedResponse, "StreamedResponse cleared by NewConversationCommand");

        var reloadedVm = new PromptWorkspaceViewModel(coordinator, chatHistoryStore: store);
        await reloadedVm.LoadConversationsCommand.ExecuteAsync();
        AssertEqual(1, reloadedVm.Conversations.Count, "LoadConversationsCommand reloads saved thread");

        reloadedVm.SelectConversation(reloadedVm.Conversations[0]);
        AssertEqual(savedThreadId, reloadedVm.ActiveConversation?.ThreadId, "Selected thread ID");
        AssertEqual(2, reloadedVm.ActiveMessages.Count, "SelectConversation restores ActiveMessages");
        AssertEqual("llama-3.2-3b", reloadedVm.ModelId, "SelectConversation restores ModelId");
        AssertEqual("Hello from GPUmesh!", reloadedVm.StreamedResponse, "SelectConversation restores StreamedResponse");
        AssertEqual("Say hello", reloadedVm.SubmittedPrompt, "SelectConversation restores SubmittedPrompt");

        await reloadedVm.RenameConversationAsync(savedThreadId, "Renamed Chat");
        AssertEqual("Renamed Chat", reloadedVm.ActiveConversation?.Title, "RenameConversationAsync updates ActiveConversation title");
        AssertEqual("Renamed Chat", reloadedVm.Conversations[0].Title, "RenameConversationAsync updates Conversations title");
        AssertEqual("Renamed Chat", (await store.LoadThreadAsync(savedThreadId))?.Title, "RenameConversationAsync persists new title");
        await reloadedVm.RenameConversationAsync(savedThreadId, "   ");
        AssertEqual("Renamed Chat", reloadedVm.ActiveConversation?.Title, "Blank rename is ignored");

        await reloadedVm.DeleteConversationAsync(savedThreadId);
        AssertEqual(0, reloadedVm.Conversations.Count, "DeleteConversationAsync removes thread from Conversations");
        Assert(reloadedVm.ActiveConversation is null, "Deleting active thread clears ActiveConversation");
        Assert(await store.LoadThreadAsync(savedThreadId) is null, "DeleteConversationAsync deletes thread file from disk");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static void TestAdr013NoTokenizationInAppOrAgent()
{
    var forbiddenTypeTerms = new[] { "tokenizer", "detokenizer", "chattemplate", "tokenize", "bpe" };
    var forbiddenMethodTerms = new[] { "tokenize", "detokenize", "formatchattemplate", "parsechattemplate" };

    var assemblies = new[]
    {
        typeof(PromptWorkspaceViewModel).Assembly,
        typeof(WorkerAgentSupervisor).Assembly
    };

    foreach (var assembly in assemblies)
    {
        foreach (var type in assembly.GetTypes())
        {
            foreach (var term in forbiddenTypeTerms)
            {
                Assert(
                    !type.Name.Contains(term, StringComparison.OrdinalIgnoreCase),
                    $"ADR-013 violation: forbidden type '{type.FullName}' in {assembly.GetName().Name}");
            }

            foreach (var method in type.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                foreach (var term in forbiddenMethodTerms)
                {
                    Assert(
                        !method.Name.Contains(term, StringComparison.OrdinalIgnoreCase),
                        $"ADR-013 violation: forbidden method '{type.Name}.{method.Name}' in {assembly.GetName().Name}");
                }
            }
        }
    }
}

static async Task TestClusterMonitorRefreshAsync()
{
    var workers = new[]
    {
        new WorkerSnapshot(
            "w-1", "node-1", WorkerState.Available, StageRole.First, "cuda",
            24_000_000_000, 20_000_000_000, 64_000_000_000, 48_000_000_000,
            15.0, 25.0, 4_000_000_000, 16_000_000_000, 1000, 2000, 1, DateTimeOffset.UtcNow),
        new WorkerSnapshot(
            "w-2", "node-2", WorkerState.Busy, StageRole.Last, "cuda",
            16_000_000_000, 4_000_000_000, 32_000_000_000, 16_000_000_000,
            35.0, 75.0, 12_000_000_000, 16_000_000_000, 3000, 4000, 2, DateTimeOffset.UtcNow)
    };

    var coordinator = new FakeAppCoordinatorClient([], workers);
    await using var vm = new ClusterMonitorViewModel(coordinator);

    await vm.RefreshCommand.ExecuteAsync();

    AssertEqual(2, vm.Workers.Count, "Workers count");
    AssertEqual(1, vm.TelemetryEvents.Count, "TelemetryEvents count");
    AssertEqual(0, vm.Sessions.Count, "Sessions count from empty coordinator list");
    AssertEqual(3, vm.LatestTelemetry?.ActiveSessions, "Aggregated ActiveSessions");
    AssertEqual(50.0, vm.LatestTelemetry?.AverageGpuUtilizationPct, "Average GPU utilization");

    vm.RecordSessionSummary(new ExecutionSummaryDto(
        "sess-1", "job-1", "llama-3.2", ExecutionStatus.Completed, SessionState.Completed,
        12, 48, 25.0, 400.0, 120.0, "EOS_TOKEN", null, null,
        DateTimeOffset.UtcNow.AddSeconds(-1), DateTimeOffset.UtcNow));
    AssertEqual(1, vm.Sessions.Count, "Sessions count");
}

static async Task TestClusterMonitorNodesAndStatusAsync()
{
    var now = DateTimeOffset.UtcNow;
    var nodes = new[]
    {
        new ClusterNodeDto(
            NodeId: "node-1",
            Name: "alpha",
            NodeName: "alpha",
            Platform: "windows-x86_64",
            State: NodeStateV2.Ready,
            TransientState: "NONE",
            Schedulable: true,
            Revoked: false,
            CertificateRevoked: false,
            Quarantined: false,
            EnrolledAtUtc: now.AddHours(-1),
            StateChangedAtUtc: now.AddMinutes(-30),
            LastHeartbeatUtc: now,
            LastHeartbeatSeq: 10,
            ConsecutiveGoodHeartbeats: 10,
            Capabilities: new NodeCapabilitiesDto("Windows 11", "x86_64", 16, 64_000_000_000, 48_000_000_000, "RTX 4090", "NVIDIA", "cuda", 24_000_000_000, 20_000_000_000, 10_000_000_000, 4),
            LatestResources: new NodeResourceSnapshotDto(20.0, 16_000_000_000, 65.0, 4_000_000_000, 60.0, 1000, 2000),
            Workers: []),
        new ClusterNodeDto(
            NodeId: "node-2",
            Name: "beta",
            NodeName: "beta",
            Platform: "linux-x86_64",
            State: NodeStateV2.Draining,
            TransientState: "NONE",
            Schedulable: false,
            Revoked: false,
            CertificateRevoked: false,
            Quarantined: false,
            EnrolledAtUtc: now.AddHours(-2),
            StateChangedAtUtc: now.AddMinutes(-5),
            LastHeartbeatUtc: now.AddSeconds(-5),
            LastHeartbeatSeq: 8,
            ConsecutiveGoodHeartbeats: 0,
            Capabilities: null,
            LatestResources: null,
            Workers: [])
    };
    var clusterStatus = new ClusterStatusDto(
        Status: "ok",
        Health: "HEALTHY",
        SpecVersion: "2.1.0",
        TotalNodes: 2,
        SchedulableNodes: 1,
        NodeCountsByState: new Dictionary<string, int> { ["READY"] = 1, ["DRAINING"] = 1 },
        TotalWorkers: 1,
        AvailableWorkers: 1,
        BusyWorkers: 0,
        ActiveSessions: 0,
        RegisteredModels: 2);
    var workers = new[]
    {
        new WorkerSnapshot(
            "w-1", "alpha", WorkerState.Available, StageRole.Single, "cuda",
            24_000_000_000, 20_000_000_000, 64_000_000_000, 48_000_000_000,
            20.0, 65.0, 4_000_000_000, 16_000_000_000, 1000, 2000, 0, now)
    };

    var coordinator = new FakeAppCoordinatorClient([], workers, nodes: nodes, clusterStatus: clusterStatus);
    await using var vm = new ClusterMonitorViewModel(coordinator);

    await vm.RefreshCommand.ExecuteAsync();

    AssertEqual(2, vm.Nodes.Count, "Nodes count after RefreshAsync");
    AssertEqual("node-1", vm.Nodes[0].NodeId, "First node ID");
    AssertEqual(NodeStateV2.Ready, vm.Nodes[0].State, "First node state");
    AssertEqual(NodeStateV2.Draining, vm.Nodes[1].State, "Second node state");
    Assert(vm.ClusterStatus is not null, "ClusterStatus populated after RefreshAsync");
    AssertEqual("HEALTHY", vm.ClusterStatus?.Health, "ClusterStatus Health");
    AssertEqual(2, vm.ClusterStatus?.TotalNodes, "ClusterStatus TotalNodes");
    Assert(vm.StatusText.Contains("2 node(s) (1 ready)", StringComparison.Ordinal), $"Expected v2 node counts in StatusText, got '{vm.StatusText}'");
}

static async Task TestClusterMonitorTopologyAndGpuAsync()
{
    var now = DateTimeOffset.UtcNow;
    var nodes = new[]
    {
        new ClusterNodeDto(
            NodeId: "node-1", Name: "alpha", NodeName: "alpha", Platform: "windows-x86_64",
            State: NodeStateV2.Ready, TransientState: "NONE", Schedulable: true,
            Revoked: false, CertificateRevoked: false, Quarantined: false,
            EnrolledAtUtc: now.AddHours(-1), StateChangedAtUtc: now.AddMinutes(-30),
            LastHeartbeatUtc: now, LastHeartbeatSeq: 10, ConsecutiveGoodHeartbeats: 10,
            Capabilities: new NodeCapabilitiesDto("Windows 11", "x86_64", 16, 64_000_000_000, 48_000_000_000,
                "RTX 4090", "NVIDIA", "cuda", 24_000_000_000, 20_000_000_000, 10_000_000_000, 4),
            LatestResources: new NodeResourceSnapshotDto(20.0, 16_000_000_000, 65.0, 4_000_000_000, 60.0, 1000, 2000),
            Workers: []),
        new ClusterNodeDto(
            NodeId: "node-2", Name: "beta", NodeName: "beta", Platform: "linux-x86_64",
            State: NodeStateV2.Draining, TransientState: "NONE", Schedulable: false,
            Revoked: false, CertificateRevoked: false, Quarantined: false,
            EnrolledAtUtc: now.AddHours(-2), StateChangedAtUtc: now.AddMinutes(-5),
            LastHeartbeatUtc: now, LastHeartbeatSeq: 8, ConsecutiveGoodHeartbeats: 0,
            Capabilities: new NodeCapabilitiesDto("Linux", "x86_64", 8, 32_000_000_000, 16_000_000_000,
                "RTX 3060", "NVIDIA", "vulkan", 12_000_000_000, 8_000_000_000, 1_000_000_000, 2),
            LatestResources: new NodeResourceSnapshotDto(10.0, 8_000_000_000, 15.0, 2_000_000_000, 48.0, 500, 600),
            Workers: [])
    };
    var topology = new ClusterTopologyDto(
        Nodes: [new TopologyNodeDto("node-1", "alpha", "windows-x86_64", "READY", true)],
        Workers: [new TopologyWorkerDto("w-1", "alpha", "AVAILABLE", "FIRST", "cuda",
            24_000_000_000, 20_000_000_000, 4_000_000_000, 65.0, 20.0, 1, now)],
        Pipelines:
        [
            new TopologyPipelineDto("sess-1", "DECODING", 3, "llama-3.2", 32, 8_000_000_000,
            [
                new TopologyStageDto(0, "w-first", "FIRST", 0, 7, 4_000_000_000, 1_000_000_000),
                new TopologyStageDto(1, "w-last", "LAST", 8, 31, 4_000_000_000, 1_000_000_000)
            ])
        ],
        ActiveSessions: [new TopologyActiveSessionDto("sess-1", "llama-3.2", "DECODING")]);
    var links = new[]
    {
        new LinkProbeDto("node-1", "node-2", 1.25, 940.5, 0.1, now)
    };
    var metrics = new ClusterMetricsDto(now, 2, 1, 1, 1, 24_000_000_000, 4_000_000_000, 65.0, 20.0, 1000, 2000, 42.5);
    var clusterStatus = new ClusterStatusDto("ok", "HEALTHY", "2.1.0", 2, 1,
        new Dictionary<string, int> { ["READY"] = 1, ["DRAINING"] = 1 }, 1, 1, 0, 1, 2);

    var coordinator = new FakeAppCoordinatorClient(
        [], [], nodes: nodes, clusterStatus: clusterStatus, topology: topology, links: links, metrics: metrics);
    await using var vm = new ClusterMonitorViewModel(coordinator);

    await vm.RefreshCommand.ExecuteAsync();

    AssertEqual(2, vm.GpuCards.Count, "GPU cards count");
    AssertEqual("RTX 4090", vm.GpuCards[0].GpuName, "GPU card name");
    AssertEqual("cuda", vm.GpuCards[0].ComputeBackend, "GPU card backend");
    AssertEqual(65.0, vm.GpuCards[0].GpuUtilizationPct, "GPU card utilization");
    AssertEqual(60.0, vm.GpuCards[0].GpuTemperatureC, "GPU card temperature");
    Assert(vm.GpuCards[0].VramUsageText.Contains("GiB", StringComparison.Ordinal), $"GPU VRAM text: {vm.GpuCards[0].VramUsageText}");
    AssertEqual("DRAINING", vm.GpuCards[1].State, "Second GPU card state");
    AssertEqual(1, vm.Pipelines.Count, "Pipelines count");
    Assert(vm.Pipelines[0].StageSummary.Contains("FIRST:w-first [0-7]", StringComparison.Ordinal), $"Pipeline stage summary: {vm.Pipelines[0].StageSummary}");
    Assert(vm.Pipelines[0].StageSummary.Contains("LAST:w-last [8-31]", StringComparison.Ordinal), "Pipeline stage summary includes LAST");
    AssertEqual(1, vm.Links.Count, "Links count");
    AssertEqual(1.25, vm.Links[0].RttMs, "Link RTT");
    Assert(vm.Metrics is not null, "Metrics populated");
    AssertEqual(42.5, vm.Metrics?.TotalThroughputTokensPerSec, "Metrics throughput");

    vm.SelectedGpuNode = vm.GpuCards[0];
    Assert(vm.DrainSelectedNodeCommand.CanExecute(null), "Drain command enabled for READY node");
    await vm.DrainSelectedNodeCommand.ExecuteAsync();
    Assert(coordinator.DrainCalls.Contains("node-1"), $"Drain calls: {string.Join(',', coordinator.DrainCalls)}");

    vm.SelectedGpuNode = vm.GpuCards[1];
    Assert(vm.ResumeSelectedNodeCommand.CanExecute(null), "Resume command enabled for DRAINING node");
    await vm.ResumeSelectedNodeCommand.ExecuteAsync();
    Assert(coordinator.ResumeCalls.Contains("node-2"), $"Resume calls: {string.Join(',', coordinator.ResumeCalls)}");
}

static async Task TestClusterMonitorHandlesNotFoundAsync()
{
    var workers = new[]
    {
        new WorkerSnapshot(
            "w-legacy", "legacy-node", WorkerState.Available, StageRole.Single, "cuda",
            12_000_000_000, 10_000_000_000, 32_000_000_000, 24_000_000_000,
            10.0, 20.0, 2_000_000_000, 8_000_000_000, 500, 500, 0, DateTimeOffset.UtcNow)
    };

    var coordinator = new NotFoundV2CoordinatorClient(workers);
    await using var vm = new ClusterMonitorViewModel(coordinator);

    await vm.RefreshCommand.ExecuteAsync();

    AssertEqual(1, vm.Workers.Count, "Legacy workers still populated when v2 endpoints return 404");
    AssertEqual(0, vm.Nodes.Count, "Nodes remains empty on 404");
    Assert(vm.ClusterStatus is null, "ClusterStatus remains null on 404");
    AssertEqual("1 worker(s), 0 active session(s)", vm.StatusText, "StatusText preserves legacy format when Nodes is empty");
}

static async Task TestClusterMonitorStreamAsync()
{
    var workers = new[]
    {
        new WorkerSnapshot(
            "w-stream", "node-stream", WorkerState.Available, StageRole.Single, "cuda",
            12_000_000_000, 10_000_000_000, 32_000_000_000, 24_000_000_000,
            10.0, 20.0, 2_000_000_000, 8_000_000_000, 500, 500, 1, DateTimeOffset.UtcNow)
    };

    var coordinator = new FakeAppCoordinatorClient([], workers);
    await using var vm = new ClusterMonitorViewModel(
        coordinator,
        telemetryPollInterval: TimeSpan.FromMilliseconds(20));

    await vm.StartTelemetryStreamCommand.ExecuteAsync();
    Assert(vm.IsTelemetryStreaming, "IsTelemetryStreaming should be true");

    var deadline = DateTime.UtcNow.AddSeconds(3);
    while (vm.TelemetryEvents.Count < 2 && DateTime.UtcNow < deadline)
    {
        await Task.Delay(15);
    }

    Assert(vm.TelemetryEvents.Count >= 2, $"Expected >= 2 telemetry events, got {vm.TelemetryEvents.Count}");
    await vm.StopTelemetryStreamCommand.ExecuteAsync();
    Assert(!vm.IsTelemetryStreaming, "IsTelemetryStreaming should be false after stop");
}

static async Task TestChatHistoryRenameEdgeCasesAsync()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-app-rename-{Guid.NewGuid():N}");
    try
    {
        var store = new JsonChatHistoryStore(tempDir);
        var now = DateTimeOffset.UtcNow;
        var older = new ChatThreadRecord(
            "t-old", "Old", "llama", now.AddMinutes(-10), now.AddMinutes(-10),
            [new ChatMessageRecord("user", "hi", now.AddMinutes(-10))]);
        var newer = new ChatThreadRecord(
            "t-new", "New", "llama", now.AddMinutes(-5), now.AddMinutes(-5), []);
        await store.SaveThreadAsync(older);
        await store.SaveThreadAsync(newer);

        var coordinator = new FakeAppCoordinatorClient([]);
        var vm = new PromptWorkspaceViewModel(coordinator, chatHistoryStore: store);
        await vm.LoadConversationsCommand.ExecuteAsync();
        AssertEqual(2, vm.Conversations.Count, "Two stored threads loaded");
        AssertEqual("t-new", vm.Conversations[0].ThreadId, "Newest thread is first before rename");

        vm.SelectConversation(vm.Conversations[1]);
        await vm.RenameConversationAsync("t-old", "  Renamed\nTitle  ");
        AssertEqual("t-old", vm.Conversations[0].ThreadId, "Renamed thread moves to the top");
        AssertEqual("Renamed Title", vm.Conversations[0].Title, "Renamed title is single-line and trimmed");
        AssertEqual("Renamed Title", vm.ActiveConversation?.Title, "Active conversation title updated");
        AssertEqual("Renamed Title", (await store.LoadThreadAsync("t-old"))?.Title, "Normalized title persisted");

        await vm.RenameConversationAsync("t-old", "\n \r");
        AssertEqual("Renamed Title", vm.Conversations[0].Title, "Whitespace-only rename is ignored");
        Assert(await store.RenameThreadAsync("missing-thread", "X") is null, "Rename missing thread returns null");

        var traversalThrew = false;
        try
        {
            await store.RenameThreadAsync("../escape", "X");
        }
        catch (ArgumentException)
        {
            traversalThrew = true;
        }
        Assert(traversalThrew, "Rename rejects path traversal thread IDs");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static async Task TestClusterMonitorStreamRestartAndDisposeAsync()
{
    var coordinator = new FakeAppCoordinatorClient([], []);
    var calls = 0;

    async IAsyncEnumerable<ClusterTelemetrySnapshot> OneShot(
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        calls++;
        await Task.Yield();
        yield return new ClusterTelemetrySnapshot(
            DateTimeOffset.UtcNow, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, []);
    }

    var vm = new ClusterMonitorViewModel(coordinator, telemetryStreamProvider: OneShot);
    await vm.StartTelemetryStreamCommand.ExecuteAsync();

    var deadline = DateTime.UtcNow.AddSeconds(2);
    while ((calls < 1 || vm.IsTelemetryStreaming || vm.TelemetryEvents.Count < 1) && DateTime.UtcNow < deadline)
    {
        await Task.Delay(10);
    }

    AssertEqual(1, calls, "One-shot stream provider called once");
    Assert(!vm.IsTelemetryStreaming, "Natural stream completion clears IsTelemetryStreaming");
    AssertEqual(1, vm.TelemetryEvents.Count, "First stream appended one snapshot");

    await vm.StartTelemetryStreamCommand.ExecuteAsync();
    deadline = DateTime.UtcNow.AddSeconds(2);
    while ((calls < 2 || vm.TelemetryEvents.Count < 2) && DateTime.UtcNow < deadline)
    {
        await Task.Delay(10);
    }

    AssertEqual(2, calls, "Stream restarts after natural completion");
    Assert(vm.TelemetryEvents.Count >= 2, "Restarted stream appends a new snapshot");

    await vm.DisposeAsync();
    await vm.DisposeAsync();
}

static async Task TestSettingsViewModelRoundTripAndAgentAsync()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-app-settings-{Guid.NewGuid():N}");
    var filePath = Path.Combine(tempDir, "settings.json");

    try
    {
        var store = new JsonFileSettingsStore(filePath);
        await using var supervisor = new WorkerAgentSupervisor(
            new StubHardwareProbe(DefaultSnapshot()),
            new FakeWorkerAgentClient(),
            options: new WorkerAgentOptions
            {
                WorkerId = "worker-settings-test",
                HeartbeatInterval = TimeSpan.FromMilliseconds(20)
            });

        var vm = new SettingsViewModel(store, supervisor)
        {
            CoordinatorUrl = "https://cluster.example.local:9443",
            DefaultModelId = "qwen2.5-14b",
            DefaultMaxTokens = 1024,
            DefaultTemperature = 0.25f,
            LocalCacheDirectory = Path.Combine(tempDir, "cache")
        };

        await vm.SaveCommand.ExecuteAsync();

        vm.CoordinatorUrl = "http://changed";
        vm.DefaultModelId = "changed";
        vm.DefaultMaxTokens = 64;
        vm.DefaultTemperature = 1.5f;

        await vm.LoadCommand.ExecuteAsync();
        AssertEqual("https://cluster.example.local:9443", vm.CoordinatorUrl, "CoordinatorUrl loaded");
        AssertEqual("qwen2.5-14b", vm.DefaultModelId, "DefaultModelId loaded");
        AssertEqual(1024, vm.DefaultMaxTokens, "DefaultMaxTokens loaded");
        AssertEqual(0.25f, vm.DefaultTemperature, "DefaultTemperature loaded");

        await vm.StartAgentCommand.ExecuteAsync();
        Assert(vm.IsAgentRunning, "IsAgentRunning should be true after StartAgentCommand");
        AssertEqual(AgentStatus.Running, vm.AgentStatus, "AgentStatus Running");

        var deadline = DateTime.UtcNow.AddSeconds(3);
        while (vm.AgentHeartbeatCount < 1 && DateTime.UtcNow < deadline)
        {
            await Task.Delay(15);
        }

        Assert(vm.AgentHeartbeatCount >= 1, "SettingsViewModel should track agent heartbeats");

        await vm.StopAgentCommand.ExecuteAsync();
        Assert(!vm.IsAgentRunning, "IsAgentRunning should be false after StopAgentCommand");
        AssertEqual(AgentStatus.Stopped, vm.AgentStatus, "AgentStatus Stopped");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static void TestSettingsViewModelSaveCommandUrlValidation()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-app-settings-url-{Guid.NewGuid():N}");
    var vm = new SettingsViewModel(new JsonFileSettingsStore(Path.Combine(tempDir, "settings.json")));

    Assert(vm.SaveCommand.CanExecute(null), "Default http URL should be savable");

    var invalidUrls = new[] { "", "   ", "not-a-url", "/relative/path", "ftp://localhost:21", "ws://localhost:8080" };
    foreach (var invalidUrl in invalidUrls)
    {
        vm.CoordinatorUrl = invalidUrl;
        Assert(!vm.SaveCommand.CanExecute(null), $"Expected SaveCommand.CanExecute == false for '{invalidUrl}'");
    }

    var validUrls = new[] { "http://localhost:8080", "https://cluster.example.local:9443", "  https://trimmed.example.local/api  " };
    foreach (var validUrl in validUrls)
    {
        vm.CoordinatorUrl = validUrl;
        Assert(vm.SaveCommand.CanExecute(null), $"Expected SaveCommand.CanExecute == true for '{validUrl}'");
    }
}

static async Task TestSettingsViewModelStaticRuntimeAndResetAsync()
{
    var tempDir = Path.Combine(Path.GetTempPath(), $"gpumesh-app-settings-ext-{Guid.NewGuid():N}");
    try
    {
        var settingsPath = Path.Combine(tempDir, "settings.json");
        var store = new JsonFileSettingsStore(settingsPath);
        var vm = new SettingsViewModel(store)
        {
            CoordinatorUrl = "http://192.168.1.50:8080",
            DefaultModelId = "llama-3.2-1b-instruct",
            DefaultMaxTokens = 256,
            DefaultTemperature = 0.3f,
            DefaultTopP = 0.85f,
            DefaultTopK = 25,
            DefaultStopSequences = "STOP\nEND",
            BearerToken = "secret-token",
            LocalCacheDirectory = Path.Combine(tempDir, "cache"),
            WorkerId = "gpu-node-01",
            WorkerP2pPort = 5010,
            WorkerMaxConcurrentSessions = 4,
            AutoStartWorkerAgent = true,
            AutoStartTelemetry = true
        };

        await vm.SaveCommand.ExecuteAsync();
        var loaded = await store.LoadAsync();
        AssertEqual(0.85f, loaded.DefaultTopP, "Persisted DefaultTopP");
        AssertEqual(25, loaded.DefaultTopK, "Persisted DefaultTopK");
        AssertEqual("STOP\nEND", loaded.DefaultStopSequences, "Persisted DefaultStopSequences");
        AssertEqual("secret-token", loaded.BearerToken, "Persisted BearerToken");
        AssertEqual("gpu-node-01", loaded.WorkerId, "Persisted WorkerId");
        AssertEqual(5010, loaded.WorkerP2pPort, "Persisted WorkerP2pPort");
        AssertEqual(4, loaded.WorkerMaxConcurrentSessions, "Persisted WorkerMaxConcurrentSessions");
        Assert(loaded.AutoStartWorkerAgent, "Persisted AutoStartWorkerAgent");
        Assert(loaded.AutoStartTelemetry, "Persisted AutoStartTelemetry");

        var promptVm = new PromptWorkspaceViewModel(new FakeAppCoordinatorClient([]));
        promptVm.ApplyDefaults(loaded);
        AssertEqual(0.85f, promptVm.TopP, "PromptWorkspaceViewModel TopP from ApplyDefaults");
        AssertEqual(25, promptVm.TopK, "PromptWorkspaceViewModel TopK from ApplyDefaults");
        AssertEqual("STOP\nEND", promptVm.StopSequencesText, "PromptWorkspaceViewModel StopSequencesText from ApplyDefaults");

        await vm.ResetDefaultsCommand.ExecuteAsync();
        AssertEqual("http://127.0.0.1:8080", vm.CoordinatorUrl, "Reset CoordinatorUrl");
        AssertEqual(5000, vm.WorkerP2pPort, "Reset WorkerP2pPort");
        Assert(!vm.AutoStartWorkerAgent, "Reset AutoStartWorkerAgent");
    }
    finally
    {
        if (Directory.Exists(tempDir))
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }
}

static HostHardwareSnapshot DefaultSnapshot() => new(
    Hostname: "test-host",
    OsDescription: "Windows 11",
    CpuCores: 8,
    TotalRamBytes: 16_000_000_000UL,
    AvailableRamBytes: 10_000_000_000UL,
    Gpus: []);

sealed class StubHardwareProbe(HostHardwareSnapshot snapshot) : IHardwareProbe
{
    public HostHardwareSnapshot CaptureSnapshot() => snapshot;
}

sealed class FakeWorkerAgentClient : IWorkerAgentClient
{
    private int _registerCalls;

    public int RegisterCalls => Volatile.Read(ref _registerCalls);

    public string? LastBearerToken { get; private set; }

    public WorkerRegistrationPayload? LastRegistration { get; private set; }

    public WorkerHeartbeatPayload? LastHeartbeat { get; private set; }

    public Task<WorkerSnapshot> RegisterWorkerAsync(
        WorkerRegistrationPayload payload,
        string bearerToken,
        CancellationToken ct = default)
    {
        Interlocked.Increment(ref _registerCalls);
        LastRegistration = payload;
        LastBearerToken = bearerToken;
        return Task.FromResult(ToSnapshot(payload.WorkerId, payload.Hostname, payload.ComputeBackend, payload.VramTotalBytes, payload.VramAvailableBytes, payload.RamTotalBytes, payload.RamAvailableBytes, 0.0, payload.LastHeartbeatUtc));
    }

    public Task<WorkerSnapshot> SendHeartbeatAsync(
        string workerId,
        WorkerHeartbeatPayload payload,
        string bearerToken,
        CancellationToken ct = default)
    {
        LastHeartbeat = payload;
        LastBearerToken = bearerToken;
        return Task.FromResult(ToSnapshot(workerId, "host", "cuda", payload.VramTotalBytes, payload.VramTotalBytes - payload.VramUsedBytes, payload.RamTotalBytes, payload.RamAvailableBytes, payload.GpuUtilizationPct, payload.TimestampUtc));
    }

    private static WorkerSnapshot ToSnapshot(
        string workerId,
        string hostname,
        string backend,
        ulong vramTotal,
        ulong vramAvail,
        ulong ramTotal,
        ulong ramAvail,
        double gpuUtil,
        DateTimeOffset timestamp) =>
        new(
            WorkerId: workerId,
            Hostname: hostname,
            State: WorkerState.Available,
            AssignedRole: null,
            ComputeBackend: backend,
            VramTotalBytes: vramTotal,
            VramAvailableBytes: vramAvail,
            RamTotalBytes: ramTotal,
            RamAvailableBytes: ramAvail,
            CpuUtilizationPct: 0.0,
            GpuUtilizationPct: gpuUtil,
            VramUsedBytes: vramTotal >= vramAvail ? vramTotal - vramAvail : 0UL,
            RamUsedBytes: ramTotal >= ramAvail ? ramTotal - ramAvail : 0UL,
            NetworkTxBps: 0,
            NetworkRxBps: 0,
            ActiveSessions: 0,
            LastHeartbeatUtc: timestamp);
}

sealed class FakeAppCoordinatorClient(
    IReadOnlyList<TokenChunkEvent> chunks,
    IReadOnlyList<WorkerSnapshot>? workers = null,
    IReadOnlyList<ExecutionSummaryDto>? sessions = null,
    IReadOnlyList<ModelCatalogDto>? models = null,
    IReadOnlyList<ClusterNodeDto>? nodes = null,
    ClusterStatusDto? clusterStatus = null,
    ClusterTopologyDto? topology = null,
    IReadOnlyList<LinkProbeDto>? links = null,
    ClusterMetricsDto? metrics = null) : ICoordinatorClient
{
    public List<string> DrainCalls { get; } = [];

    public List<string> ResumeCalls { get; } = [];

    public PromptSubmissionRequest? LastSubmittedRequest { get; private set; }

    public Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default)
    {
        LastSubmittedRequest = request;
        var sessionId = chunks.Count > 0 ? chunks[0].SessionId : "sess-empty";
        return Task.FromResult(new PromptSubmissionResponse(sessionId, "job-app-1", SessionState.Prefilling));
    }

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default) => Task.CompletedTask;

    public Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default) =>
        Task.FromResult(workers ?? []);

    public Task<IReadOnlyList<ExecutionSummaryDto>> GetSessionsAsync(CancellationToken ct = default) =>
        Task.FromResult(sessions ?? []);

    public Task<IReadOnlyList<ModelCatalogDto>> GetModelsAsync(CancellationToken ct = default) =>
        Task.FromResult(models ?? []);

    public Task<IReadOnlyList<ClusterNodeDto>> GetNodesAsync(CancellationToken ct = default) =>
        Task.FromResult(nodes ?? []);

    public Task<ClusterStatusDto?> GetClusterStatusAsync(CancellationToken ct = default) =>
        Task.FromResult(clusterStatus);

    public Task<ClusterTopologyDto?> GetTopologyAsync(CancellationToken ct = default) =>
        Task.FromResult(topology);

    public Task<IReadOnlyList<LinkProbeDto>> GetLinksAsync(CancellationToken ct = default) =>
        Task.FromResult(links ?? []);

    public Task<ClusterMetricsDto?> GetMetricsAsync(CancellationToken ct = default) =>
        Task.FromResult(metrics);

    public Task DrainNodeAsync(string nodeId, CancellationToken ct = default)
    {
        DrainCalls.Add(nodeId);
        return Task.CompletedTask;
    }

    public Task ResumeNodeAsync(string nodeId, CancellationToken ct = default)
    {
        ResumeCalls.Add(nodeId);
        return Task.CompletedTask;
    }

    public async IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        foreach (var chunk in chunks)
        {
            ct.ThrowIfCancellationRequested();
            await Task.Yield();
            yield return chunk;
        }
    }
}

sealed class BlockingAppCoordinatorClient(TaskCompletionSource firstChunkSeen) : ICoordinatorClient
{
    private int _cancelCalls;

    public int CancelCalls => Volatile.Read(ref _cancelCalls);

    public Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default) =>
        Task.FromResult(new PromptSubmissionResponse("sess-block-app", "job-block-app", SessionState.Prefilling));

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        Interlocked.Increment(ref _cancelCalls);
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
        firstChunkSeen.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, ct);
    }
}

sealed class ThrowingModelsCoordinatorClient : ICoordinatorClient
{
    public Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default) =>
        throw new NotSupportedException();

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default) => Task.CompletedTask;

    public Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<WorkerSnapshot>>([]);

    public Task<IReadOnlyList<ExecutionSummaryDto>> GetSessionsAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<ExecutionSummaryDto>>([]);

    public Task<IReadOnlyList<ModelCatalogDto>> GetModelsAsync(CancellationToken ct = default) =>
        Task.FromException<IReadOnlyList<ModelCatalogDto>>(new HttpRequestException("Coordinator offline"));

    public async IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await Task.CompletedTask;
        yield break;
    }
}

sealed class NotFoundV2CoordinatorClient(IReadOnlyList<WorkerSnapshot> workers) : ICoordinatorClient
{
    public Task<PromptSubmissionResponse> SubmitPromptAsync(PromptSubmissionRequest request, CancellationToken ct = default) =>
        throw new NotSupportedException();

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default) => Task.CompletedTask;

    public Task<IReadOnlyList<WorkerSnapshot>> GetWorkersAsync(CancellationToken ct = default) =>
        Task.FromResult(workers);

    public Task<IReadOnlyList<ExecutionSummaryDto>> GetSessionsAsync(CancellationToken ct = default) =>
        Task.FromResult<IReadOnlyList<ExecutionSummaryDto>>([]);

    public Task<IReadOnlyList<ClusterNodeDto>> GetNodesAsync(CancellationToken ct = default) =>
        Task.FromException<IReadOnlyList<ClusterNodeDto>>(new HttpRequestException("Not Found", null, HttpStatusCode.NotFound));

    public Task<ClusterStatusDto?> GetClusterStatusAsync(CancellationToken ct = default) =>
        Task.FromException<ClusterStatusDto?>(new HttpRequestException("Not Found", null, HttpStatusCode.NotFound));

    public async IAsyncEnumerable<TokenChunkEvent> StreamTokensAsync(
        string sessionId,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await Task.CompletedTask;
        yield break;
    }
}
