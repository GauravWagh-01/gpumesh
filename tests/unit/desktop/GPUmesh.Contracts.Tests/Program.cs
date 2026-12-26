using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using GPUmesh.Network.Clients;
using GPUmesh.Network.Models;

namespace GPUmesh.Contracts.Tests;

internal static class Program
{
    private static async Task<int> Main()
    {
        var tests = new (string Name, Func<Task> Run)[]
        {
            ("EnumJsonRoundTrips", Sync(TestEnumJsonRoundTrips)),
            ("EnumUpperSnakeCaseWireFormat", Sync(TestEnumUpperSnakeCaseWireFormat)),
            ("DtoJsonRoundTrips", Sync(TestDtoJsonRoundTrips)),
            ("PromptSubmissionValidation", Sync(TestPromptSubmissionValidation)),
            ("CoordinatorSubmitPrompt", TestCoordinatorSubmitPromptAsync),
            ("CoordinatorSubmitPromptRejectsNonSuccess", TestCoordinatorSubmitPromptRejectsNonSuccessAsync),
            ("CoordinatorCancelSession", TestCoordinatorCancelSessionAsync),
            ("CoordinatorGetWorkers", TestCoordinatorGetWorkersAsync),
            ("CoordinatorGetWorkersEmpty", TestCoordinatorGetWorkersEmptyAsync),
            ("CoordinatorStreamTokensConsumesSse", TestCoordinatorStreamTokensConsumesSseAsync),
            ("CoordinatorStreamTokensValidatesSessionId", Sync(TestCoordinatorStreamTokensValidatesSessionId)),
            ("CoordinatorBaseAddressValidation", Sync(TestCoordinatorBaseAddressValidation)),
            ("CoordinatorUpdateBaseAddress", TestCoordinatorUpdateBaseAddressAsync),
            ("CoordinatorGetSession", TestCoordinatorGetSessionAsync),
            ("CoordinatorGetModels", TestCoordinatorGetModelsAsync),
            ("CoordinatorGetNodes", TestCoordinatorGetNodesAsync),
            ("CoordinatorGetClusterStatus", TestCoordinatorGetClusterStatusAsync),
            ("CoordinatorGetTopologyLinksMetricsAndNodeActions", TestCoordinatorGetTopologyLinksMetricsAndNodeActionsAsync),
            ("NoTokenizationClassesInNetworkAssembly", Sync(TestNoTokenizationClassesInNetworkAssembly))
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

        Console.WriteLine($"Summary: {passed} passed, {failed} failed.");
        return failed == 0 ? 0 : 1;
    }

    private static Func<Task> Sync(Action action) => () =>
    {
        action();
        return Task.CompletedTask;
    };

    private static void TestEnumJsonRoundTrips()
    {
        AssertEnumRoundTrip<StageRole>();
        AssertEnumRoundTrip<WorkerState>();
        AssertEnumRoundTrip<SessionState>();
        AssertEnumRoundTrip<ArtifactState>();
        AssertEnumRoundTrip<ExecutionStatus>();
        AssertEnumRoundTrip<NodeStateV2>();
    }

    private static void AssertEnumRoundTrip<TEnum>() where TEnum : struct, Enum
    {
        foreach (var value in Enum.GetValues<TEnum>())
        {
            var json = JsonSerializer.Serialize(value, GpumeshJson.Options);
            var roundTripped = JsonSerializer.Deserialize<TEnum>(json, GpumeshJson.Options);
            AssertEqual(value, roundTripped, $"Enum round-trip failed for {typeof(TEnum).Name}.{value} ({json})");
        }
    }

    private static void TestEnumUpperSnakeCaseWireFormat()
    {
        AssertEqual("\"FIRST\"", JsonSerializer.Serialize(StageRole.First, GpumeshJson.Options), "StageRole.First");
        AssertEqual("\"SINGLE\"", JsonSerializer.Serialize(StageRole.Single, GpumeshJson.Options), "StageRole.Single");
        AssertEqual("\"STAGING_ARTIFACT\"", JsonSerializer.Serialize(WorkerState.StagingArtifact, GpumeshJson.Options), "WorkerState.StagingArtifact");
        AssertEqual("\"LOADING_MODEL\"", JsonSerializer.Serialize(WorkerState.LoadingModel, GpumeshJson.Options), "WorkerState.LoadingModel");
        AssertEqual("\"ALLOCATION_FAILED\"", JsonSerializer.Serialize(SessionState.AllocationFailed, GpumeshJson.Options), "SessionState.AllocationFailed");
        AssertEqual("\"RECOVERY_REQUIRED\"", JsonSerializer.Serialize(SessionState.RecoveryRequired, GpumeshJson.Options), "SessionState.RecoveryRequired");
        AssertEqual("\"MANIFEST_GENERATED\"", JsonSerializer.Serialize(ArtifactState.ManifestGenerated, GpumeshJson.Options), "ArtifactState.ManifestGenerated");
        AssertEqual("\"PREFILL_COMPLETE\"", JsonSerializer.Serialize(ExecutionStatus.PrefillComplete, GpumeshJson.Options), "ExecutionStatus.PrefillComplete");
        AssertEqual("\"DECODE_STEP\"", JsonSerializer.Serialize(ExecutionStatus.DecodeStep, GpumeshJson.Options), "ExecutionStatus.DecodeStep");
        AssertEqual("\"OFFLINE\"", JsonSerializer.Serialize(NodeStateV2.Offline, GpumeshJson.Options), "NodeStateV2.Offline");
        AssertEqual("\"READY\"", JsonSerializer.Serialize(NodeStateV2.Ready, GpumeshJson.Options), "NodeStateV2.Ready");
        AssertEqual("\"UNHEALTHY\"", JsonSerializer.Serialize(NodeStateV2.Unhealthy, GpumeshJson.Options), "NodeStateV2.Unhealthy");
        AssertEqual("\"DRAINING\"", JsonSerializer.Serialize(NodeStateV2.Draining, GpumeshJson.Options), "NodeStateV2.Draining");
    }

    private static void TestDtoJsonRoundTrips()
    {
        var sampling = new SamplingConfig(
            Temperature: 0.65f,
            TopP: 0.92f,
            TopK: 32,
            MinP: 0.05f,
            RepeatPenalty: 1.08f,
            RepeatLastN: 128,
            Seed: 42UL,
            Greedy: false);
        AssertRoundTrip(sampling);

        var stop = new StopConfig(
            MaxTokens: 256,
            EosTokenIds: [128001, 128009],
            StopSequences: ["</s>", "END"]);
        AssertRoundTrip(stop, (a, b) =>
            a.MaxTokens == b.MaxTokens &&
            a.EosTokenIds.SequenceEqual(b.EosTokenIds) &&
            (a.StopSequences ?? []).SequenceEqual(b.StopSequences ?? []));

        var request = new PromptSubmissionRequest(
            Prompt: "Explain pipeline parallelism in one paragraph.",
            ModelId: "llama-3.2-3b-instruct",
            SamplingConfig: sampling,
            StopConfig: stop,
            MaxContextTokens: 4096,
            Priority: 1,
            ClientId: "desktop-win-1");
        var requestJson = JsonSerializer.Serialize(request, GpumeshJson.Options);
        using (var doc = JsonDocument.Parse(requestJson))
        {
            AssertTrue(doc.RootElement.TryGetProperty("prompt", out _), "Expected camelCase 'prompt' property");
            AssertTrue(doc.RootElement.TryGetProperty("modelId", out _), "Expected camelCase 'modelId' property");
            AssertTrue(doc.RootElement.TryGetProperty("samplingConfig", out _), "Expected camelCase 'samplingConfig' property");
            AssertTrue(doc.RootElement.TryGetProperty("stopConfig", out _), "Expected camelCase 'stopConfig' property");
        }
        AssertRoundTrip(request, (a, b) =>
            a.Prompt == b.Prompt &&
            a.ModelId == b.ModelId &&
            a.SamplingConfig == b.SamplingConfig &&
            a.StopConfig.MaxTokens == b.StopConfig.MaxTokens &&
            a.StopConfig.EosTokenIds.SequenceEqual(b.StopConfig.EosTokenIds) &&
            (a.StopConfig.StopSequences ?? []).SequenceEqual(b.StopConfig.StopSequences ?? []) &&
            a.MaxContextTokens == b.MaxContextTokens &&
            a.Priority == b.Priority &&
            a.ClientId == b.ClientId);

        var response = new PromptSubmissionResponse("sess-100", "job-200", SessionState.Created);
        AssertRoundTrip(response);

        var chunk = new TokenChunkEvent("sess-100", 7, "hello world", false, null);
        AssertRoundTrip(chunk);

        var finalChunk = new TokenChunkEvent("sess-100", 8, "!", true, "EOS_TOKEN");
        AssertRoundTrip(finalChunk);

        var timestamp = new DateTimeOffset(2026, 12, 22, 0, 0, 0, TimeSpan.Zero);
        var worker = new WorkerSnapshot(
            WorkerId: "worker-1",
            Hostname: "gpu-node-01",
            State: WorkerState.Busy,
            AssignedRole: StageRole.First,
            ComputeBackend: "cuda",
            VramTotalBytes: 24UL * 1024 * 1024 * 1024,
            VramAvailableBytes: 8UL * 1024 * 1024 * 1024,
            RamTotalBytes: 64UL * 1024 * 1024 * 1024,
            RamAvailableBytes: 40UL * 1024 * 1024 * 1024,
            CpuUtilizationPct: 22.5,
            GpuUtilizationPct: 87.2,
            VramUsedBytes: 16UL * 1024 * 1024 * 1024,
            RamUsedBytes: 24UL * 1024 * 1024 * 1024,
            NetworkTxBps: 500_000_000,
            NetworkRxBps: 200_000_000,
            ActiveSessions: 2,
            LastHeartbeatUtc: timestamp);
        AssertRoundTrip(worker);

        var cluster = new ClusterTelemetrySnapshot(
            CapturedAtUtc: timestamp,
            TotalWorkers: 4,
            AvailableWorkers: 2,
            BusyWorkers: 2,
            ActiveSessions: 3,
            TotalVramBytes: 96UL * 1024 * 1024 * 1024,
            UsedVramBytes: 32UL * 1024 * 1024 * 1024,
            AverageGpuUtilizationPct: 45.0,
            AverageCpuUtilizationPct: 18.0,
            AggregateNetworkTxBps: 1_000_000_000,
            AggregateNetworkRxBps: 800_000_000,
            Workers: [worker]);
        AssertRoundTrip(cluster, (a, b) =>
            a.CapturedAtUtc == b.CapturedAtUtc &&
            a.TotalWorkers == b.TotalWorkers &&
            a.Workers.Count == b.Workers.Count &&
            a.Workers[0] == b.Workers[0]);

        var summary = new ExecutionSummaryDto(
            SessionId: "sess-100",
            JobId: "job-200",
            ModelId: "llama-3.2-3b-instruct",
            Status: ExecutionStatus.Completed,
            SessionState: SessionState.Completed,
            PromptTokens: 42,
            GeneratedTokens: 128,
            PrefillDurationMs: 112.4,
            DecodeDurationMs: 1980.6,
            TokensPerSecond: 64.6,
            FinishReason: "EOS_TOKEN",
            ErrorCode: null,
            ErrorMessage: null,
            StartedAtUtc: timestamp,
            CompletedAtUtc: timestamp.AddSeconds(2.1));
        AssertRoundTrip(summary);

        var caps = new NodeCapabilitiesDto(
            Os: "windows",
            Arch: "x86_64",
            CpuCores: 16,
            RamTotalBytes: 64UL * 1024 * 1024 * 1024,
            RamAvailableBytes: 48UL * 1024 * 1024 * 1024,
            GpuName: "NVIDIA RTX 4090",
            GpuVendor: "NVIDIA",
            ComputeBackend: "cuda",
            VramTotalBytes: 24UL * 1024 * 1024 * 1024,
            VramAvailableBytes: 20UL * 1024 * 1024 * 1024,
            NetworkBandwidthBps: 10_000_000_000UL,
            MaxConcurrentSessions: 4);
        AssertRoundTrip(caps);

        var resources = new NodeResourceSnapshotDto(
            CpuUtilizationPct: 24.5,
            RamUsedBytes: 16UL * 1024 * 1024 * 1024,
            GpuUtilizationPct: 67.2,
            VramUsedBytes: 4UL * 1024 * 1024 * 1024,
            GpuTemperatureC: 61.5,
            NetworkTxBps: 120_000_000UL,
            NetworkRxBps: 80_000_000UL);
        AssertRoundTrip(resources);

        var nodeDto = new ClusterNodeDto(
            NodeId: "node-01",
            Name: "gpu-box-1",
            NodeName: "gpu-box-1",
            Platform: "windows-x86_64",
            State: NodeStateV2.Ready,
            TransientState: "NONE",
            Schedulable: true,
            Revoked: false,
            CertificateRevoked: false,
            Quarantined: false,
            EnrolledAtUtc: timestamp,
            StateChangedAtUtc: timestamp,
            LastHeartbeatUtc: timestamp.AddSeconds(10),
            LastHeartbeatSeq: 5,
            ConsecutiveGoodHeartbeats: 5,
            Capabilities: caps,
            LatestResources: resources,
            Workers: [new NodeWorkerStatusDto("w-1", "pipe-1", 1, 1, 0, 1024, 0, false)]);
        AssertRoundTrip(nodeDto, (a, b) =>
            a.NodeId == b.NodeId &&
            a.State == b.State &&
            a.Capabilities == b.Capabilities &&
            a.LatestResources == b.LatestResources &&
            (a.Workers ?? []).SequenceEqual(b.Workers ?? []));

        var clusterStatus = new ClusterStatusDto(
            Status: "ok",
            Health: "HEALTHY",
            SpecVersion: "2.1.0",
            TotalNodes: 2,
            SchedulableNodes: 2,
            NodeCountsByState: new Dictionary<string, int> { ["READY"] = 2, ["OFFLINE"] = 0 },
            TotalWorkers: 2,
            AvailableWorkers: 1,
            BusyWorkers: 1,
            ActiveSessions: 1,
            RegisteredModels: 3);
        AssertRoundTrip(clusterStatus, (a, b) =>
            a.Status == b.Status &&
            a.Health == b.Health &&
            a.TotalNodes == b.TotalNodes &&
            a.NodeCountsByState.Count == b.NodeCountsByState.Count &&
            a.NodeCountsByState["READY"] == b.NodeCountsByState["READY"]);
    }

    private static void TestPromptSubmissionValidation()
    {
        var sampling = new SamplingConfig();
        var stop = new StopConfig(64, [2]);

        var rawTemplateLikePrompt = "<|begin_of_text|>User: hello\nAssistant:";
        var valid = new PromptSubmissionRequest(rawTemplateLikePrompt, "llama-3", sampling, stop);
        valid.Validate();
        AssertEqual(rawTemplateLikePrompt, valid.Prompt, "Raw prompt must pass through unmodified");

        AssertThrows<ArgumentException>(() =>
            new PromptSubmissionRequest("", "llama-3", sampling, stop).Validate(), "Empty prompt");
        AssertThrows<ArgumentException>(() =>
            new PromptSubmissionRequest("   \t\n ", "llama-3", sampling, stop).Validate(), "Whitespace prompt");
        AssertThrows<ArgumentException>(() =>
            new PromptSubmissionRequest("hello", "", sampling, stop).Validate(), "Empty modelId");
        AssertThrows<ArgumentException>(() =>
            new PromptSubmissionRequest("hello", "   ", sampling, stop).Validate(), "Whitespace modelId");
        AssertThrows<ArgumentNullException>(() =>
            new PromptSubmissionRequest("hello", "llama-3", null!, stop).Validate(), "Null samplingConfig");
        AssertThrows<ArgumentNullException>(() =>
            new PromptSubmissionRequest("hello", "llama-3", sampling, null!).Validate(), "Null stopConfig");
        AssertThrows<ArgumentNullException>(() =>
            new PromptSubmissionRequest("hello", "llama-3", sampling, new StopConfig(16, null!)).Validate(), "Null EosTokenIds");
    }

    private static async Task TestCoordinatorSubmitPromptAsync()
    {
        var handler = new StubHttpMessageHandler(async req =>
        {
            AssertEqual(HttpMethod.Post, req.Method, "HTTP method");
            AssertEqual("http://localhost:8080/api/v1/jobs", req.RequestUri?.ToString(), "Request URI");
            AssertEqual("application/json", req.Content?.Headers.ContentType?.MediaType, "Content-Type");

            var body = await req.Content!.ReadAsStringAsync().ConfigureAwait(false);
            using var doc = JsonDocument.Parse(body);
            AssertEqual("raw prompt text", doc.RootElement.GetProperty("prompt").GetString(), "Raw prompt JSON value");
            AssertEqual("llama-3.2", doc.RootElement.GetProperty("modelId").GetString(), "ModelId JSON value");
            AssertFalse(doc.RootElement.TryGetProperty("tokenIds", out _), "Client must not send tokenIds");

            return JsonResponse(HttpStatusCode.Accepted,
                new PromptSubmissionResponse("sess-abc", "job-xyz", SessionState.Created));
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));
        var request = new PromptSubmissionRequest(
            "raw prompt text",
            "llama-3.2",
            new SamplingConfig(Temperature: 0.5f),
            new StopConfig(MaxTokens: 128, EosTokenIds: [128001]));

        var response = await client.SubmitPromptAsync(request).ConfigureAwait(false);
        AssertEqual("sess-abc", response.SessionId, "SessionId");
        AssertEqual("job-xyz", response.JobId, "JobId");
        AssertEqual(SessionState.Created, response.SessionState, "SessionState");
    }

    private static async Task TestCoordinatorSubmitPromptRejectsNonSuccessAsync()
    {
        var handler = new StubHttpMessageHandler(_ =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.ServiceUnavailable)));

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));
        var request = new PromptSubmissionRequest("hi", "llama-3", new SamplingConfig(), new StopConfig(16, [2]));

        await AssertThrowsAsync<HttpRequestException>(() => client.SubmitPromptAsync(request)).ConfigureAwait(false);
        await AssertThrowsAsync<ArgumentException>(() =>
            client.SubmitPromptAsync(request with { Prompt = "   " })).ConfigureAwait(false);
    }

    private static async Task TestCoordinatorCancelSessionAsync()
    {
        Uri? seenUri = null;
        HttpMethod? seenMethod = null;

        var handler = new StubHttpMessageHandler(req =>
        {
            seenMethod = req.Method;
            seenUri = req.RequestUri;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK));
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080/control"));

        await client.CancelSessionAsync("sess/123").ConfigureAwait(false);
        AssertEqual(HttpMethod.Post, seenMethod, "Cancel HTTP method");
        AssertEqual("http://localhost:8080/control/api/v1/sessions/sess%2F123/cancel", seenUri?.ToString(), "Cancel URI");

        await AssertThrowsAsync<ArgumentException>(() => client.CancelSessionAsync(" ")).ConfigureAwait(false);
    }

    private static async Task TestCoordinatorGetWorkersAsync()
    {
        var expected = new[]
        {
            new WorkerSnapshot(
                "w-1", "node-a", WorkerState.Available, StageRole.First, "mock",
                8000, 7500, 16000, 12000, 10.0, 0.0, 500, 4000, 0, 0, 0,
                new DateTimeOffset(2026, 12, 22, 1, 0, 0, TimeSpan.Zero)),
            new WorkerSnapshot(
                "w-2", "node-b", WorkerState.LoadingModel, StageRole.Last, "cuda",
                24000, 10000, 64000, 50000, 45.0, 30.0, 14000, 14000, 100, 200, 1,
                new DateTimeOffset(2026, 12, 22, 1, 0, 5, TimeSpan.Zero))
        };

        var handler = new StubHttpMessageHandler(req =>
        {
            AssertEqual(HttpMethod.Get, req.Method, "GetWorkers HTTP method");
            AssertEqual("http://localhost:8080/api/v1/workers", req.RequestUri?.ToString(), "GetWorkers URI");
            return Task.FromResult(JsonResponse(HttpStatusCode.OK, expected));
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));
        var workers = await client.GetWorkersAsync().ConfigureAwait(false);

        AssertEqual(2, workers.Count, "Worker count");
        AssertEqual(expected[0], workers[0], "Worker 0");
        AssertEqual(expected[1], workers[1], "Worker 1");
    }

    private static async Task TestCoordinatorGetWorkersEmptyAsync()
    {
        var handler = new StubHttpMessageHandler(_ =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("[]", Encoding.UTF8, "application/json")
            }));

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));
        var workers = await client.GetWorkersAsync().ConfigureAwait(false);
        AssertEqual(0, workers.Count, "Expected empty worker list");
    }

    private static async Task TestCoordinatorStreamTokensConsumesSseAsync()
    {
        const string sseBody =
            "data: {\"sessionId\":\"sess-1\",\"sequencePos\":0,\"textChunk\":\"Hello\",\"isFinal\":false,\"finishReason\":null}\n\n" +
            "data: {\"sessionId\":\"sess-1\",\"sequencePos\":1,\"textChunk\":\"!\",\"isFinal\":true,\"finishReason\":\"EOS_TOKEN\"}\n\n";

        var handler = new StubHttpMessageHandler(req =>
        {
            AssertEqual(HttpMethod.Get, req.Method, "Stream HTTP method");
            AssertEqual("http://localhost:8080/api/v1/sessions/sess-1/stream", req.RequestUri?.ToString(), "Stream URI");
            AssertTrue(req.Headers.Accept.Any(a => a.MediaType == "text/event-stream"), "Accept text/event-stream");
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(sseBody, Encoding.UTF8, "text/event-stream")
            });
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));
        var chunks = new List<TokenChunkEvent>();
        await foreach (var chunk in client.StreamTokensAsync("sess-1").ConfigureAwait(false))
        {
            chunks.Add(chunk);
        }

        AssertEqual(2, chunks.Count, "SSE chunk count");
        AssertEqual("Hello", chunks[0].TextChunk, "SSE chunk 0 text");
        AssertFalse(chunks[0].IsFinal, "SSE chunk 0 not final");
        AssertEqual("!", chunks[1].TextChunk, "SSE chunk 1 text");
        AssertTrue(chunks[1].IsFinal, "SSE chunk 1 final");
        AssertEqual("EOS_TOKEN", chunks[1].FinishReason, "SSE chunk 1 finish reason");
    }

    private static void TestCoordinatorStreamTokensValidatesSessionId()
    {
        using var http = new HttpClient(new StubHttpMessageHandler(_ =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK))));
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));

        AssertThrows<ArgumentException>(() => _ = client.StreamTokensAsync(""), "Empty sessionId");
        AssertThrows<ArgumentException>(() => _ = client.StreamTokensAsync("   "), "Whitespace sessionId");
    }

    private static void TestCoordinatorBaseAddressValidation()
    {
        using var http = new HttpClient(new StubHttpMessageHandler(_ =>
            Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK))));

        AssertThrows<ArgumentException>(() => _ = new CoordinatorClient(http, new Uri("/relative", UriKind.Relative)), "Relative URI");
        AssertThrows<ArgumentException>(() => _ = new CoordinatorClient(http, new Uri("ftp://localhost:21")), "Unsupported scheme");
    }

    private static async Task TestCoordinatorUpdateBaseAddressAsync()
    {
        Uri? seenUri = null;
        var handler = new StubHttpMessageHandler(req =>
        {
            seenUri = req.RequestUri;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent("[]", Encoding.UTF8, "application/json")
            });
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));
        AssertEqual("http://localhost:8080/", client.BaseAddress.ToString(), "Initial normalized BaseAddress");

        var updatedUri = new Uri("https://cluster.example.local:9443/control");
        client.UpdateBaseAddress(updatedUri);
        AssertEqual("https://cluster.example.local:9443/control/", client.BaseAddress.ToString(), "Updated normalized BaseAddress");

        _ = await client.GetWorkersAsync().ConfigureAwait(false);
        AssertEqual("https://cluster.example.local:9443/control/api/v1/workers", seenUri?.ToString(), "GetWorkers uses updated BaseAddress");

        AssertThrows<ArgumentException>(() => client.UpdateBaseAddress(new Uri("/relative", UriKind.Relative)), "Relative URI update");
        AssertThrows<ArgumentException>(() => client.UpdateBaseAddress(new Uri("ftp://localhost:21")), "Unsupported scheme update");
        AssertEqual("https://cluster.example.local:9443/control/", client.BaseAddress.ToString(), "Invalid UpdateBaseAddress preserves previous BaseAddress");
    }

    private static async Task TestCoordinatorGetSessionAsync()
    {
        var timestamp = new DateTimeOffset(2026, 12, 22, 12, 0, 0, TimeSpan.Zero);
        var expected = new ExecutionSummaryDto(
            SessionId: "sess/100",
            JobId: "job-200",
            ModelId: "llama-3.2-3b",
            Status: ExecutionStatus.Completed,
            SessionState: SessionState.Completed,
            PromptTokens: 16,
            GeneratedTokens: 32,
            PrefillDurationMs: 45.2,
            DecodeDurationMs: 510.8,
            TokensPerSecond: 62.6,
            FinishReason: "EOS_TOKEN",
            ErrorCode: null,
            ErrorMessage: null,
            StartedAtUtc: timestamp,
            CompletedAtUtc: timestamp.AddSeconds(1));

        var callCount = 0;
        var handler = new StubHttpMessageHandler(req =>
        {
            callCount++;
            AssertEqual(HttpMethod.Get, req.Method, "GetSession HTTP method");
            if (callCount == 1)
            {
                AssertEqual("http://localhost:8080/api/v1/sessions/sess%2F100", req.RequestUri?.ToString(), "GetSession 200 URI");
                return Task.FromResult(JsonResponse(HttpStatusCode.OK, expected));
            }

            AssertEqual("http://localhost:8080/api/v1/sessions/missing-session", req.RequestUri?.ToString(), "GetSession 404 URI");
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"));

        var actual = await client.GetSessionAsync("sess/100").ConfigureAwait(false);
        AssertEqual(expected, actual, "GetSession 200 summary");

        var missing = await client.GetSessionAsync("missing-session").ConfigureAwait(false);
        AssertTrue(missing is null, "GetSession 404 must return null");

        await AssertThrowsAsync<ArgumentException>(() => client.GetSessionAsync("   ")).ConfigureAwait(false);
    }

    private static async Task TestCoordinatorGetModelsAsync()
    {
        var registeredAt = new DateTimeOffset(2026, 12, 23, 8, 0, 0, TimeSpan.Zero);
        var expected = new[]
        {
            new ModelCatalogDto(
                ModelId: "llama-3.2-3b-instruct",
                ModelVersion: "1.0.0",
                Architecture: "llama",
                NumLayers: 28,
                TiedEmbeddings: true,
                SizeBytes: 2_147_483_648L,
                ManifestSha256: "abc123def456",
                RuntimeMode: "pipeline",
                RegisteredAtUtc: registeredAt),
            new ModelCatalogDto(
                ModelId: "qwen2.5-7b",
                ModelVersion: "2.1.0",
                Architecture: "qwen2",
                NumLayers: 28,
                TiedEmbeddings: false,
                SizeBytes: 4_800_000_000L,
                ManifestSha256: "7890fedcba",
                RuntimeMode: "single",
                RegisteredAtUtc: registeredAt.AddMinutes(5))
        };

        string? seenScheme = null;
        string? seenToken = null;
        var handler = new StubHttpMessageHandler(req =>
        {
            AssertEqual(HttpMethod.Get, req.Method, "GetModels HTTP method");
            AssertEqual("http://localhost:8080/api/v1/models", req.RequestUri?.ToString(), "GetModels URI");
            seenScheme = req.Headers.Authorization?.Scheme;
            seenToken = req.Headers.Authorization?.Parameter;
            return Task.FromResult(JsonResponse(HttpStatusCode.OK, new ModelListResponse(expected)));
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"), bearerToken: "secret-token-123");

        var models = await client.GetModelsAsync().ConfigureAwait(false);
        AssertEqual("Bearer", seenScheme, "Bearer auth scheme");
        AssertEqual("secret-token-123", seenToken, "Bearer auth token");
        AssertEqual(2, models.Count, "Model count");
        AssertEqual(expected[0], models[0], "Model 0");
        AssertEqual(expected[1], models[1], "Model 1");
    }

    private static async Task TestCoordinatorGetNodesAsync()
    {
        const string coordinatorNodesJson = """
            {
              "nodes": [
                {
                  "nodeId": "node-win-01",
                  "name": "workstation-1",
                  "nodeName": "workstation-1",
                  "platform": "windows-x86_64",
                  "state": "READY",
                  "transientState": "NONE",
                  "schedulable": true,
                  "revoked": false,
                  "certificateRevoked": false,
                  "quarantined": false,
                  "enrolledAt": "2026-12-23T10:00:00Z",
                  "enrolledAtUtc": "2026-12-23T10:00:00Z",
                  "stateChangedAt": "2026-12-23T10:01:00Z",
                  "stateChangedAtUtc": "2026-12-23T10:01:00Z",
                  "lastHeartbeatAt": "2026-12-23T10:05:00Z",
                  "lastHeartbeatUtc": "2026-12-23T10:05:00Z",
                  "lastHeartbeatSeq": 42,
                  "consecutiveGoodHeartbeats": 12,
                  "drainDeadlineSeconds": 0,
                  "drainForce": false,
                  "capabilities": {
                    "os": "Windows 11",
                    "arch": "x86_64",
                    "cpuCores": 16,
                    "ramTotalBytes": 68719476736,
                    "ramAvailableBytes": 51539607552,
                    "gpuName": "NVIDIA RTX 4090",
                    "gpuVendor": "NVIDIA",
                    "computeBackend": "cuda",
                    "vramTotalBytes": 25769803776,
                    "vramAvailableBytes": 21474836480,
                    "networkBandwidthBps": 10000000000,
                    "diskCacheTotalBytes": 500000000000,
                    "diskCacheAvailableBytes": 400000000000,
                    "supportedDataTypes": ["F16", "Q4_K_M"],
                    "maxConcurrentSessions": 4
                  },
                  "protocolVersions": {
                    "daemonVersion": "2.1.0",
                    "engineVersion": "2.1.0",
                    "llamaCppCommit": "abc123",
                    "ipcVersion": 1,
                    "controlVersion": 2,
                    "gpmsVersion": 1
                  },
                  "cachedArtifacts": [],
                  "latestResources": {
                    "cpuUtilizationPct": 18.5,
                    "ramUsedBytes": 17179869184,
                    "gpuUtilizationPct": 72.0,
                    "vramUsedBytes": 4294967296,
                    "gpuTemperatureC": 64.0,
                    "networkTxBps": 125000000,
                    "networkRxBps": 95000000
                  },
                  "workers": [
                    {
                      "workerId": "w-node-1",
                      "pipelineId": "pipe-llama",
                      "pipelineGenerationId": 3,
                      "activeSessions": 1,
                      "queueDepth": 0,
                      "kvUsedBytes": 1073741824,
                      "restartCount": 0,
                      "quarantined": false
                    }
                  ]
                },
                {
                  "nodeId": "node-linux-02",
                  "name": "rack-2",
                  "nodeName": "rack-2",
                  "platform": "linux-x86_64",
                  "state": "DRAINING",
                  "transientState": "NONE",
                  "schedulable": false,
                  "revoked": false,
                  "certificateRevoked": false,
                  "quarantined": false,
                  "enrolledAt": "2026-12-23T09:00:00Z",
                  "enrolledAtUtc": "2026-12-23T09:00:00Z",
                  "stateChangedAt": "2026-12-23T10:04:00Z",
                  "stateChangedAtUtc": "2026-12-23T10:04:00Z",
                  "lastHeartbeatAt": null,
                  "lastHeartbeatUtc": null,
                  "lastHeartbeatSeq": 0,
                  "consecutiveGoodHeartbeats": 0,
                  "drainDeadlineSeconds": 120,
                  "drainForce": false,
                  "capabilities": null,
                  "protocolVersions": null,
                  "cachedArtifacts": [],
                  "latestResources": null,
                  "workers": []
                }
              ]
            }
            """;

        string? seenScheme = null;
        string? seenToken = null;
        var callIndex = 0;
        var handler = new StubHttpMessageHandler(req =>
        {
            callIndex++;
            AssertEqual(HttpMethod.Get, req.Method, "GetNodes HTTP method");
            AssertEqual("http://localhost:8080/api/v1/nodes", req.RequestUri?.ToString(), "GetNodes URI");
            seenScheme = req.Headers.Authorization?.Scheme;
            seenToken = req.Headers.Authorization?.Parameter;
            var payload = callIndex == 1
                ? coordinatorNodesJson
                : """[{"nodeId":"node-arr","name":"arr","nodeName":"arr","platform":"linux","state":"UNHEALTHY","transientState":"NONE","schedulable":false,"revoked":false,"certificateRevoked":false,"quarantined":true,"enrolledAtUtc":"2026-12-23T10:00:00Z","stateChangedAtUtc":"2026-12-23T10:00:00Z","lastHeartbeatUtc":null,"lastHeartbeatSeq":1,"consecutiveGoodHeartbeats":0,"capabilities":null,"latestResources":null,"workers":[]}]""";
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            });
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"), bearerToken: "nodes-bearer-token");

        var nodes = await client.GetNodesAsync().ConfigureAwait(false);
        AssertEqual("Bearer", seenScheme, "GetNodes Bearer scheme");
        AssertEqual("nodes-bearer-token", seenToken, "GetNodes Bearer token");
        AssertEqual(2, nodes.Count, "GetNodes count");

        AssertEqual("node-win-01", nodes[0].NodeId, "Node 0 NodeId");
        AssertEqual("workstation-1", nodes[0].NodeName, "Node 0 NodeName");
        AssertEqual(NodeStateV2.Ready, nodes[0].State, "Node 0 State");
        AssertTrue(nodes[0].Schedulable, "Node 0 Schedulable");
        AssertEqual(42L, nodes[0].LastHeartbeatSeq, "Node 0 LastHeartbeatSeq");
        AssertEqual("NVIDIA RTX 4090", nodes[0].Capabilities?.GpuName, "Node 0 GPU name");
        AssertEqual(25769803776UL, nodes[0].Capabilities?.VramTotalBytes, "Node 0 VRAM total");
        AssertEqual(72.0, nodes[0].LatestResources?.GpuUtilizationPct, "Node 0 GPU util");
        AssertEqual(1, nodes[0].Workers?.Count, "Node 0 workers count");
        AssertEqual("w-node-1", nodes[0].Workers?[0].WorkerId, "Node 0 worker ID");

        AssertEqual("node-linux-02", nodes[1].NodeId, "Node 1 NodeId");
        AssertEqual(NodeStateV2.Draining, nodes[1].State, "Node 1 State");
        AssertFalse(nodes[1].Schedulable, "Node 1 Schedulable");
        AssertTrue(nodes[1].LastHeartbeatUtc is null, "Node 1 null LastHeartbeatUtc");
        AssertTrue(nodes[1].Capabilities is null, "Node 1 null Capabilities");
        AssertTrue(nodes[1].LatestResources is null, "Node 1 null LatestResources");

        var arrayNodes = await client.GetNodesAsync().ConfigureAwait(false);
        AssertEqual(1, arrayNodes.Count, "Bare array GetNodes count");
        AssertEqual(NodeStateV2.Unhealthy, arrayNodes[0].State, "Bare array node state");
        AssertTrue(arrayNodes[0].Quarantined, "Bare array node quarantined");
    }

    private static async Task TestCoordinatorGetClusterStatusAsync()
    {
        const string clusterStatusJson = """
            {
              "status": "ok",
              "health": "HEALTHY",
              "specVersion": "2.1.0",
              "totalNodes": 3,
              "schedulableNodes": 2,
              "nodeCountsByState": {
                "READY": 2,
                "UNHEALTHY": 0,
                "OFFLINE": 0,
                "DRAINING": 1
              },
              "totalWorkers": 4,
              "availableWorkers": 3,
              "busyWorkers": 1,
              "activeSessions": 2,
              "registeredModels": 5
            }
            """;

        string? seenScheme = null;
        string? seenToken = null;
        var handler = new StubHttpMessageHandler(req =>
        {
            AssertEqual(HttpMethod.Get, req.Method, "GetClusterStatus HTTP method");
            AssertEqual("http://localhost:8080/api/v1/cluster/status", req.RequestUri?.ToString(), "GetClusterStatus URI");
            seenScheme = req.Headers.Authorization?.Scheme;
            seenToken = req.Headers.Authorization?.Parameter;
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(clusterStatusJson, Encoding.UTF8, "application/json")
            });
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"), bearerToken: "cluster-bearer-token");

        var status = await client.GetClusterStatusAsync().ConfigureAwait(false);
        AssertTrue(status is not null, "ClusterStatus must not be null");
        AssertEqual("Bearer", seenScheme, "GetClusterStatus Bearer scheme");
        AssertEqual("cluster-bearer-token", seenToken, "GetClusterStatus Bearer token");
        AssertEqual("ok", status!.Status, "Status");
        AssertEqual("HEALTHY", status.Health, "Health");
        AssertEqual("2.1.0", status.SpecVersion, "SpecVersion");
        AssertEqual(3, status.TotalNodes, "TotalNodes");
        AssertEqual(2, status.SchedulableNodes, "SchedulableNodes");
        AssertEqual(2, status.NodeCountsByState["READY"], "READY node count");
        AssertEqual(1, status.NodeCountsByState["DRAINING"], "DRAINING node count");
        AssertEqual(4, status.TotalWorkers, "TotalWorkers");
        AssertEqual(3, status.AvailableWorkers, "AvailableWorkers");
        AssertEqual(1, status.BusyWorkers, "BusyWorkers");
        AssertEqual(2, status.ActiveSessions, "ActiveSessions");
        AssertEqual(5, status.RegisteredModels, "RegisteredModels");
    }

    private static async Task TestCoordinatorGetTopologyLinksMetricsAndNodeActionsAsync()
    {
        const string topologyJson = """
            {
              "nodes": [{"nodeId":"node-win-01","name":"workstation-1","platform":"windows-x86_64","state":"READY","schedulable":true,"workers":[]}],
              "workers": [{"workerId":"w-1","hostname":"workstation-1","state":"AVAILABLE","assignedRole":"FIRST","computeBackend":"cuda","vramTotalBytes":25769803776,"vramAvailableBytes":21474836480,"vramUsedBytes":4294967296,"gpuUtilizationPct":72.0,"cpuUtilizationPct":18.5,"activeSessions":1,"lastHeartbeatUtc":"2026-12-23T10:05:00Z"}],
              "pipelines": [{"sessionId":"sess-1","sessionState":"DECODING","pipelineEpoch":4,"modelId":"llama-3.2","totalLayers":32,"estimatedTotalVramBytes":8589934592,"stages":[{"stageId":0,"workerId":"w-1","role":"FIRST","startLayer":0,"endLayer":15,"estimatedVramBytes":4294967296,"estimatedKvBytes":1073741824},{"stageId":1,"workerId":"w-2","role":"LAST","startLayer":16,"endLayer":31,"estimatedVramBytes":4294967296,"estimatedKvBytes":1073741824}]}],
              "activeSessions": [{"sessionId":"sess-1","modelId":"llama-3.2","sessionState":"DECODING"}]
            }
            """;
        const string linksJson = """
            {"links":[{"sourceNodeId":"node-win-01","targetNodeId":"node-linux-02","rttMs":1.25,"bandwidthMbps":940.5,"packetLossPct":0.1,"measuredAtUtc":"2026-12-23T10:06:00Z"}]}
            """;
        const string metricsJson = """
            {
              "capturedAtUtc":"2026-12-23T10:07:00Z",
              "totalWorkers":2,"availableWorkers":1,"busyWorkers":1,"activeSessions":2,
              "totalVramBytes":25769803776,"usedVramBytes":4294967296,
              "averageGpuUtilizationPct":72.0,"averageCpuUtilizationPct":18.5,
              "aggregateNetworkTxBps":125000000,"aggregateNetworkRxBps":95000000,
              "totalThroughputTokensPerSec":42.5
            }
            """;

        var seen = new List<string>();
        string? seenBearer = null;
        var handler = new StubHttpMessageHandler(req =>
        {
            var path = req.RequestUri?.AbsolutePath ?? string.Empty;
            seen.Add($"{req.Method} {path}");
            seenBearer = req.Headers.Authorization?.Parameter;
            var payload = path switch
            {
                "/api/v1/cluster/topology" => topologyJson,
                "/api/v1/cluster/links" => linksJson,
                "/api/v1/cluster/metrics" => metricsJson,
                _ => "{}"
            };
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            });
        });

        using var http = new HttpClient(handler);
        var client = new CoordinatorClient(http, new Uri("http://localhost:8080"), bearerToken: "topology-bearer");

        var topology = await client.GetTopologyAsync().ConfigureAwait(false);
        AssertTrue(topology is not null, "Topology must not be null");
        AssertEqual(1, topology!.Nodes.Count, "Topology node count");
        AssertEqual("READY", topology.Nodes[0].State, "Topology node state");
        AssertEqual(1, topology.Workers.Count, "Topology worker count");
        AssertEqual("FIRST", topology.Workers[0].AssignedRole, "Topology worker role");
        AssertEqual(1, topology.Pipelines.Count, "Topology pipeline count");
        AssertEqual(2, topology.Pipelines[0].Stages?.Count ?? 0, "Pipeline stage count");
        AssertTrue(topology.Pipelines[0].StageSummary.Contains("FIRST:w-1 [0-15]", StringComparison.Ordinal), $"StageSummary: {topology.Pipelines[0].StageSummary}");
        AssertTrue(topology.Pipelines[0].StageSummary.Contains("LAST:w-2 [16-31]", StringComparison.Ordinal), "StageSummary includes LAST stage");
        AssertEqual(1, topology.ActiveSessions.Count, "Topology active session count");

        var links = await client.GetLinksAsync().ConfigureAwait(false);
        AssertEqual(1, links.Count, "Links count");
        AssertEqual("node-win-01", links[0].SourceNodeId, "Link source");
        AssertEqual(1.25, links[0].RttMs, "Link RTT");
        AssertEqual(940.5, links[0].BandwidthMbps, "Link bandwidth");

        var metrics = await client.GetMetricsAsync().ConfigureAwait(false);
        AssertTrue(metrics is not null, "Metrics must not be null");
        AssertEqual(2, metrics!.TotalWorkers, "Metrics total workers");
        AssertEqual(2, metrics.ActiveSessions, "Metrics active sessions");
        AssertEqual(42.5, metrics.TotalThroughputTokensPerSec, "Metrics throughput");

        await client.DrainNodeAsync("node-win-01").ConfigureAwait(false);
        await client.ResumeNodeAsync("node-linux-02").ConfigureAwait(false);

        AssertTrue(seen.Contains("GET /api/v1/cluster/topology"), "Topology path requested");
        AssertTrue(seen.Contains("GET /api/v1/cluster/links"), "Links path requested");
        AssertTrue(seen.Contains("GET /api/v1/cluster/metrics"), "Metrics path requested");
        AssertTrue(seen.Contains("POST /api/v1/nodes/node-win-01/drain"), "Drain path requested");
        AssertTrue(seen.Contains("POST /api/v1/nodes/node-linux-02/resume"), "Resume path requested");
        AssertEqual("topology-bearer", seenBearer, "Bearer token applied to topology calls");
    }

    private static void TestNoTokenizationClassesInNetworkAssembly()
    {
        var forbiddenTypeTerms = new[] { "tokenizer", "detokenizer", "chattemplate", "tokenize", "bpe" };
        var forbiddenMethodTerms = new[] { "tokenize", "detokenize", "formatchattemplate", "parsechattemplate" };

        var assembly = typeof(CoordinatorClient).Assembly;
        foreach (var type in assembly.GetTypes())
        {
            foreach (var term in forbiddenTypeTerms)
            {
                AssertFalse(
                    type.Name.Contains(term, StringComparison.OrdinalIgnoreCase),
                    $"ADR-013 violation: forbidden type '{type.FullName}' found in {assembly.GetName().Name}");
            }

            foreach (var method in type.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                foreach (var term in forbiddenMethodTerms)
                {
                    AssertFalse(
                        method.Name.Contains(term, StringComparison.OrdinalIgnoreCase),
                        $"ADR-013 violation: forbidden method '{type.Name}.{method.Name}' found in {assembly.GetName().Name}");
                }
            }
        }

        var reqProps = typeof(PromptSubmissionRequest).GetProperties().Select(p => p.Name).ToArray();
        AssertFalse(reqProps.Contains("TokenIds", StringComparer.OrdinalIgnoreCase), "PromptSubmissionRequest must not carry TokenIds");
        AssertFalse(reqProps.Contains("InitialPromptTokenIds", StringComparer.OrdinalIgnoreCase), "PromptSubmissionRequest must not carry InitialPromptTokenIds");
    }

    private static HttpResponseMessage JsonResponse<T>(HttpStatusCode status, T payload)
    {
        var json = JsonSerializer.Serialize(payload, GpumeshJson.Options);
        return new HttpResponseMessage(status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json")
        };
    }

    private static void AssertRoundTrip<T>(T value) where T : notnull
    {
        var json = JsonSerializer.Serialize(value, GpumeshJson.Options);
        var actual = JsonSerializer.Deserialize<T>(json, GpumeshJson.Options);
        AssertEqual(value, actual, $"JSON round-trip mismatch for {typeof(T).Name}: {json}");
    }

    private static void AssertRoundTrip<T>(T value, Func<T, T, bool> equals) where T : notnull
    {
        var json = JsonSerializer.Serialize(value, GpumeshJson.Options);
        var actual = JsonSerializer.Deserialize<T>(json, GpumeshJson.Options);
        AssertTrue(actual is not null && equals(value, actual), $"JSON round-trip mismatch for {typeof(T).Name}: {json}");
    }

    private static void AssertEqual<T>(T expected, T actual, string message)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"{message}. Expected: '{expected}', Actual: '{actual}'.");
        }
    }

    private static void AssertTrue(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private static void AssertFalse(bool condition, string message)
    {
        if (condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private static void AssertThrows<TException>(Action action, string label) where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"{label}: expected {typeof(TException).Name}, got {ex.GetType().Name}.");
        }

        throw new InvalidOperationException($"{label}: expected {typeof(TException).Name}, but no exception was thrown.");
    }

    private static async Task AssertThrowsAsync<TException>(Func<Task> action) where TException : Exception
    {
        try
        {
            await action().ConfigureAwait(false);
        }
        catch (TException)
        {
            return;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Expected {typeof(TException).Name}, got {ex.GetType().Name}.");
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}, but no exception was thrown.");
    }

    private sealed class StubHttpMessageHandler(Func<HttpRequestMessage, Task<HttpResponseMessage>> handler)
        : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
            => handler(request);
    }
}
