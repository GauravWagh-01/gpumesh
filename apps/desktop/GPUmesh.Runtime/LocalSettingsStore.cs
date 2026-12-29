using System.Text.Json;

namespace GPUmesh.Runtime;

/// <summary>
/// Persisted desktop client settings, including static defaults and runtime options needed to run GPUmesh.
/// </summary>
public sealed record DesktopSettings(
    string CoordinatorBaseUrl,
    string DefaultModelId,
    int DefaultMaxTokens,
    float DefaultTemperature,
    string LocalCacheDirectory,
    float DefaultTopP = 0.9f,
    int DefaultTopK = 40,
    string DefaultStopSequences = "",
    string BearerToken = "",
    string WorkerId = "",
    int WorkerP2pPort = 5000,
    int WorkerMaxConcurrentSessions = 2,
    bool AutoStartWorkerAgent = false,
    bool AutoStartTelemetry = false,
    string PreferredGpuBackend = "auto",
    int PreferredMainGpu = -1,
    int PreferredGpuLayers = -1)
{
    public static DesktopSettings CreateDefault(string? localCacheDirectory = null) => new(
        CoordinatorBaseUrl: "http://127.0.0.1:8080",
        DefaultModelId: "default",
        DefaultMaxTokens: 512,
        DefaultTemperature: 0.7f,
        LocalCacheDirectory: string.IsNullOrWhiteSpace(localCacheDirectory)
            ? Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "GPUmesh",
                "cache")
            : localCacheDirectory,
        DefaultTopP: 0.9f,
        DefaultTopK: 40,
        DefaultStopSequences: string.Empty,
        BearerToken: string.Empty,
        WorkerId: string.Empty,
        WorkerP2pPort: 5000,
        WorkerMaxConcurrentSessions: 2,
        AutoStartWorkerAgent: false,
        AutoStartTelemetry: false,
        PreferredGpuBackend: "auto",
        PreferredMainGpu: -1,
        PreferredGpuLayers: -1);

    /// <summary>
    /// Fills safe defaults for omitted fields when loading older <c>settings.json</c> files.
    /// </summary>
    public DesktopSettings Normalize()
    {
        var fallback = CreateDefault();
        return this with
        {
            CoordinatorBaseUrl = string.IsNullOrWhiteSpace(CoordinatorBaseUrl) ? fallback.CoordinatorBaseUrl : CoordinatorBaseUrl.Trim(),
            DefaultModelId = string.IsNullOrWhiteSpace(DefaultModelId) ? fallback.DefaultModelId : DefaultModelId.Trim(),
            DefaultMaxTokens = DefaultMaxTokens > 0 ? DefaultMaxTokens : fallback.DefaultMaxTokens,
            DefaultTemperature = float.IsFinite(DefaultTemperature) && DefaultTemperature >= 0f ? DefaultTemperature : fallback.DefaultTemperature,
            LocalCacheDirectory = string.IsNullOrWhiteSpace(LocalCacheDirectory) ? fallback.LocalCacheDirectory : LocalCacheDirectory.Trim(),
            DefaultTopP = float.IsFinite(DefaultTopP) && DefaultTopP > 0f && DefaultTopP <= 1f ? DefaultTopP : fallback.DefaultTopP,
            DefaultTopK = DefaultTopK >= 0 ? DefaultTopK : fallback.DefaultTopK,
            DefaultStopSequences = DefaultStopSequences ?? string.Empty,
            BearerToken = BearerToken ?? string.Empty,
            WorkerId = WorkerId is null ? fallback.WorkerId : WorkerId.Trim(),
            WorkerP2pPort = WorkerP2pPort is >= 1 and <= 65535 ? WorkerP2pPort : fallback.WorkerP2pPort,
            WorkerMaxConcurrentSessions = WorkerMaxConcurrentSessions > 0 ? WorkerMaxConcurrentSessions : fallback.WorkerMaxConcurrentSessions,
            PreferredGpuBackend = string.IsNullOrWhiteSpace(PreferredGpuBackend)
                ? "auto"
                : PreferredGpuBackend.Trim().ToLowerInvariant() switch
                {
                    "auto" or "cpu" or "cuda" or "vulkan" => PreferredGpuBackend.Trim().ToLowerInvariant(),
                    _ => "auto"
                },
            PreferredMainGpu = PreferredMainGpu >= -1 ? PreferredMainGpu : -1,
            PreferredGpuLayers = PreferredGpuLayers >= -1 ? PreferredGpuLayers : -1
        };
    }
}

/// <summary>
/// Storage abstraction for desktop settings so the local JSON store can later be replaced by SQLite.
/// </summary>
public interface ISettingsStore
{
    Task<DesktopSettings> LoadAsync(CancellationToken ct = default);

    Task SaveAsync(DesktopSettings settings, CancellationToken ct = default);
}

/// <summary>
/// Atomic temp-write-then-replace JSON implementation of <see cref="ISettingsStore"/>.
/// Intended as a lightweight BCL-only placeholder behind <see cref="ISettingsStore"/> for a future SQLite backend.
/// </summary>
public sealed class JsonFileSettingsStore : ISettingsStore
{
    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true
    };

    private readonly string _filePath;
    private readonly DesktopSettings _defaults;

    public JsonFileSettingsStore(string filePath, DesktopSettings? defaults = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(filePath);
        _filePath = Path.GetFullPath(filePath);
        _defaults = defaults ?? DesktopSettings.CreateDefault();
    }

    public string FilePath => _filePath;

    public async Task<DesktopSettings> LoadAsync(CancellationToken ct = default)
    {
        if (!File.Exists(_filePath))
        {
            return _defaults;
        }

        await using var stream = new FileStream(
            _filePath,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 4096,
            useAsync: true);

        var loaded = await JsonSerializer.DeserializeAsync<DesktopSettings>(stream, SerializerOptions, ct)
            .ConfigureAwait(false);

        return loaded is null ? _defaults : loaded.Normalize();
    }

    public async Task SaveAsync(DesktopSettings settings, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(settings);

        var directory = Path.GetDirectoryName(_filePath);
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        var fileName = Path.GetFileName(_filePath);
        var tempPath = Path.Combine(directory ?? ".", $"{fileName}.{Guid.NewGuid():N}.tmp");

        try
        {
            await using (var stream = new FileStream(
                tempPath,
                FileMode.CreateNew,
                FileAccess.Write,
                FileShare.None,
                bufferSize: 4096,
                useAsync: true))
            {
                await JsonSerializer.SerializeAsync(stream, settings, SerializerOptions, ct)
                    .ConfigureAwait(false);
                await stream.FlushAsync(ct).ConfigureAwait(false);
            }

            File.Move(tempPath, _filePath, overwrite: true);
        }
        catch
        {
            TryDeleteTempFile(tempPath);
            throw;
        }
    }

    private static void TryDeleteTempFile(string tempPath)
    {
        try
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
        catch (IOException)
        {
            // Best-effort cleanup of failed atomic write temp file.
        }
        catch (UnauthorizedAccessException)
        {
            // Best-effort cleanup of failed atomic write temp file.
        }
    }
}
