using System.Text.Json;

namespace GPUmesh.Runtime;

/// <summary>
/// Persisted desktop client settings.
/// </summary>
public sealed record DesktopSettings(
    string CoordinatorBaseUrl,
    string DefaultModelId,
    int DefaultMaxTokens,
    float DefaultTemperature,
    string LocalCacheDirectory)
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
            : localCacheDirectory);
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

        return loaded ?? _defaults;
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
