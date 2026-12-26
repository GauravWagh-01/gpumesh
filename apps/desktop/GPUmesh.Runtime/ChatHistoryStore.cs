using System.Text.Json;

namespace GPUmesh.Runtime;

/// <summary>
/// A single persisted message in a desktop chat thread.
/// </summary>
public sealed record ChatMessageRecord(
    string Role,
    string Content,
    DateTimeOffset TimestampUtc,
    string? FinishReason = null);

/// <summary>
/// A persisted desktop chat thread with its ordered message history.
/// </summary>
public sealed record ChatThreadRecord(
    string ThreadId,
    string Title,
    string ModelId,
    DateTimeOffset CreatedAtUtc,
    DateTimeOffset UpdatedAtUtc,
    IReadOnlyList<ChatMessageRecord> Messages);

/// <summary>
/// Storage abstraction for desktop chat thread history.
/// </summary>
public interface IChatHistoryStore
{
    Task<IReadOnlyList<ChatThreadRecord>> ListThreadsAsync(CancellationToken ct = default);

    Task<ChatThreadRecord?> LoadThreadAsync(string threadId, CancellationToken ct = default);

    Task SaveThreadAsync(ChatThreadRecord thread, CancellationToken ct = default);

    Task<ChatThreadRecord?> RenameThreadAsync(string threadId, string newTitle, CancellationToken ct = default);

    Task DeleteThreadAsync(string threadId, CancellationToken ct = default);
}

/// <summary>
/// Atomic temp-write-then-replace JSON implementation of <see cref="IChatHistoryStore"/>,
/// storing one <c>&lt;threadId&gt;.json</c> file per thread in a directory.
/// </summary>
public sealed class JsonChatHistoryStore : IChatHistoryStore
{
    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true
    };

    private readonly string _directoryPath;

    public JsonChatHistoryStore(string directoryPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directoryPath);
        _directoryPath = Path.GetFullPath(directoryPath);
    }

    public string DirectoryPath => _directoryPath;

    public async Task<IReadOnlyList<ChatThreadRecord>> ListThreadsAsync(CancellationToken ct = default)
    {
        if (!Directory.Exists(_directoryPath))
        {
            return [];
        }

        var threads = new List<ChatThreadRecord>();
        foreach (var filePath in Directory.EnumerateFiles(_directoryPath, "*.json"))
        {
            ct.ThrowIfCancellationRequested();

            await using var stream = new FileStream(
                filePath,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                bufferSize: 4096,
                useAsync: true);

            var thread = await JsonSerializer.DeserializeAsync<ChatThreadRecord>(stream, SerializerOptions, ct)
                .ConfigureAwait(false);
            if (thread is not null)
            {
                threads.Add(thread);
            }
        }

        threads.Sort(static (a, b) => b.UpdatedAtUtc.CompareTo(a.UpdatedAtUtc));
        return threads;
    }

    public async Task<ChatThreadRecord?> LoadThreadAsync(string threadId, CancellationToken ct = default)
    {
        var filePath = ResolveThreadPath(threadId);
        if (!File.Exists(filePath))
        {
            return null;
        }

        await using var stream = new FileStream(
            filePath,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 4096,
            useAsync: true);

        return await JsonSerializer.DeserializeAsync<ChatThreadRecord>(stream, SerializerOptions, ct)
            .ConfigureAwait(false);
    }

    public async Task SaveThreadAsync(ChatThreadRecord thread, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(thread);

        var filePath = ResolveThreadPath(thread.ThreadId);
        Directory.CreateDirectory(_directoryPath);

        var fileName = Path.GetFileName(filePath);
        var tempPath = Path.Combine(_directoryPath, $"{fileName}.{Guid.NewGuid():N}.tmp");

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
                await JsonSerializer.SerializeAsync(stream, thread, SerializerOptions, ct)
                    .ConfigureAwait(false);
                await stream.FlushAsync(ct).ConfigureAwait(false);
            }

            File.Move(tempPath, filePath, overwrite: true);
        }
        catch
        {
            TryDeleteTempFile(tempPath);
            throw;
        }
    }

    public async Task<ChatThreadRecord?> RenameThreadAsync(string threadId, string newTitle, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(newTitle, nameof(newTitle));
        var normalizedTitle = newTitle.Replace('\r', ' ').Replace('\n', ' ').Trim();
        if (normalizedTitle.Length == 0)
        {
            throw new ArgumentException("Title must contain non-whitespace characters.", nameof(newTitle));
        }

        var thread = await LoadThreadAsync(threadId, ct).ConfigureAwait(false);
        if (thread is null)
        {
            return null;
        }

        var updated = thread with
        {
            Title = normalizedTitle,
            UpdatedAtUtc = DateTimeOffset.UtcNow
        };
        await SaveThreadAsync(updated, ct).ConfigureAwait(false);
        return updated;
    }

    public Task DeleteThreadAsync(string threadId, CancellationToken ct = default)
    {
        var filePath = ResolveThreadPath(threadId);
        ct.ThrowIfCancellationRequested();

        if (File.Exists(filePath))
        {
            File.Delete(filePath);
        }

        return Task.CompletedTask;
    }

    private string ResolveThreadPath(string threadId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(threadId, nameof(threadId));

        if (threadId is "." or ".." ||
            threadId.Contains('/') ||
            threadId.Contains('\\') ||
            threadId.Contains("..", StringComparison.Ordinal) ||
            threadId.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ||
            !string.Equals(Path.GetFileName(threadId), threadId, StringComparison.Ordinal))
        {
            throw new ArgumentException("ThreadId must be a valid single-segment identifier without path traversal.", nameof(threadId));
        }

        var candidate = Path.GetFullPath(Path.Combine(_directoryPath, $"{threadId}.json"));
        var baseWithSeparator = _directoryPath.EndsWith(Path.DirectorySeparatorChar)
            ? _directoryPath
            : _directoryPath + Path.DirectorySeparatorChar;

        if (!candidate.StartsWith(baseWithSeparator, StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("ThreadId resolves outside the history directory.", nameof(threadId));
        }

        return candidate;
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
