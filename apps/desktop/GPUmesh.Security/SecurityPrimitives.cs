using System.Security.Cryptography;
using System.Text;

namespace GPUmesh.Security;

/// <summary>
/// SHA-256 artifact integrity helpers with constant-time digest verification.
/// </summary>
public static class ArtifactIntegrity
{
    internal const int Sha256ByteLength = 32;

    public static string ComputeSha256Hex(ReadOnlySpan<byte> data)
    {
        Span<byte> hash = stackalloc byte[Sha256ByteLength];
        SHA256.HashData(data, hash);
        return Convert.ToHexStringLower(hash);
    }

    public static bool VerifySha256Hex(ReadOnlySpan<byte> data, string expectedHex)
    {
        if (string.IsNullOrEmpty(expectedHex))
        {
            return false;
        }

        Span<byte> expected = stackalloc byte[Sha256ByteLength];
        if (!TryDecodeHex(expectedHex, expected))
        {
            return false;
        }

        Span<byte> actual = stackalloc byte[Sha256ByteLength];
        SHA256.HashData(data, actual);
        return CryptographicOperations.FixedTimeEquals(actual, expected);
    }

    internal static bool TryDecodeHex(ReadOnlySpan<char> hex, Span<byte> destination)
    {
        if (hex.Length != destination.Length * 2)
        {
            return false;
        }

        for (var i = 0; i < destination.Length; i++)
        {
            var hi = HexDigitValue(hex[i * 2]);
            var lo = HexDigitValue(hex[(i * 2) + 1]);
            if (hi < 0 || lo < 0)
            {
                return false;
            }

            destination[i] = (byte)((hi << 4) | lo);
        }

        return true;
    }

    private static int HexDigitValue(char c) => c switch
    {
        >= '0' and <= '9' => c - '0',
        >= 'a' and <= 'f' => c - 'a' + 10,
        >= 'A' and <= 'F' => c - 'A' + 10,
        _ => -1
    };
}

/// <summary>
/// Contract for signing and verifying authenticated shard/model manifests (GPUmesh v1.2-frozen Section 13).
/// </summary>
public interface IManifestVerifier
{
    string SignManifest(ReadOnlySpan<byte> manifestBytes);

    bool VerifyManifest(ReadOnlySpan<byte> manifestBytes, string signatureHex);
}

/// <summary>
/// HMAC-SHA256 implementation of <see cref="IManifestVerifier"/> using constant-time verification.
/// </summary>
public sealed class HmacManifestVerifier : IManifestVerifier
{
    private readonly byte[] _key;

    public HmacManifestVerifier(ReadOnlySpan<byte> secretKey)
    {
        if (secretKey.IsEmpty)
        {
            throw new ArgumentException("Secret key must not be empty.", nameof(secretKey));
        }

        _key = secretKey.ToArray();
    }

    public string SignManifest(ReadOnlySpan<byte> manifestBytes)
    {
        Span<byte> mac = stackalloc byte[ArtifactIntegrity.Sha256ByteLength];
        HMACSHA256.HashData(_key, manifestBytes, mac);
        return Convert.ToHexStringLower(mac);
    }

    public bool VerifyManifest(ReadOnlySpan<byte> manifestBytes, string signatureHex)
    {
        if (string.IsNullOrEmpty(signatureHex))
        {
            return false;
        }

        Span<byte> expected = stackalloc byte[ArtifactIntegrity.Sha256ByteLength];
        if (!ArtifactIntegrity.TryDecodeHex(signatureHex, expected))
        {
            return false;
        }

        Span<byte> actual = stackalloc byte[ArtifactIntegrity.Sha256ByteLength];
        HMACSHA256.HashData(_key, manifestBytes, actual);
        return CryptographicOperations.FixedTimeEquals(actual, expected);
    }
}

/// <summary>
/// CSPRNG bearer token generation and constant-time comparison for worker authentication.
/// </summary>
public static class WorkerTokenAuth
{
    public const int TokenByteLength = 32;

    public static string GenerateBearerToken()
    {
        Span<byte> tokenBytes = stackalloc byte[TokenByteLength];
        RandomNumberGenerator.Fill(tokenBytes);
        return Convert.ToHexStringLower(tokenBytes);
    }

    public static bool VerifyBearerToken(string? providedToken, string? expectedToken)
    {
        if (string.IsNullOrEmpty(providedToken) || string.IsNullOrEmpty(expectedToken))
        {
            return false;
        }

        var providedBytes = Encoding.UTF8.GetBytes(providedToken);
        var expectedBytes = Encoding.UTF8.GetBytes(expectedToken);
        return CryptographicOperations.FixedTimeEquals(providedBytes, expectedBytes);
    }
}
