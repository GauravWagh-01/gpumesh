package com.gpumesh.security;

import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.Objects;

/**
 * Pure JDK 25 security helpers for GPUmesh control-plane authentication
 * and HMAC-SHA256 manifest signing/verification.
 */
public final class ControlPlaneAuth {

    public static final String HMAC_ALGORITHM = "HmacSHA256";
    private static final String BEARER_PREFIX = "bearer ";
    private static final HexFormat LOWER_HEX = HexFormat.of();

    /**
     * Optional control-plane authentication configuration.
     * Nullable or blank fields disable that specific check.
     */
    public record AuthConfig(String bearerToken, String manifestHmacKey) {

        /** Empty configuration with bearer auth and manifest signing disabled. */
        public static AuthConfig disabled() {
            return new AuthConfig(null, null);
        }

        public boolean isBearerAuthEnabled() {
            return bearerToken != null && !bearerToken.isBlank();
        }

        public boolean isManifestSigningEnabled() {
            return manifestHmacKey != null && !manifestHmacKey.isBlank();
        }
    }

    private ControlPlaneAuth() {
    }

    /** Computes lowercase hex HMAC-SHA256 for the given key and payload. */
    public static String hmacSha256Hex(byte[] key, byte[] payload) {
        Objects.requireNonNull(key, "key must not be null");
        Objects.requireNonNull(payload, "payload must not be null");
        if (key.length == 0) {
            throw new IllegalArgumentException("key must not be empty");
        }
        try {
            Mac mac = Mac.getInstance(HMAC_ALGORITHM);
            mac.init(new SecretKeySpec(key, HMAC_ALGORITHM));
            byte[] digest = mac.doFinal(payload);
            return LOWER_HEX.formatHex(digest);
        } catch (GeneralSecurityException ex) {
            throw new IllegalStateException("Failed to compute HMAC-SHA256", ex);
        }
    }

    /** Signs raw manifest bytes and returns lowercase hex HMAC-SHA256. */
    public static String signManifest(byte[] key, byte[] manifestBytes) {
        return hmacSha256Hex(key, manifestBytes);
    }

    /** Verifies manifest bytes against an expected hex HMAC-SHA256 in constant time. */
    public static boolean verifyManifest(byte[] key, byte[] manifestBytes, String expectedHex) {
        if (key == null || key.length == 0 || manifestBytes == null || expectedHex == null || expectedHex.isBlank()) {
            return false;
        }
        String computed = hmacSha256Hex(key, manifestBytes);
        return constantTimeEquals(computed, expectedHex.trim().toLowerCase(java.util.Locale.ROOT));
    }

    /**
     * Extracts the token from an HTTP {@code Authorization} header using a
     * case-insensitive {@code "Bearer "} prefix. Returns {@code null} when
     * missing, malformed, or blank.
     */
    public static String extractBearerToken(String authorizationHeader) {
        if (authorizationHeader == null) {
            return null;
        }
        if (authorizationHeader.length() <= BEARER_PREFIX.length()) {
            return null;
        }
        String prefix = authorizationHeader.substring(0, BEARER_PREFIX.length());
        if (!prefix.equalsIgnoreCase(BEARER_PREFIX)) {
            return null;
        }
        String token = authorizationHeader.substring(BEARER_PREFIX.length()).trim();
        return token.isEmpty() ? null : token;
    }

    /** Compares two strings in constant time over their UTF-8 byte representations. */
    public static boolean constantTimeEquals(String a, String b) {
        if (a == null || b == null) {
            return false;
        }
        return MessageDigest.isEqual(
                a.getBytes(StandardCharsets.UTF_8),
                b.getBytes(StandardCharsets.UTF_8));
    }
}
