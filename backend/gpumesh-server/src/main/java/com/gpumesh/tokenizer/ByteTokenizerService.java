package com.gpumesh.tokenizer;

import java.nio.charset.StandardCharsets;
import java.util.Objects;

/**
 * Minimal fallback {@link TokenizerService} that maps UTF-8 bytes to token IDs.
 *
 * <p>Used only for local mock-pipeline runs when the native llama.cpp tokenizer
 * sidecar is not available. Real inference uses {@link SidecarTokenizerService}.</p>
 */
public final class ByteTokenizerService implements TokenizerService {

    @Override
    public boolean isNativeSidecar() {
        return false;
    }

    @Override
    public int[] tokenize(String modelId, String rawPrompt, boolean addSpecial) {
        Objects.requireNonNull(modelId, "modelId must not be null");
        Objects.requireNonNull(rawPrompt, "rawPrompt must not be null");
        byte[] bytes = rawPrompt.getBytes(StandardCharsets.UTF_8);
        int[] tokens = new int[bytes.length];
        for (int i = 0; i < bytes.length; i++) {
            tokens[i] = Byte.toUnsignedInt(bytes[i]);
        }
        return tokens;
    }

    @Override
    public String detokenize(String modelId, int[] tokenIds) {
        Objects.requireNonNull(modelId, "modelId must not be null");
        Objects.requireNonNull(tokenIds, "tokenIds must not be null");
        byte[] bytes = new byte[tokenIds.length];
        for (int i = 0; i < tokenIds.length; i++) {
            bytes[i] = (byte) (tokenIds[i] & 0xFF);
        }
        return new String(bytes, StandardCharsets.UTF_8);
    }

    @Override
    public void close() {
        // No resources to release.
    }
}
