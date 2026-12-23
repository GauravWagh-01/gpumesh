package com.gpumesh.tokenizer;

/**
 * Coordinator-side tokenization and UTF-8 detokenization service (ADR-013, ADR-021, ADR-022).
 */
public interface TokenizerService extends AutoCloseable {

    /**
     * Tokenizes a raw UTF-8 prompt into signed 32-bit token IDs matching llama.cpp's {@code llama_token}.
     */
    int[] tokenize(String modelId, String rawPrompt, boolean addSpecial);

    /**
     * Converts a raw user prompt into prompt token IDs. Implementations that have a
     * model chat template render it first (Coordinator owns chat templates, ADR-013).
     */
    default int[] tokenizePrompt(String modelId, String rawPrompt) {
        return tokenize(modelId, rawPrompt, true);
    }

    /**
     * Detokenizes one or more signed 32-bit token IDs into UTF-8 text.
     */
    String detokenize(String modelId, int[] tokenIds);

    /**
     * Convenience helper for detokenizing a single generated token ID into a UTF-8 chunk.
     */
    default String detokenizeSingle(String modelId, int tokenId) {
        return detokenize(modelId, new int[]{tokenId});
    }

    /**
     * Returns {@code true} when backed by the native C++ {@code llama.cpp} tokenization sidecar.
     */
    default boolean isNativeSidecar() {
        return false;
    }

    @Override
    default void close() {
    }
}
