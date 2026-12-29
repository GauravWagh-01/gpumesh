package com.gpumesh.tokenizer;

import com.gpumesh.model.DomainTypes.ChatMessage;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.StopConfig;

import java.util.List;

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
     * Converts a raw user prompt into prompt token IDs using {@code sampling} and {@code stop}
     * hints when building the Coordinator-owned chat template.
     */
    default int[] tokenizePrompt(
            String modelId,
            String rawPrompt,
            SamplingConfig sampling,
            StopConfig stop) {
        return tokenizePrompt(modelId, rawPrompt);
    }

    /**
     * Converts a multi-turn conversation (plus {@code sampling} and {@code stop} hints)
     * into prompt token IDs using the Coordinator-owned chat template.
     */
    default int[] tokenizePrompt(
            String modelId,
            String rawPrompt,
            SamplingConfig sampling,
            StopConfig stop,
            List<ChatMessage> messages) {
        return tokenizePrompt(modelId, rawPrompt, sampling, stop);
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
