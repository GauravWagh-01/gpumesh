package com.gpumesh.tokenizer;

import com.gpumesh.model.DomainTypes.ChatMessage;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.StopConfig;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.ReentrantLock;

/**
 * {@link TokenizerService} backed by the native C++20 {@code gpumesh_tokenizer_sidecar}
 * process over newline-delimited UTF-8 JSON on stdin/stdout pipes.
 */
public final class SidecarTokenizerService implements TokenizerService {

    private static final int MAX_STDERR_CHARS = 8192;
    private static final String File_SEPARATOR = java.io.File.pathSeparator;

    private final Path executablePath;
    private final Path modelPath;
    private final Process process;
    private final BufferedWriter stdinWriter;
    private final BufferedReader stdoutReader;
    private final StringBuilder stderrBuffer = new StringBuilder();
    private final Thread stderrDrainThread;
    private final ReentrantLock ioLock = new ReentrantLock();
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public SidecarTokenizerService(Path executablePath, Path modelPath) throws IOException {
        this.executablePath = Objects.requireNonNull(executablePath, "executablePath must not be null");
        this.modelPath = Objects.requireNonNull(modelPath, "modelPath must not be null");

        if (!Files.isRegularFile(executablePath)) {
            throw new IOException("Tokenizer sidecar executable not found: " + executablePath);
        }
        if (!Files.isRegularFile(modelPath)) {
            throw new IOException("GGUF model file not found: " + modelPath);
        }

        ProcessBuilder pb = new ProcessBuilder(
                executablePath.toAbsolutePath().toString(),
                "--model",
                modelPath.toAbsolutePath().toString());
        pb.redirectErrorStream(false);
        // On Windows the sidecar needs the MinGW/MSYS2 runtime DLLs (libgomp, libstdc++).
        // Add the standard UCRT64 bin folder to PATH when it exists so the sidecar starts
        // even if the caller did not add it.
        String mingwBin = pb.environment().get("PATH");
        java.util.List<String> runtimeDirs = java.util.List.of(
                "C:\\msys64\\ucrt64\\bin",
                "C:\\msys64\\mingw64\\bin");
        StringBuilder pathBuilder = new StringBuilder();
        for (String dir : runtimeDirs) {
            if (Files.isDirectory(Path.of(dir))) {
                pathBuilder.append(dir).append(File_SEPARATOR);
            }
        }
        if (pathBuilder.length() > 0) {
            pathBuilder.append(mingwBin == null ? "" : mingwBin);
            pb.environment().put("PATH", pathBuilder.toString());
        }
        this.process = pb.start();
        this.stdinWriter = new BufferedWriter(
                new OutputStreamWriter(process.getOutputStream(), StandardCharsets.UTF_8));
        this.stdoutReader = new BufferedReader(
                new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));

        this.stderrDrainThread = Thread.ofVirtual()
                .name("gpumesh-tokenizer-stderr")
                .start(this::drainStderr);

        try {
            ping();
        } catch (RuntimeException | IOException ex) {
            close();
            if (ex instanceof IOException ioEx) {
                throw ioEx;
            }
            throw new IOException("Failed to initialize tokenizer sidecar: " + ex.getMessage(), ex);
        }
    }

    public Path executablePath() {
        return executablePath;
    }

    public Path modelPath() {
        return modelPath;
    }

    @Override
    public boolean isNativeSidecar() {
        return true;
    }

    /** Verifies liveness of the sidecar process via {@code {"op":"ping"}}. */
    public void ping() throws IOException {
        Map<String, Object> resp = sendRequest("{\"op\":\"ping\"}");
        requireOk(resp, "ping");
    }

    @Override
    public int[] tokenizePrompt(String modelId, String rawPrompt) {
        return tokenizePrompt(modelId, rawPrompt, null, null);
    }

    @Override
    public int[] tokenizePrompt(
            String modelId,
            String rawPrompt,
            SamplingConfig sampling,
            StopConfig stop) {
        return tokenizePrompt(modelId, rawPrompt, sampling, stop, List.of());
    }

    @Override
    public int[] tokenizePrompt(
            String modelId,
            String rawPrompt,
            SamplingConfig sampling,
            StopConfig stop,
            List<ChatMessage> messages) {
        Objects.requireNonNull(modelId, "modelId must not be null");
        Objects.requireNonNull(rawPrompt, "rawPrompt must not be null");

        String systemGuidance = buildSystemGuidance(sampling, stop);
        List<ChatMessage> trimmedMessages = trimConversationMessages(messages);

        ioLock.lock();
        try {
            ensureOpen();
            String formatted = applyChatTemplateLocked(rawPrompt, systemGuidance, trimmedMessages);
            if (formatted == null) {
                return tokenizeLocked(rawPrompt, true, false);
            }
            // Add BOS, then parse the template's special turn-header tokens.
            return tokenizeLocked(formatted, true, true);
        } catch (IOException ex) {
            throw new IllegalStateException("Tokenizer sidecar tokenize I/O failure: " + ex.getMessage(), ex);
        } finally {
            ioLock.unlock();
        }
    }

    private static List<ChatMessage> trimConversationMessages(List<ChatMessage> messages) {
        if (messages == null || messages.isEmpty()) {
            return List.of();
        }
        int maxMessages = 40;
        int maxChars = 16_000;
        int totalChars = 0;
        int start = messages.size();
        for (int i = messages.size() - 1; i >= 0 && (messages.size() - i) <= maxMessages; i--) {
            ChatMessage m = messages.get(i);
            if (m == null || m.content() == null || m.content().isEmpty()) {
                continue;
            }
            int nextChars = totalChars + m.content().length();
            if (start < messages.size() && nextChars > maxChars) {
                break;
            }
            totalChars = nextChars;
            start = i;
        }
        if (start >= messages.size()) {
            return List.of();
        }
        List<ChatMessage> kept = new ArrayList<>();
        for (int i = start; i < messages.size(); i++) {
            ChatMessage m = messages.get(i);
            if (m != null && m.content() != null && !m.content().isEmpty()) {
                kept.add(m);
            }
        }
        return kept;
    }

    /** Builds concise Coordinator-owned style & length instructions from SamplingConfig and StopConfig. */
    private static String buildSystemGuidance(SamplingConfig sampling, StopConfig stop) {
        if (sampling == null && stop == null) {
            return null;
        }
        StringBuilder sb = new StringBuilder();
        if (sampling != null) {
            if (sampling.greedy() || sampling.temperature() <= 0.35f) {
                sb.append("Be precise and factual.");
            } else if (sampling.temperature() >= 0.95f) {
                sb.append("Be creative and vivid.");
            } else {
                sb.append("Be clear and helpful.");
            }
        }
        if (stop != null) {
            if (sb.length() > 0) {
                sb.append(' ');
            }
            int maxTokens = stop.maxTokens();
            if (maxTokens <= 96) {
                sb.append("Reply in 1-3 short sentences.");
            } else if (maxTokens >= 1024) {
                sb.append("Give a detailed, structured answer.");
            } else {
                sb.append("Keep it concise (one paragraph).");
            }
        }
        return sb.toString();
    }

    /** Renders conversation messages (and optional system guidance) with the model chat template, or null if unsupported/absent. */
    private String applyChatTemplateLocked(
            String rawPrompt,
            String systemGuidance,
            List<ChatMessage> messages) throws IOException {
        StringBuilder req = new StringBuilder(rawPrompt.length() + 128);
        req.append("{\"op\":\"chat\",\"text\":");
        appendJsonString(req, rawPrompt);
        if (systemGuidance != null && !systemGuidance.isBlank()) {
            req.append(",\"system\":");
            appendJsonString(req, systemGuidance);
        }
        if (messages != null && !messages.isEmpty()) {
            req.append(",\"messages\":[");
            for (int i = 0; i < messages.size(); i++) {
                if (i > 0) {
                    req.append(',');
                }
                ChatMessage msg = messages.get(i);
                req.append("{\"role\":");
                appendJsonString(req, msg.role());
                req.append(",\"content\":");
                appendJsonString(req, msg.content());
                req.append('}');
            }
            req.append(']');
        }
        req.append('}');
        Map<String, Object> resp = sendRequestLocked(req.toString());
        Object ok = resp.get("ok");
        if (!Boolean.TRUE.equals(ok)) {
            return null;
        }
        Object textObj = resp.get("text");
        return textObj instanceof String text ? text : null;
    }

    @Override
    public int[] tokenize(String modelId, String rawPrompt, boolean addSpecial) {
        Objects.requireNonNull(modelId, "modelId must not be null");
        Objects.requireNonNull(rawPrompt, "rawPrompt must not be null");
        ioLock.lock();
        try {
            ensureOpen();
            return tokenizeLocked(rawPrompt, addSpecial, false);
        } catch (IOException ex) {
            throw new IllegalStateException("Tokenizer sidecar tokenize I/O failure: " + ex.getMessage(), ex);
        } finally {
            ioLock.unlock();
        }
    }

    private int[] tokenizeLocked(String textToTokenize, boolean addSpecial, boolean parseSpecial) throws IOException {
        StringBuilder req = new StringBuilder(textToTokenize.length() + 80);
        req.append("{\"op\":\"tokenize\",\"text\":");
        appendJsonString(req, textToTokenize);
        req.append(",\"add_special\":").append(addSpecial);
        req.append(",\"parse_special\":").append(parseSpecial).append('}');

        Map<String, Object> resp = sendRequestLocked(req.toString());
        requireOk(resp, "tokenize");
        Object tokensObj = resp.get("tokens");
        if (!(tokensObj instanceof List<?> list)) {
            throw new IllegalStateException("Sidecar tokenize response missing 'tokens' array");
        }
        int[] tokens = new int[list.size()];
        for (int i = 0; i < list.size(); i++) {
            Object elem = list.get(i);
            if (!(elem instanceof Long lv)) {
                throw new IllegalStateException("Sidecar returned non-integer token at index " + i);
            }
            if (lv < Integer.MIN_VALUE || lv > Integer.MAX_VALUE) {
                throw new IllegalStateException("Sidecar returned out-of-range int32 token: " + lv);
            }
            tokens[i] = lv.intValue();
        }
        return tokens;
    }

    @Override
    public String detokenize(String modelId, int[] tokenIds) {
        Objects.requireNonNull(modelId, "modelId must not be null");
        Objects.requireNonNull(tokenIds, "tokenIds must not be null");
        if (tokenIds.length == 0) {
            return "";
        }

        StringBuilder req = new StringBuilder(tokenIds.length * 8 + 40);
        req.append("{\"op\":\"detokenize\",\"tokens\":[");
        for (int i = 0; i < tokenIds.length; i++) {
            if (i > 0) {
                req.append(',');
            }
            req.append(tokenIds[i]);
        }
        req.append("]}");

        try {
            Map<String, Object> resp = sendRequest(req.toString());
            requireOk(resp, "detokenize");
            Object textObj = resp.get("text");
            if (!(textObj instanceof String text)) {
                throw new IllegalStateException("Sidecar detokenize response missing 'text' string");
            }
            return text;
        } catch (IOException ex) {
            throw new IllegalStateException("Tokenizer sidecar detokenize I/O failure: " + ex.getMessage(), ex);
        }
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        boolean locked = false;
        try {
            locked = ioLock.tryLock(2, TimeUnit.SECONDS);
            if (locked) {
                try {
                    stdinWriter.close();
                } catch (IOException ignored) {
                    // Best-effort close to signal EOF to sidecar.
                }
                if (!process.waitFor(2, TimeUnit.SECONDS)) {
                    process.destroyForcibly();
                    process.waitFor(2, TimeUnit.SECONDS);
                }
                try {
                    stdoutReader.close();
                } catch (IOException ignored) {
                    // Best-effort cleanup.
                }
            } else {
                // An in-flight request appears stuck in I/O; terminate the child to unblock it.
                process.destroyForcibly();
                process.waitFor(2, TimeUnit.SECONDS);
                locked = ioLock.tryLock(2, TimeUnit.SECONDS);
                if (locked) {
                    try {
                        stdinWriter.close();
                    } catch (IOException ignored) {
                        // Best-effort cleanup.
                    }
                    try {
                        stdoutReader.close();
                    } catch (IOException ignored) {
                        // Best-effort cleanup.
                    }
                }
            }
            stderrDrainThread.join(TimeUnit.SECONDS.toMillis(1));
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            process.destroyForcibly();
        } finally {
            if (locked) {
                ioLock.unlock();
            }
        }
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("Tokenizer sidecar is closed");
        }
    }

    private Map<String, Object> sendRequest(String jsonLine) throws IOException {
        ioLock.lock();
        try {
            ensureOpen();
            return sendRequestLocked(jsonLine);
        } finally {
            ioLock.unlock();
        }
    }

    private Map<String, Object> sendRequestLocked(String jsonLine) throws IOException {
        stdinWriter.write(jsonLine);
        stdinWriter.write('\n');
        stdinWriter.flush();

        String responseLine = stdoutReader.readLine();
        if (responseLine == null) {
            String stderrSnapshot = snapshotStderr();
            String exitDetail = process.isAlive() ? "still alive" : ("exitCode=" + process.exitValue());
            throw new IOException("Tokenizer sidecar closed stdout unexpectedly (" + exitDetail + ")"
                    + (stderrSnapshot.isEmpty() ? "" : ": " + stderrSnapshot));
        }

        Object parsed = new JsonParser(responseLine).parse();
        if (!(parsed instanceof Map<?, ?> rawMap)) {
            throw new IOException("Tokenizer sidecar returned non-object JSON: " + responseLine);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        for (Map.Entry<?, ?> entry : rawMap.entrySet()) {
            result.put(String.valueOf(entry.getKey()), entry.getValue());
        }
        return result;
    }

    private static void requireOk(Map<String, Object> resp, String op) {
        Object ok = resp.get("ok");
        if (!Boolean.TRUE.equals(ok)) {
            Object err = resp.get("error");
            throw new IllegalStateException("Sidecar '" + op + "' failed: " + (err == null ? "unknown error" : err));
        }
    }

    private void drainStderr() {
        try (BufferedReader errReader = new BufferedReader(
                new InputStreamReader(process.getErrorStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = errReader.readLine()) != null) {
                synchronized (stderrBuffer) {
                    if (stderrBuffer.length() < MAX_STDERR_CHARS) {
                        if (!stderrBuffer.isEmpty()) {
                            stderrBuffer.append('\n');
                        }
                        int remaining = MAX_STDERR_CHARS - stderrBuffer.length();
                        stderrBuffer.append(line, 0, Math.min(line.length(), remaining));
                    }
                }
            }
        } catch (IOException ignored) {
            // Stream closed during shutdown.
        }
    }

    private String snapshotStderr() {
        synchronized (stderrBuffer) {
            return stderrBuffer.toString().trim();
        }
    }

    private static void appendJsonString(StringBuilder sb, String value) {
        sb.append('"');
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format(java.util.Locale.ROOT, "\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
    }

    // -----------------------------------------------------------------------
    // Minimal RFC 8259 JSON parser (zero external dependencies)
    // -----------------------------------------------------------------------

    private static final class JsonParser {
        private static final int MAX_DEPTH = 32;
        private final String input;
        private int pos = 0;

        JsonParser(String input) {
            this.input = input;
        }

        Object parse() {
            skipWhitespace();
            Object val = parseValue(0);
            skipWhitespace();
            if (pos != input.length()) {
                throw new IllegalStateException("Unexpected trailing JSON characters at index " + pos);
            }
            return val;
        }

        private Object parseValue(int depth) {
            if (depth > MAX_DEPTH) {
                throw new IllegalStateException("JSON nesting exceeds max depth");
            }
            skipWhitespace();
            if (pos >= input.length()) {
                throw new IllegalStateException("Unexpected end of JSON");
            }
            char c = input.charAt(pos);
            return switch (c) {
                case '{' -> parseObject(depth + 1);
                case '[' -> parseArray(depth + 1);
                case '"' -> parseString();
                case 't' -> parseLiteral("true", Boolean.TRUE);
                case 'f' -> parseLiteral("false", Boolean.FALSE);
                case 'n' -> parseLiteral("null", null);
                default -> {
                    if (c == '-' || (c >= '0' && c <= '9')) {
                        yield parseLong();
                    }
                    throw new IllegalStateException("Unexpected character '" + c + "' at index " + pos);
                }
            };
        }

        private Map<String, Object> parseObject(int depth) {
            expect('{');
            Map<String, Object> map = new LinkedHashMap<>();
            skipWhitespace();
            if (peek('}')) {
                pos++;
                return map;
            }
            while (true) {
                skipWhitespace();
                if (!peek('"')) {
                    throw new IllegalStateException("Expected string key at index " + pos);
                }
                String key = parseString();
                skipWhitespace();
                expect(':');
                Object val = parseValue(depth);
                map.put(key, val);
                skipWhitespace();
                if (peek('}')) {
                    pos++;
                    return map;
                }
                expect(',');
            }
        }

        private List<Object> parseArray(int depth) {
            expect('[');
            List<Object> list = new ArrayList<>();
            skipWhitespace();
            if (peek(']')) {
                pos++;
                return list;
            }
            while (true) {
                list.add(parseValue(depth));
                skipWhitespace();
                if (peek(']')) {
                    pos++;
                    return list;
                }
                expect(',');
            }
        }

        private String parseString() {
            expect('"');
            StringBuilder sb = new StringBuilder();
            while (pos < input.length()) {
                char c = input.charAt(pos++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c < 0x20) {
                    throw new IllegalStateException("Unescaped control character in JSON string");
                }
                if (c == '\\') {
                    if (pos >= input.length()) {
                        throw new IllegalStateException("Unterminated JSON escape");
                    }
                    char esc = input.charAt(pos++);
                    switch (esc) {
                        case '"' -> sb.append('"');
                        case '\\' -> sb.append('\\');
                        case '/' -> sb.append('/');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'n' -> sb.append('\n');
                        case 'r' -> sb.append('\r');
                        case 't' -> sb.append('\t');
                        case 'u' -> sb.append(parseUnicodeEscape());
                        default -> throw new IllegalStateException("Invalid JSON escape '\\" + esc + "'");
                    }
                } else {
                    sb.append(c);
                }
            }
            throw new IllegalStateException("Unterminated JSON string");
        }

        private char parseUnicodeEscape() {
            if (pos + 4 > input.length()) {
                throw new IllegalStateException("Truncated \\u escape at index " + pos);
            }
            int code = 0;
            for (int i = 0; i < 4; i++) {
                int digit = Character.digit(input.charAt(pos + i), 16);
                if (digit < 0) {
                    throw new IllegalStateException("Invalid hex digit in \\u escape");
                }
                code = (code << 4) | digit;
            }
            pos += 4;
            return (char) code;
        }

        private Long parseLong() {
            int start = pos;
            if (peek('-')) {
                pos++;
            }
            if (pos >= input.length()) {
                throw new IllegalStateException("Invalid number at index " + start);
            }
            if (peek('0')) {
                pos++;
            } else if (isDigit(input.charAt(pos))) {
                while (pos < input.length() && isDigit(input.charAt(pos))) {
                    pos++;
                }
            } else {
                throw new IllegalStateException("Invalid number at index " + start);
            }
            return Long.parseLong(input.substring(start, pos));
        }

        private Object parseLiteral(String literal, Object value) {
            if (!input.startsWith(literal, pos)) {
                throw new IllegalStateException("Expected '" + literal + "' at index " + pos);
            }
            pos += literal.length();
            return value;
        }

        private void skipWhitespace() {
            while (pos < input.length()) {
                char c = input.charAt(pos);
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    pos++;
                } else {
                    break;
                }
            }
        }

        private boolean peek(char expected) {
            return pos < input.length() && input.charAt(pos) == expected;
        }

        private void expect(char expected) {
            if (pos >= input.length() || input.charAt(pos) != expected) {
                throw new IllegalStateException("Expected '" + expected + "' at index " + pos);
            }
            pos++;
        }

        private static boolean isDigit(char c) {
            return c >= '0' && c <= '9';
        }
    }
}
