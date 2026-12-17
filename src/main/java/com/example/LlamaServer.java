package com.example;

import java.io.IOException;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.URI;
import java.net.URL;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;

/**
 * Keeps a llama-server.exe process alive so the model stays loaded in memory.
 *
 * Start once ({@link #start(String)}), then every translation is a single HTTP
 * request to the local server; llama-server reuses the prompt KV cache, so
 * repeated calls are much faster than restarting llama-completion.exe.
 * Call {@link #close()} to stop the server.
 */
public class LlamaServer implements AutoCloseable {

    private static final String DEFAULT_LLAMA_DIR = "C:/Root/llama";
    private static final String DEFAULT_MODEL = "C:/Users/xulih/Downloads/Hy-MT3-1.8B-Q4_K_M.gguf";

    private final String modelPath;
    private final String llamaDir;
    private final int port;
    private final int ctxSize;
    private final HttpClient client;
    private Process process;

    public LlamaServer(String modelPath) {
        this(modelPath, System.getProperty("llama.dir", DEFAULT_LLAMA_DIR));
    }

    public LlamaServer(String modelPath, String llamaDir) {
        this(modelPath, llamaDir, Integer.getInteger("llama.port", 18080), Integer.getInteger("llama.ctx", 4096));
    }

    public LlamaServer(String modelPath, String llamaDir, int port, int ctxSize) {
        this.modelPath = modelPath;
        this.llamaDir = llamaDir;
        this.port = port;
        this.ctxSize = ctxSize;
        this.client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    }

    /** Starts llama-server.exe if it is not running yet and waits until it is healthy. */
    public synchronized void start() throws IOException, InterruptedException {
        if (process != null && process.isAlive()) {
            return;
        }
        if (!Files.isRegularFile(Paths.get(modelPath))) {
            throw new IllegalStateException("model file not found: " + modelPath);
        }
        Path exe = Paths.get(llamaDir, "llama-server.exe");
        if (!Files.isRegularFile(exe)) {
            throw new IllegalStateException("llama-server.exe not found: " + exe);
        }
        int threads = Math.min(Runtime.getRuntime().availableProcessors(), 8);
        ProcessBuilder pb = new ProcessBuilder(
                exe.toString(),
                "-m", modelPath,
                "-c", String.valueOf(ctxSize),
                "-np", "1",
                "-ngl", "0",
                "-t", String.valueOf(threads),
                "--host", "127.0.0.1",
                "--port", String.valueOf(port),
                "--no-webui",
                "--log-disable");
        pb.directory(exe.getParent().toFile());
        pb.redirectErrorStream(true);
        pb.redirectOutput(ProcessBuilder.Redirect.DISCARD);
        process = pb.start();

        // Wait for the model to load.
        long deadline = System.currentTimeMillis() + 120_000;
        while (System.currentTimeMillis() < deadline) {
            if (!process.isAlive()) {
                throw new IllegalStateException("llama-server exited during startup (exit " + process.exitValue() + ")");
            }
            try {
                HttpURLConnection conn = (HttpURLConnection) new URL("http://127.0.0.1:" + port + "/health").openConnection();
                conn.setConnectTimeout(500);
                conn.setReadTimeout(1000);
                if (conn.getResponseCode() == 200) {
                    return;
                }
            } catch (IOException ignored) {
                // not up yet
            }
            Thread.sleep(250);
        }
        close();
        throw new IllegalStateException("llama-server did not become ready within 120 seconds");
    }

    public boolean isRunning() {
        return process != null && process.isAlive();
    }

    /**
     * Sends a chat completion request with the model's embedded chat template.
     * Returns the assistant message content.
     */
    public String chat(String userMessage, int maxTokens) throws IOException, InterruptedException {
        start();
        String body = "{\"messages\":[{\"role\":\"user\",\"content\":"
                + jsonString(userMessage) + "}],"
                + "\"n_predict\":" + maxTokens + ","
                + "\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20,\"repeat_penalty\":1.05}";
        HttpRequest req = HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + port + "/v1/chat/completions"))
                .timeout(Duration.ofMinutes(10))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                .build();
        HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        if (resp.statusCode() != 200) {
            throw new IllegalStateException("llama-server returned " + resp.statusCode() + ": " + resp.body());
        }
        return extractContent(resp.body());
    }

    @Override
    public synchronized void close() {
        if (process != null) {
            process.destroy();
            try {
                if (!process.waitFor(5, java.util.concurrent.TimeUnit.SECONDS)) {
                    process.destroyForcibly();
                }
            } catch (InterruptedException e) {
                process.destroyForcibly();
                Thread.currentThread().interrupt();
            }
            process = null;
        }
    }

    // ---- minimal JSON helpers (no external dependency) ----

    /** Extracts choices[0].message.content from an OpenAI-style JSON response. */
    static String extractContent(String json) {
        int c = json.indexOf("\"content\"");
        if (c < 0) {
            throw new IllegalStateException("no content in response: " + json);
        }
        int i = json.indexOf(':', c) + 1;
        while (i < json.length() && Character.isWhitespace(json.charAt(i))) {
            i++;
        }
        if (i >= json.length() || json.charAt(i) != '"') {
            throw new IllegalStateException("unexpected content field: " + json);
        }
        StringBuilder sb = new StringBuilder();
        i++;
        while (i < json.length()) {
            char ch = json.charAt(i++);
            if (ch == '"') {
                break;
            }
            if (ch == '\\' && i < json.length()) {
                char e = json.charAt(i++);
                switch (e) {
                    case 'n': sb.append('\n'); break;
                    case 'r': sb.append('\r'); break;
                    case 't': sb.append('\t'); break;
                    case 'b': sb.append('\b'); break;
                    case 'f': sb.append('\f'); break;
                    case 'u':
                        if (i + 4 > json.length()) throw new IllegalStateException("bad \\u escape");
                        sb.append((char) Integer.parseInt(json.substring(i, i + 4), 16));
                        i += 4;
                        break;
                    default: sb.append(e); // \" \\ \/
                }
            } else {
                sb.append(ch);
            }
        }
        return sb.toString();
    }

    static String jsonString(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 16);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            switch (ch) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (ch < 0x20) {
                        sb.append(String.format("\\u%04x", (int) ch));
                    } else {
                        sb.append(ch);
                    }
            }
        }
        sb.append('"');
        return sb.toString();
    }

    /** Picks a free local port (useful if the default one is taken). */
    public static int findFreePort() {
        try (ServerSocket s = new ServerSocket()) {
            s.bind(new InetSocketAddress("127.0.0.1", 0));
            return s.getLocalPort();
        } catch (IOException e) {
            throw new IllegalStateException("no free port: " + e.getMessage(), e);
        }
    }

    /** Keeps a server instance per model path so repeated calls reuse the same process. */
    private static final java.util.Map<String, LlamaServer> CACHE = new java.util.concurrent.ConcurrentHashMap<>();

    public static LlamaServer shared(String modelPath) {
        return CACHE.computeIfAbsent(modelPath, LlamaServer::new);
    }

    public static void shutdown() {
        for (LlamaServer s : CACHE.values()) {
            s.close();
        }
        CACHE.clear();
    }
}
