package com.example;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * Translates text by launching the llama-completion.exe CLI (llama.cpp).
 *
 * The llama-4.2.0.jar / jllama.dll bindings in this directory are too old to load
 * the hunyuan-dense architecture used by Hy-MT3, so the CLI does the work instead.
 *
 * The model translates a newline-separated block line by line and keeps the line count,
 * so several sentences can be translated in a single model load.
 *
 * CLI usage:
 *   Translate                 translate the built-in "Hello" prompt
 *   Translate "Hello"         translate one sentence
 *   Translate --multi "Hello" "Good morning" ...   translate several sentences (one per arg)
 *   Translate -f input.txt    translate every line of a UTF-8 text file
 *
 * Java API: see {@link #translateOne(String, String)} and {@link #translateAll(String, List)},
 * {@link #translateLines(String, String)}.
 */
public class Translate {

    private static final String DEFAULT_LLAMA_DIR = "C:/Root/llama";
    private static final String DEFAULT_MODEL = "C:/Users/xulih/Downloads/Hy-MT3-1.8B-Q4_K_M.gguf";
    private static final String DEFAULT_PROMPT =
            "Translate the following segment into Chinese, without additional explanation：Hello";

    private static final String INSTRUCTION =
            "Translate the following segment into Chinese, without additional explanation：";

    public static void main(String[] args) throws Exception {
        String modelPath = System.getProperty("model.path", DEFAULT_MODEL);
        try {
            mainImpl(modelPath, args);
        } finally {
            LlamaServer.shutdown();
        }
    }

    private static void mainImpl(String modelPath, String[] args) throws Exception {
        if (args.length == 0) {
            print(DEFAULT_PROMPT, translateOne(modelPath, DEFAULT_PROMPT));
            return;
        }

        if ("--multi".equals(args[0])) {
            List<String> sentences = Arrays.asList(args).subList(1, args.length);
            if (sentences.isEmpty()) {
                throw new IllegalArgumentException("--multi needs at least one sentence");
            }
            List<String> results = translateAll(modelPath, sentences);
            for (int i = 0; i < sentences.size(); i++) {
                System.out.println("[" + (i + 1) + "] " + sentences.get(i));
                System.out.println(" -> " + results.get(i));
            }
            return;
        }

        if ("-f".equals(args[0])) {
            if (args.length < 2) {
                throw new IllegalArgumentException("-f needs a file path");
            }
            String text = Files.readString(Paths.get(args[1]), StandardCharsets.UTF_8);
            print(args[1], translateLines(modelPath, text));
            return;
        }

        String prompt = args.length == 1 ? args[0] : String.join(" ", args);
        print(prompt, translateOne(modelPath, prompt));
    }

    /**
     * Translates a single sentence.
     * Uses the persistent llama-server (model stays loaded, KV cache reused);
     * pass -Dtranslate.mode=cli to fall back to starting llama-completion.exe per call.
     */
    public static String translateOne(String modelPath, String prompt) throws IOException, InterruptedException {
        return translate(modelPath, prompt);
    }

    /**
     * Translates several independent sentences. They are sent to the model as one
     * newline-separated block, so the whole batch costs a single request.
     * Returns one translation per input sentence, in the same order.
     *
     * @throws IllegalStateException if the model's output line count does not match the input
     */
    public static List<String> translateAll(String modelPath, List<String> sentences)
            throws IOException, InterruptedException {
        if (sentences.isEmpty()) {
            return Collections.emptyList();
        }
        for (String s : sentences) {
            if (s.indexOf('\n') >= 0 || s.indexOf('\r') >= 0) {
                throw new IllegalArgumentException("each sentence must be a single line: " + s);
            }
        }
        String block = String.join("\n", sentences);
        if (!Files.isRegularFile(Paths.get(modelPath))) {
            throw new IllegalStateException("model file not found: " + modelPath);
        }
        String raw = translate(modelPath, INSTRUCTION + "\n" + block);

        // The model answers one line per input line; blank input lines may or may not be echoed.
        List<String> outLines = new ArrayList<>();
        for (String line : raw.replace("\r\n", "\n").split("\n", -1)) {
            outLines.add(line.trim());
        }
        while (!outLines.isEmpty() && outLines.get(outLines.size() - 1).isEmpty()) {
            outLines.remove(outLines.size() - 1);
        }
        while (!outLines.isEmpty() && outLines.get(0).isEmpty()) {
            outLines.remove(0);
        }
        if (outLines.size() != sentences.size()) {
            throw new IllegalStateException("expected " + sentences.size()
                    + " translated lines but got " + outLines.size() + ":\n" + raw);
        }
        return outLines;
    }

    /** Translates a single prompt string, dispatches to server or CLI based on translate.mode. */
    private static String translate(String modelPath, String prompt) throws IOException, InterruptedException {
        int max = Math.max(128, prompt.length() * 3);
        int override = Integer.getInteger("max.tokens", 0);
        if (override > 0) {
            max = override;
        }
        if ("cli".equalsIgnoreCase(System.getProperty("translate.mode", "server"))) {
            String raw = clean(run(modelPath, prompt, max), prompt);
            return raw;
        }
        LlamaServer server = LlamaServer.shared(modelPath);
        return server.chat(prompt, max).trim();
    }

    /**
     * Translates a multi-line text, preserving blank lines. Line-oriented languages
     * (such as Chinese) make the output line count match the input; if the model
     * returns a different count, falls back to translating line by line.
     */
    public static String translateLines(String modelPath, String text)
            throws IOException, InterruptedException {
        String normalized = text.replace("\r\n", "\n").replace('\r', '\n');
        List<String> lines = Arrays.asList(normalized.split("\n", -1));
        if (lines.size() == 1) {
            return translateOne(modelPath, lines.get(0));
        }
        List<String> nonBlank = new ArrayList<>();
        for (String l : lines) {
            if (!l.isBlank()) {
                nonBlank.add(l);
            }
        }
        if (nonBlank.isEmpty()) {
            return normalized;
        }
        // Keep the blank-line positions in sync by translating only non-blank lines as a block.
        List<String> translated;
        try {
            translated = translateAll(modelPath, nonBlank);
        } catch (IllegalStateException lineCountMismatch) {
            // Fallback: one model run per sentence.
            translated = new ArrayList<>();
            for (String l : nonBlank) {
                translated.add(translateOne(modelPath, l));
            }
        }
        StringBuilder sb = new StringBuilder();
        int k = 0;
        for (String l : lines) {
            if (!l.isBlank()) {
                l = translated.get(k++);
            }
            if (sb.length() > 0) {
                sb.append('\n');
            }
            sb.append(l);
        }
        return sb.toString();
    }

    private static int maxTokens(List<String> sentences) {
        int chars = 0;
        for (String s : sentences) {
            chars += s.length();
        }
        // Chinese output is compact; give room for a few tokens per character.
        int def = Math.max(128, chars * 3);
        int override = Integer.getInteger("max.tokens", 0);
        return override > 0 ? override : def;
    }

    private static String run(String modelPath, String prompt, int maxTokens)
            throws IOException, InterruptedException {
        Path exe = exePath();
        List<String> cmd = new ArrayList<>();
        cmd.add(exe.toString());
        cmd.add("-m");
        cmd.add(modelPath);
        cmd.add("-p");
        cmd.add(prompt);
        cmd.add("-n");
        cmd.add(String.valueOf(maxTokens));
        cmd.add("-ngl");
        cmd.add("0");               // CPU only
        cmd.add("-t");
        cmd.add(String.valueOf(Math.min(Runtime.getRuntime().availableProcessors(), 8)));
        cmd.add("--no-warmup");
        cmd.add("-st");             // single turn: run once, then exit
        cmd.add("--jinja");         // use the model's embedded chat template
        cmd.add("--no-display-prompt");
        cmd.add("--log-disable");
        cmd.add("--log-colors");
        cmd.add("off");
        return run(cmd, exe.getParent());
    }

    private static Path exePath() {
        Path exe = Paths.get(System.getProperty("llama.dir", DEFAULT_LLAMA_DIR), "llama-completion.exe");
        if (!Files.isRegularFile(exe)) {
            throw new IllegalStateException("llama-completion.exe not found: " + exe);
        }
        return exe;
    }

    /** Runs the process, piping empty stdin, and returns stdout decoded as UTF-8. */
    private static String run(List<String> cmd, Path workDir) throws IOException, InterruptedException {
        ProcessBuilder pb = new ProcessBuilder(cmd).directory(workDir.toFile()).redirectErrorStream(false);
        Process p = pb.start();
        p.getOutputStream().close(); // EOF on stdin so the program never waits for input

        ByteArrayOutputStream err = new ByteArrayOutputStream();
        Thread errDrain = new Thread(() -> drain(p.getErrorStream(), err));
        errDrain.setDaemon(true);
        errDrain.start();

        ByteArrayOutputStream out = new ByteArrayOutputStream();
        drain(p.getInputStream(), out);

        if (!p.waitFor(10, TimeUnit.MINUTES)) {
            p.destroyForcibly();
            throw new IllegalStateException("llama-completion timed out");
        }
        errDrain.join(5000);

        String stdout = out.toString(StandardCharsets.UTF_8);
        if (p.exitValue() != 0) {
            throw new IllegalStateException("llama-completion failed (exit " + p.exitValue() + "):\n"
                    + err.toString(StandardCharsets.UTF_8));
        }
        return stdout;
    }

    private static void drain(InputStream in, ByteArrayOutputStream sink) {
        byte[] buf = new byte[8192];
        try {
            for (int n; (n = in.read(buf)) != -1; ) {
                sink.write(buf, 0, n);
            }
        } catch (IOException ignored) {
            // process closed the stream
        }
    }

    /**
     * llama-completion echoes the prompt before the answer (sometimes with ANSI color codes)
     * and terminates with a literal " [end of text]" marker. Strip all of that.
     */
    private static String clean(String raw, String promptTail) {
        String s = raw.replaceAll("\u001B\\[[0-9;]*[A-Za-z]", "");
        int idx = s.indexOf(promptTail);
        if (idx >= 0) {
            s = s.substring(idx + promptTail.length());
        }
        int end = s.indexOf("[end of text]");
        if (end >= 0) {
            s = s.substring(0, end);
        }
        return s.replace("\r\n", "\n").trim();
    }

    private static void print(String input, String result) {
        System.out.println("=== Input  ===");
        System.out.println(input);
        System.out.println("=== Response ===");
        System.out.println(result);
    }
}
