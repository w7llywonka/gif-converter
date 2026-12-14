package app.foldlight;

import java.io.*;
import java.net.*;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Locale;

/** Private storage. Only complete, SHA-256 verified files are published as GGUF.
 * Use one worker for downloads and deletion. Reads can run on the UI thread. */
public final class ModelStore {
    public interface Progress {
        /** Return false to pause. Bytes includes saved partial files and completed shards. */
        boolean update(long bytes, String stage);
    }

    static final class Part {
        final String filename, sha;
        final long bytes;
        Part(String filename, long bytes, String sha) {
            this.filename = filename;
            this.bytes = bytes;
            this.sha = sha;
        }
    }

    public static final class Model {
        public final String id, name, quant;
        public final long bytes;
        public final boolean large;
        final String source;
        final Part[] parts;

        Model(String id, String name, String quant, String repo, String revision, Part... parts) {
            this.id = id;
            this.name = name;
            this.quant = quant;
            this.parts = parts;
            this.source = "https://huggingface.co/" + repo + "/resolve/" + revision + "/";
            this.large = parts.length > 1;
            long sum = 0;
            for (Part part : parts) sum += part.bytes;
            this.bytes = sum;
        }
    }

    // Revisions and LFS SHA-256 digests from the corresponding Hugging Face model trees.
    public static final Model[] ALL = {
        new Model("qwen3-1.7b", "Qwen3 1.7B", "Q4_0", "bartowski/Qwen_Qwen3-1.7B-GGUF",
            "dcb19155b962dbb6389f4691a982043a8e651022",
            new Part("Qwen_Qwen3-1.7B-Q4_0.gguf", 1231813024L,
                "c470091d31c4ada174ee5c2547daa020e930593cbca5ca8ca385ce8ff59a2fdf")),
        new Model("qwen3-0.6b", "Qwen3 0.6B", "Q4_0", "bartowski/Qwen_Qwen3-0.6B-GGUF",
            "60b85c0e3d8fe0f6474f406922a26d12aca4550d",
            new Part("Qwen_Qwen3-0.6B-Q4_0.gguf", 469671328L,
                "4b78d8e3c61976cebb78ef5affe19d0eca75b1b47ec66f613a5a3245484758d5")),
        new Model("qwen3-4b", "Qwen3 4B", "Q4_0", "bartowski/Qwen_Qwen3-4B-GGUF",
            "cb76885dc66d50759b207c5a48c4e78dfa00c638",
            new Part("Qwen_Qwen3-4B-Q4_0.gguf", 2375773120L,
                "003e104a544c3cdb008db07acb07b8f6feeb62e50c4eca3cfff14fc59e62e5b7")),
        new Model("qwen4-35b", "Qwen4 35B-A3B", "Q2_K", "ggml-org/Qwen4-35B-A3B-GGUF",
            "3491e7cd686ae33d406931faf76db98fc6cb9c06",
            new Part("Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", 10948256L,
                "6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1"),
            new Part("Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf", 23459811904L,
                "71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f"),
            new Part("Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf", 4393913760L,
                "92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f"))
    };

    private static final long RESERVE = 1_000_000_000L;
    private static final long CHUNK = 512L << 20;
    private final File base;

    public ModelStore(File base) { this.base = base; }

    private File dir(Model model) { return new File(base, model.id); }

    private File path(Model model, Part part, boolean partial) {
        return new File(dir(model), part.filename + (partial ? ".part" : ""));
    }

    public File first(Model model) { return path(model, model.parts[0], false); }

    public long stored(Model model) {
        long result = 0;
        for (Part p : model.parts) {
            if (path(model, p, false).length() == p.bytes) result += p.bytes;
            else {
                long partial = path(model, p, true).length();
                if (partial <= p.bytes) result += partial;
            }
        }
        return result;
    }

    public boolean ready(Model model) {
        for (Part p : model.parts) if (path(model, p, false).length() != p.bytes) return false;
        return true;
    }

    private static void remove(File file) throws IOException {
        if (file.exists() && !file.delete()) throw new IOException("Could not delete " + file.getName());
    }

    private File dense(Model model, boolean partial) {
        return new File(dir(model), partial ? "dense-v1.bin.part" : "dense-v1.bin");
    }
    public long fastBytes(Model model) {
        return model.large ? dense(model, false).length() + dense(model, true).length() : 0L;
    }
    public boolean fastReady(Model model) {
        return model.large && dense(model, false).length() == 1268858880L;
    }
    public void clearFast(Model model) throws IOException {
        if (!model.large) return;
        remove(dense(model, true));
        remove(dense(model, false));
    }

    public void delete(Model model) throws IOException {
        clearFast(model);
        for (Part p : model.parts) {
            remove(path(model, p, true));
            remove(path(model, p, false));
        }
        remove(dir(model));
    }

    private static final class Paused extends InterruptedIOException {
        private static final long serialVersionUID = 1L;
        Paused() { super("Download paused"); }
    }

    private static void report(Progress progress, long bytes, String stage) throws Paused {
        if (Thread.currentThread().isInterrupted() || !progress.update(bytes, stage)) throw new Paused();
    }

    public void download(Model model, Progress progress) throws IOException {
        File folder = dir(model);
        if (!folder.mkdirs() && !folder.isDirectory()) {
            throw new IOException("Could not create the model folder. Check free storage.");
        }
        long saved = stored(model);
        long required = model.bytes - saved + RESERVE;
        if (saved < model.bytes && folder.getUsableSpace() < required) {
            throw new IOException(String.format(Locale.US,
                "Free storage needed to continue is %.2f GB, including a 1 GB reserve.",
                Math.ceil(required / 1e7) / 100.0));
        }
        byte[] buffer = new byte[256 << 10];
        for (Part part : model.parts) {
            File target = path(model, part, false);
            if (target.length() == part.bytes) continue;
            remove(target);
            File partial = path(model, part, true);
            if (partial.length() > part.bytes) remove(partial);
            long previous = stored(model) - partial.length();
            while (partial.length() < part.bytes) {
                long start = partial.length();
                long end = Math.min(start + CHUNK, part.bytes) - 1;
                report(progress, previous + start, "Connecting");
                try {
                    fetch(model.source + part.filename, partial, start, end, part.bytes, previous, buffer, progress);
                } catch (Paused e) {
                    throw e;
                } catch (InterruptedIOException e) {
                    // SocketTimeoutException is also an InterruptedIOException.
                    throw new IOException("Connection timed out. Check Wi-Fi and resume.", e);
                } catch (UnknownHostException | SocketException | EOFException e) {
                    throw new IOException("Download interrupted. Check your connection and resume.", e);
                }
            }
            verify(partial, part, previous + part.bytes, buffer, progress);
            if (!partial.renameTo(target)) throw new IOException("Could not save the model. Try resuming.");
        }
    }

    // Bounded requests refresh Xet's signed redirects on long downloads. Reapply
    // the exact Range header on each hop because it can be covered by the signature.
    private static void fetch(String source, File partial, long start, long end, long total,
                              long previous, byte[] buffer, Progress progress) throws IOException {
        URL url = new URL(source);
        for (int hop = 0; hop < 8; hop++) {
            if (!"https".equals(url.getProtocol())) throw new IOException("An insecure redirect was blocked.");
            HttpURLConnection conn = (HttpURLConnection) url.openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(15_000);
            conn.setReadTimeout(20_000);
            conn.setUseCaches(false);
            conn.setRequestProperty("User-Agent", "Foldlight/1.0 Android");
            conn.setRequestProperty("Accept-Encoding", "identity");
            conn.setRequestProperty("Range", "bytes=" + start + "-" + end);
            try {
                int status = conn.getResponseCode();
                if (status == 301 || status == 302 || status == 303 || status == 307 || status == 308) {
                    String location = conn.getHeaderField("Location");
                    if (location == null) throw new IOException("Missing redirect. Resume to try again.");
                    url = new URL(url, location);
                    continue;
                }
                if (status == 206) {
                    String expected = "bytes " + start + "-" + end + "/" + total;
                    if (!expected.equalsIgnoreCase(conn.getHeaderField("Content-Range"))) {
                        throw new IOException("The server returned the wrong byte range. Resume to try again.");
                    }
                } else if (status == 200 && start == 0) {
                    end = total - 1;
                } else if (status == 200) {
                    throw new IOException("Server ignored resume. Delete the partial download to start again.");
                } else {
                    throw new IOException("Hugging Face returned HTTP " + status + ". Try again later.");
                }
                long length = conn.getContentLengthLong();
                if (length >= 0 && length != end - start + 1)
                    throw new IOException("Incorrect file length. Resume to try again.");
                try (InputStream in = conn.getInputStream();
                     FileOutputStream out = new FileOutputStream(partial, true)) {
                    long last = 0, spaceCheck = start;
                    while (start <= end) {
                        if (start >= spaceCheck) {
                            if (partial.getUsableSpace() < RESERVE + Math.min(end - start + 1, 32L << 20))
                                throw new IOException("Free up storage and resume. Keep at least 1 GB free.");
                            spaceCheck = start + (32L << 20);
                        }
                        int n = in.read(buffer, 0, (int) Math.min(buffer.length, end - start + 1));
                        if (n < 0) throw new EOFException();
                        out.write(buffer, 0, n);
                        start += n;
                        long now = System.nanoTime();
                        if (last == 0 || now - last >= 100_000_000L) {
                            report(progress, previous + start, "Downloading");
                            last = now;
                        }
                    }
                    out.getFD().sync();
                }
                return;
            } finally {
                conn.disconnect();
            }
        }
        throw new IOException("Too many redirects. Check your network and resume.");
    }

    // Re-read the file on disk, including data from any earlier sessions.
    private static void verify(File file, Part part, long saved, byte[] buffer, Progress progress)
            throws IOException {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
        report(progress, saved, "Checking 0%");
        try (InputStream in = new FileInputStream(file)) {
            long done = 0, last = System.nanoTime();
            int n;
            while ((n = in.read(buffer)) != -1) {
                digest.update(buffer, 0, n);
                done += n;
                long now = System.nanoTime();
                if (now - last >= 100_000_000L) {
                    report(progress, saved, "Checking " + (100 * done / part.bytes) + "%");
                    last = now;
                }
            }
        }
        StringBuilder actual = new StringBuilder();
        for (byte b : digest.digest()) actual.append(String.format(Locale.US, "%02x", b & 255));
        if (file.length() != part.bytes || !part.sha.contentEquals(actual)) {
            remove(file);
            throw new IOException("SHA-256 check failed. The damaged file was removed. Retry the download.");
        }
    }
}
