package app.foldlight;

import java.io.*;
import java.net.*;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

import app.foldlight.ModelStore.Model;
import app.foldlight.ModelStore.Part;

/** Standalone JDK test. Pass --live to resume and verify Qwen4's 11 MB first shard. */
public final class ModelStoreTest {
    static final String ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    static final ModelStore.Progress CONTINUE = (bytes, stage) -> true;
    static final List<String> requests = new ArrayList<>();
    static String failure = "";

    private static void check(boolean ok) {
        if (!ok) throw new AssertionError("ModelStore check failed");
    }

    static final class Reply extends HttpURLConnection {
        Reply(URL url) { super(url); }
        public boolean usingProxy() { return false; }
        public void connect() {}
        public void disconnect() {}
        public int getResponseCode() throws IOException {
            requests.add(getRequestProperty("Range"));
            if (failure.equals("timeout")) throw new SocketTimeoutException();
            return url.getHost().equals("huggingface.co") ? 302 : 206;
        }
        public String getHeaderField(String key) {
            if ("Location".equals(key)) return failure.equals("downgrade") ?
                "http://example.invalid/test" : "https://example.invalid/test";
            if ("Content-Range".equalsIgnoreCase(key)) return failure.equals("offset") ?
                "bytes 1-2/3" : getRequestProperty("Range").replace('=', ' ') + "/3";
            return null;
        }
        public InputStream getInputStream() {
            return new ByteArrayInputStream(new byte[]{'a','b',failure.equals("corrupt") ? (byte) '!' : (byte) 'c'}) {
                { pos = getRequestProperty("Range").charAt(6) - '0'; }
                public int read(byte[] b, int off, int len) { return super.read(b, off, 1); }
            };
        }
    }

    static void pauseAndResume(ModelStore store, Model m) throws Exception {
        try {
            store.download(m, (bytes, stage) -> bytes == 0);
            throw new AssertionError("Expected pause");
        } catch (InterruptedIOException expected) {
            check(store.stored(m) > 0 && !store.ready(m));
        }
        store.download(m, CONTINUE);
        check(store.ready(m) && store.stored(m) == m.bytes);
        check(store.first(m).length() == m.parts[0].bytes);
        if(m.large) {
            File folder = store.first(m).getParentFile();
            Files.write(new File(folder,"dense-v1.bin").toPath(), new byte[72]);
            Files.write(new File(folder,"dense-v1.bin.part").toPath(), new byte[19]);
            check(store.fastBytes(m)==91 && !store.fastReady(m));
            store.clearFast(m);
            check(store.fastBytes(m)==0 && store.ready(m));
            Files.write(new File(folder,"dense-v1.bin.part").toPath(), new byte[19]);
        }
        store.download(m, CONTINUE);
        store.delete(m);
        check(store.stored(m) == 0 && !store.ready(m));
    }

    public static void main(String[] args) throws Exception {
        File temp = Files.createTempDirectory("models").toFile();
        ModelStore store = new ModelStore(temp);
        Model four = ModelStore.ALL[3];
        check(four.large && four.bytes == 27864673920L);
        if (args.length > 0 && args[0].equals("--live")) {
            String[] path = new URL(four.source).getPath().split("/");
            pauseAndResume(store, new Model("live", "test", four.quant,
                path[1] + "/" + path[2], path[4], four.parts[0]));
        } else {
            URL.setURLStreamHandlerFactory(protocol -> !protocol.equals("https") ? null :
                new URLStreamHandler() {
                    protected URLConnection openConnection(URL url) { return new Reply(url); }
                });
            Model model = new Model("test", "test", "test", "test", "test",
                new Part("1.gguf", 3L, ABC), new Part("2.gguf", 3L, ABC));
            pauseAndResume(store, model);
            check(requests.equals(List.of("bytes=0-2", "bytes=0-2", "bytes=1-2",
                "bytes=1-2", "bytes=0-2", "bytes=0-2")));
            for (String error : List.of("timeout", "downgrade", "offset", "corrupt")) {
                failure = error;
                try {
                    store.download(model, CONTINUE);
                    throw new AssertionError("Expected failure for " + error);
                } catch (IOException expected) {
                    check(!(expected instanceof InterruptedIOException));
                    check(!store.ready(model) && store.stored(model) == 0);
                }
                store.delete(model);
            }
            failure = "";
            try {
                store.download(model, (bytes, stage) -> bytes <= 3);
                throw new AssertionError("Expected pause during second shard");
            } catch (InterruptedIOException expected) {
                check(!store.ready(model) && store.first(model).isFile() && store.stored(model) == 4);
                store.delete(model);
            }
        }
        check(temp.delete());
        System.out.println("ModelStore passed");
    }
}
