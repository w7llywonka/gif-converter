package app.foldlight;

import android.app.Service;
import android.app.ActivityManager;
import android.content.Intent;
import android.os.*;
import android.system.Os;

import java.util.ArrayList;
import java.util.concurrent.Executors;
import java.util.concurrent.ExecutorService;
import static java.nio.charset.StandardCharsets.UTF_8;

/** A driver rejection or native allocation failure need not take down the UI.
 * The process is private and runs one request at a time. */
public final class InferenceService extends Service {
    static final int ASK = 10, STOP = 11, STATUS = 1, PIECE = 2, VERIFIED = 3, DONE = 4, ERROR = 5;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private Messenger reply;
    private int request;
    private native void generate(byte[] path, boolean htp, boolean large, byte[][] history, int cap, int profile);

    // Called on the inference worker at safe decode boundaries, at most a few
    // times per second. The service can discard cached weights before aborting.
    private int headroomMiB() {
        if (getSystemService(PowerManager.class).getCurrentThermalStatus() >= PowerManager.THERMAL_STATUS_SEVERE)
            return -2;
        ActivityManager.MemoryInfo info = new ActivityManager.MemoryInfo();
        getSystemService(ActivityManager.class).getMemoryInfo(info);
        if (info.lowMemory) return 0;
        if (info.totalMem == 0 && info.availMem == 0) return 3600;
        return (int)Math.max(0L, (info.availMem - info.threshold) >> 20);
    }

    private final Messenger port = new Messenger(new Handler(Looper.getMainLooper(), msg -> {
        if (msg.what == STOP) exitEngine();
        if (msg.what == ASK) {
            Messenger client = msg.replyTo;
            Bundle data = msg.getData();
            int id = msg.arg1;
            worker.execute(() -> {
                reply = client;
                request = id;
                try {
                    String dir = getApplicationInfo().nativeLibraryDir;
                    Os.setenv("GGML_HEXAGON_LIBHTP_DIR", dir, true);
                    Os.setenv("ADSP_LIBRARY_PATH", dir, true);
                    Os.setenv("CDSP_LIBRARY_PATH", dir, true);
                    Os.setenv("GGML_HEXAGON_DEVICES", "HTP0", true);
                    // Some firmware revisions restrict the vendor architecture
                    // query. The fallback in this llama build would be v73.
                    if (Build.MODEL.startsWith("SM-F741") || Build.SOC_MODEL.startsWith("SM8650"))
                        Os.setenv("GGML_HEXAGON_ARCH", "75", true);
                    Os.setenv("GGML_HEXAGON_POWER_MODE", "balanced", true);
                    System.loadLibrary("foldlight");
                    ArrayList<String> lines = data.getStringArrayList("history");
                    byte[][] history = new byte[lines.size()][];
                    for (int i=0; i<history.length; i++) history[i] = lines.get(i).getBytes(UTF_8);
                    generate(data.getString("path").getBytes(UTF_8), data.getBoolean("htp"),
                        data.getBoolean("large"), history, data.getInt("cap"), data.getInt("profile", 0));
                } catch (LinkageError | Exception e) {
                    String reason = e.getMessage();
                    event(ERROR, ("Engine error. " + (reason == null ? e.getClass().getSimpleName() : reason)).getBytes(UTF_8));
                }
            });
        }
        return true;
    }));

    // Byte chunks can end halfway through a UTF-8 code point.
    private void event(int kind, byte[] bytes) {
        Message m = Message.obtain(null, kind, request, android.os.Process.myPid());
        m.getData().putByteArray("data", bytes);
        try { reply.send(m); } catch (RemoteException e) { exitEngine(); }
    }
    @Override public IBinder onBind(Intent intent) { return port.getBinder(); }

    // A blocked vendor driver cannot be cancelled reliably from llama's CPU
    // abort callback. STOP releases all native memory, even during model load.
    private void exitEngine() {
        if (getPackageName().concat(":engine").equals(android.app.Application.getProcessName()))
            android.os.Process.killProcess(android.os.Process.myPid());
    }
    @Override public void onDestroy() {
        super.onDestroy();
        worker.shutdownNow();
        exitEngine();
    }
}
