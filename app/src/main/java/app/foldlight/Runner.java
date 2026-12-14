package app.foldlight;

import android.content.*;
import android.app.ActivityManager;
import android.app.ApplicationExitInfo;
import android.os.*;
import java.util.ArrayList;
import static app.foldlight.InferenceService.*;
import static java.nio.charset.StandardCharsets.UTF_8;

final class Runner {
    interface Output { void onEvent(int code, byte[] data); }
    private final Context app;
    private final Output output;
    private int seq = 0, pid;
    private long startedAt;
    private boolean active;
    private Messenger engine;
    private ServiceConnection link;
    private Message pending;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable idle = this::release;
    private final Messenger receiver = new Messenger(new Handler(Looper.getMainLooper(), msg -> {
        if (msg.arg1 == seq && active) {
            pid = msg.arg2;
            consume(msg.what, msg.getData().getByteArray("data"));
        }
        return true;
    }));
    Runner(Context app, Output output) {
        this.app = app;
        this.output = output;
    }
    private void consume(int code, byte[] data) {
        if (code == DONE || code == ERROR) {
            active = false;
            main.postDelayed(idle, 60000);
        }
        output.onEvent(code, data);
    }
    private String lastExit(int enginePid, long since) {
        try {
            ActivityManager manager = app.getSystemService(ActivityManager.class);
            for (ApplicationExitInfo info : manager.getHistoricalProcessExitReasons(null, enginePid, 5)) {
                if (info.getTimestamp() < since || !(app.getPackageName()+":engine").equals(info.getProcessName())) continue;
                switch (info.getReason()) {
                    case ApplicationExitInfo.REASON_LOW_MEMORY:
                        return "Android stopped the engine because memory was low. Close other apps and retry.";
                    case ApplicationExitInfo.REASON_CRASH_NATIVE:
                        return "The native engine crashed. Try switching engines in Device.";
                    case ApplicationExitInfo.REASON_ANR:
                        return "Android stopped an unresponsive engine. Try CPU in Device.";
                    case ApplicationExitInfo.REASON_SIGNALED:
                        return "Android reported signal " + info.getStatus() + " for the engine. The cause is unconfirmed.";
                    default:
                        return "The engine exited. Android reported reason " + info.getReason() + ". Try switching engines in Device.";
                }
            }
        } catch (RuntimeException ignored) { /* Some firmware omits exit history. */ }
        return "The engine stopped without a confirmed cause. Try switching engines in Device.";
    }
    private void failed() {
        boolean wasActive = active;
        int oldPid = pid;
        long since = startedAt;
        release();
        if (!wasActive) return;
        int ticket = seq;
        // Give ActivityManager time to register the exit. Never reuse a record
        // from a previous request or let a late result overwrite a retry.
        new Thread(() -> {
            SystemClock.sleep(250);
            String message = lastExit(oldPid, since);
            main.post(() -> {
                if (ticket == seq) output.onEvent(ERROR, message.getBytes(UTF_8));
            });
        }, "Engine exit reason").start();
    }
    void release() {
        main.removeCallbacks(idle);
        if (active && engine != null) {
            try { engine.send(Message.obtain(null, STOP)); } catch (RemoteException ignored) {}
        }
        active = false;
        seq++;
        engine = null;
        pending = null;
        if (link != null) {
            app.unbindService(link);
            link = null;
        }
    }
    private void dispatch() {
        if (pending == null) return;
        try { engine.send(pending); pending = null; }
        catch (RemoteException e) { failed(); }
    }
    void start(String path, boolean htp, boolean large, ArrayList<String> turns, int cap, int profile) {
        if (active) return;
        main.removeCallbacks(idle);
        active = true;
        startedAt = System.currentTimeMillis();
        pid = 0;
        pending = Message.obtain(null, ASK, ++seq, 0);
        pending.replyTo = receiver;
        Bundle d = pending.getData();
        d.putString("path", path);
        d.putBoolean("htp", htp);
        d.putBoolean("large", large);
        d.putInt("cap", cap);
        d.putInt("profile", profile);
        d.putStringArrayList("history", turns);
        if (engine != null) { dispatch(); return; }
        link = new ServiceConnection() {
            public void onServiceConnected(ComponentName name, IBinder binder) {
                if (link != this) return;
                engine = new Messenger(binder);
                dispatch();
            }
            public void onServiceDisconnected(ComponentName name) { if (link == this) failed(); }
            public void onBindingDied(ComponentName name) { if (link == this) failed(); }
            public void onNullBinding(ComponentName name) { if (link == this) failed(); }
        };
        try {
            if (!app.bindService(new Intent(app, InferenceService.class), link, Context.BIND_AUTO_CREATE)) failed();
        } catch (SecurityException e) { link = null; failed(); }
    }
}
