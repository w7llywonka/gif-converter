package app.foldlight;

import android.content.*;
import android.os.*;
import java.util.ArrayList;
import static app.foldlight.InferenceService.*;
import static java.nio.charset.StandardCharsets.UTF_8;

final class Runner {
    interface Output { void onEvent(int code, byte[] data); }
    private final Context app;
    private final Output output;
    private int seq = 0;
    private boolean active;
    private Messenger engine;
    private ServiceConnection link;
    private Message pending;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable idle = this::release;
    private final Messenger receiver = new Messenger(new Handler(Looper.getMainLooper(), msg -> {
        if (msg.arg1 == seq && active) consume(msg.what, msg.getData().getByteArray("data"));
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
    private void failed() {
        boolean wasActive = active;
        release();
        if (wasActive) output.onEvent(ERROR, ("Engine stopped. The driver may have refused the request " +
            "or Android may have run out of memory. Try a smaller model or CPU.").getBytes(UTF_8));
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
    void start(String path, boolean htp, boolean large, ArrayList<String> turns, int cap) {
        if (active) return;
        main.removeCallbacks(idle);
        active = true;
        pending = Message.obtain(null, ASK, ++seq, 0);
        pending.replyTo = receiver;
        Bundle d = pending.getData();
        d.putString("path", path);
        d.putBoolean("htp", htp);
        d.putBoolean("large", large);
        d.putInt("cap", cap);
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
