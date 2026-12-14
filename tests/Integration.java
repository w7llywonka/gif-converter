package app.foldlight;

import android.app.Activity;
import android.graphics.*;
import android.os.*;
import android.widget.*;
import android.view.*;
import android.content.Context;
import java.io.*;
import java.util.*;
import com.google.common.base.*;
import org.robolectric.Robolectric;
import org.robolectric.RuntimeEnvironment;
import org.robolectric.Shadows;
import org.robolectric.android.controller.ActivityController;
import org.robolectric.annotation.*;
import org.robolectric.RobolectricTestRunner;
import org.junit.*;
import org.junit.runner.RunWith;

@RunWith(RobolectricTestRunner.class)
@Config(sdk=35, manifest=Config.NONE, qualifiers = "w360dp-h800dp-xhdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
public class Integration {
 static int width, height;
 static float scale;
 static MainActivity a;
 static View content;
 static void screen(String name) throws Exception {
   org.robolectric.shadows.ShadowLooper.idleMainLooper();
   content.measure(View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
                   View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY));
   content.layout(0,0,width,height);
   Bitmap image = Bitmap.createBitmap(width,height,Bitmap.Config.ARGB_8888);
   Canvas canvas = new Canvas(image);
   content.draw(canvas);
   try(FileOutputStream out = new FileOutputStream(name+".png")){
     image.compress(Bitmap.CompressFormat.PNG, 100, out);
   }
   System.out.println(name+".png   "+width+" × "+height+" px  @"+scale+"x");
 }
 static void walk(View v, java.util.function.Consumer<View> run) {
   if (v.getVisibility()!=View.VISIBLE) return;
   run.accept(v);
   if (v instanceof ViewGroup) {
      ViewGroup group=(ViewGroup)v;
      for(int i=0;i<group.getChildCount();i++) walk(group.getChildAt(i),run);
   }
 }
 static void tap(String name) {
   List<View> matches=new ArrayList<>();
   walk(content,v->{
       if ((v instanceof TextView && name.equalsIgnoreCase(((TextView)v).getText().toString().trim())) ||
           name.equalsIgnoreCase(String.valueOf(v.getContentDescription()))) matches.add(v);
   });
   for(View v : matches){
      while(v!=null){
          if(v.isClickable() && v.isEnabled() && v.performClick()) return;
          v=v.getParent() instanceof View ? (View)v.getParent() : null;
      }
   }
   Assert.fail("Not found or not clickable: "+name);
 }
 @Test public void capture() throws Exception {
   RuntimeEnvironment.setQualifiers("w"+System.getProperty("w","360")+"dp-h"+System.getProperty("h","800")+"dp-xhdpi");
   ActivityController<MainActivity> ctl = Robolectric.buildActivity(MainActivity.class);
   a=ctl.get();
   a.setTheme(android.R.style.Theme_Material_NoActionBar);
   File slot = new File(RuntimeEnvironment.getApplication().getNoBackupFilesDir(),"models/qwen3-1.7b");
   slot.mkdirs();
   File f=new File(System.getenv("MODEL")).getCanonicalFile();
   java.nio.file.Files.createSymbolicLink(new File(slot,"Qwen_Qwen3-1.7B-Q4_0.gguf").toPath(), f.toPath());
   ctl.setup();
   content=a.findViewById(android.R.id.content);
   scale=a.getResources().getDisplayMetrics().density;
   width=(int)(Integer.parseInt(System.getProperty("w","360"))*scale);
   height=(int)(Integer.parseInt(System.getProperty("h","800"))*scale);

   InferenceService engine=Robolectric.buildService(InferenceService.class).create().get();
   Shadows.shadowOf(RuntimeEnvironment.getApplication()).setComponentNameAndServiceForBindService(new android.content.ComponentName(a, InferenceService.class), engine.onBind(null));
   screen("smoke");
   tap("Device");tap("CPU");tap("Test CPU");
   finishStep("cpu-test");
   tap("Chat");
   send("Name the capital of Italy in one word.");
   finishStep("turn1");
   send("What country did I just mention?");
   finishStep("turn2");
   tap("Device");tap("Hexagon NPU");tap("Test NPU");
   finishStep("negative");
   engine.onDestroy();
 }
 @Test public void qwen4() throws Exception {
   String shard = System.getenv("FOLDLIGHT_QWEN4");
   Assume.assumeTrue(shard!=null);
   ModelStore.Model q4=ModelStore.ALL[3];
   File folder=new File(RuntimeEnvironment.getApplication().getNoBackupFilesDir(),"models/"+q4.id);
   folder.mkdirs();
   File source=new File(shard).getAbsoluteFile().getParentFile();
   for(ModelStore.Part part:q4.parts) {
     File file=new File(source,part.filename);
     Assume.assumeTrue(file.length()==part.bytes);
     java.nio.file.Files.createSymbolicLink(new File(folder,part.filename).toPath(),file.toPath());
   }
   ActivityController<MainActivity> ctl=Robolectric.buildActivity(MainActivity.class);
   a=ctl.get();
   a.setTheme(android.R.style.Theme_Material_NoActionBar);
   ctl.setup();
   content=a.findViewById(android.R.id.content);
   scale=a.getResources().getDisplayMetrics().density;
   width=(int)(360*scale);
   height=(int)(800*scale);
   InferenceService engine=Robolectric.buildService(InferenceService.class).create().get();
   Shadows.shadowOf(RuntimeEnvironment.getApplication()).setComponentNameAndServiceForBindService(
       new android.content.ComponentName(a,InferenceService.class),engine.onBind(null));
   tap("Device"); screen("qwen4-device");
   tap("Fast");
   android.app.AlertDialog warning=org.robolectric.shadows.ShadowAlertDialog.getLatestAlertDialog();
   Assert.assertTrue(warning.isShowing());
   warning.getButton(android.app.AlertDialog.BUTTON_POSITIVE).performClick();
   screen("qwen4-fast");
   Assert.assertEquals(2, a.getSharedPreferences("options",Context.MODE_PRIVATE).getInt("profile",-1));
   tap("Less RAM"); screen("qwen4-low");
   Assert.assertEquals(1, a.getSharedPreferences("options",Context.MODE_PRIVATE).getInt("profile",-1));
   tap("64"); tap("CPU"); tap("Chat"); screen("qwen4-chat");
   if ("1".equals(System.getenv("FOLDLIGHT_RUN_35B"))) {
      // Supply a fixed budget since Robolectric otherwise reports zero RAM.
      android.app.ActivityManager.MemoryInfo info = new android.app.ActivityManager.MemoryInfo();
      info.totalMem=12L<<30;
      info.availMem=5312L<<20;
      info.threshold=512L<<20;
      Shadows.shadowOf(engine.getSystemService(android.app.ActivityManager.class)).setMemoryInfo(info);
      send("Name the capital of France. Only give its name.");
      finishStep("qwen4-paris");
      send("Which country did I mention? Answer in one word.");
      finishStep("qwen4-france");
      tap("Device");
      screen("qwen4-result");
      tap("Test CPU");
      finishStep("qwen4-test");
      tap("Full");tap("Test CPU");
      finishStep("qwen4-comparison");
      final List<String> visible = new ArrayList<>();
      walk(content,v -> { if(v instanceof TextView)visible.add(((TextView)v).getText().toString()); });
      Assert.assertTrue(visible.contains("CPU test speeds"));
      Assert.assertTrue(visible.contains("Test answer"));
      Assert.assertTrue(visible.stream().filter(t->t.endsWith("tok/s")).count()>=2);
      if ("1".equals(System.getenv("FOLDLIGHT_RUN_FAST"))) {
         // A disposable hard link allows exercising the cache against the
         // same source inode without copying another 1.27 GB into the test.
         File derived=new File(source,"dense-v1.bin");
         File link=new File(folder,"dense-v1.bin");
         java.nio.file.Files.createLink(link.toPath(),derived.toPath());
         tap("Fast");tap("Test CPU");
         finishStep("qwen4-fast-test");
         Assert.assertTrue(derived.length()>0);
         tap("Clear Fast cache  ·  1.27 GB");
         Assert.assertFalse(link.exists());
         Assert.assertTrue(derived.length()>0);
      }
   }
   engine.onDestroy();ctl.pause().stop().destroy();
 }
 void send(String message) {
   walk(content,v->{ if(v instanceof EditText) ((EditText) v).setText(message); });
   tap("Send");
 }
 void finishStep(String name) throws Exception {
   java.lang.reflect.Field running=MainActivity.class.getDeclaredField("running");
   running.setAccessible(true);
   for(int i=0;i<(name.startsWith("qwen4")?12000:1200) && running.getBoolean(a);i++){
     Thread.sleep(50);
     org.robolectric.shadows.ShadowLooper.idleMainLooper(30, java.util.concurrent.TimeUnit.MILLISECONDS);
   }
   screen(name);
   StringBuilder t=new StringBuilder();
   walk(content,v->{ if(v instanceof TextView) t.append(((TextView)v).getText()).append(" / "); });
   System.out.println("OUTPUT "+name+" "+t);
   Assert.assertFalse(running.getBoolean(a));
   Assert.assertTrue(t.toString().contains(name.equals("negative") ? "did not expose Hexagon" : " token"));
 }
}
