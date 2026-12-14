package app.foldlight;

import android.app.*;
import android.content.*;
import android.content.res.Configuration;
import android.graphics.*;
import android.graphics.drawable.*;
import android.os.*;
import android.text.InputFilter;
import android.text.InputType;
import android.util.TypedValue;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import static android.view.ViewGroup.LayoutParams.MATCH_PARENT;
import static android.view.ViewGroup.LayoutParams.WRAP_CONTENT;
import static app.foldlight.ModelStore.Model;
import static app.foldlight.InferenceService.*;
import static java.nio.charset.StandardCharsets.UTF_8;

public final class MainActivity extends Activity {
    static final int BG=0xff0e1016,PANEL=0xff191c25,LINE=0xff2a2e3b,WHITE=0xfff5f5ff,
        SUB=0xffa6abbd,DIM=0xff888fa6,VIOLET=0xffb8b4ff,MINT=0xff81e3c5,
        PEACH=0xffffba90,INK=0xff1e1944;
    static final int CHAT=0, MODELS=1, DEVICE=2;
    static final String[] TABS={"Chat","Models","Device"};
    static final int FILL=MATCH_PARENT, WRAP=WRAP_CONTENT;
    private final ExecutorService transfers=Executors.newSingleThreadExecutor();
    private SharedPreferences prefs;
    private ModelStore store;
    private Model selected, downloading;
    private volatile boolean pause;
    private String transferStage="", draft="", status="", observed="", result="", failure="";
    private long transferBytes;
    private int tab, cap, profile;
    private static final String[] PROFILES={"Full","Less RAM","Fast"};
    private String measurements="", latestRate="";
    // Only fixed Device tests go into this session-local comparison.
    private final float[][] testedRates=new float[2][PROFILES.length];
    private final ByteArrayOutputStream sample=new ByteArrayOutputStream();
    private boolean npu, running, testing, alive, npuPassed, decodePassed;
    private Runner runner;
    private final ArrayList<String> turns=new ArrayList<>();
    private final ArrayList<String> footers=new ArrayList<>();
    private final ByteArrayOutputStream generated=new ByteArrayOutputStream();
    private LinearLayout root, page, transcript;
    private ScrollView scroll;
    private TextView transferLabel, replyText, replyMeta;
    private ProgressBar transferBar;
    private EditText composer;
    private int side=20;

    @Override public void onCreate(Bundle b) {
        super.onCreate(b);
        alive=true;
        prefs=getSharedPreferences("options",MODE_PRIVATE);
        store=new ModelStore(new File(getNoBackupFilesDir(),"models"));
        runner=new Runner(this,this::onEvent);
        npu=prefs.getBoolean("npu",true);
        cap=prefs.getInt("limit",256);
        profile=prefs.getInt("profile",0);
        if(profile<0 || profile>=PROFILES.length)profile=0;
        String id=prefs.getString("selected","");
        for (Model m : ModelStore.ALL) if (store.ready(m) && (selected==null || id.equals(m.id))) selected=m;
        tab=selected==null?MODELS:CHAT;
        root=col();root.setBackgroundColor(BG);
        getWindow().setDecorFitsSystemWindows(false);
        getWindow().setNavigationBarContrastEnforced(false);
        root.setOnApplyWindowInsetsListener((v,i)->{
            Insets s=i.getInsets(WindowInsets.Type.systemBars()|WindowInsets.Type.displayCutout()|WindowInsets.Type.ime());
            v.setPadding(s.left,s.top,s.right,s.bottom);
            if(tab==CHAT && i.isVisible(WindowInsets.Type.ime())) bottom();
            return WindowInsets.CONSUMED;
        });
        setContentView(root);
        getOnBackInvokedDispatcher().registerOnBackInvokedCallback(0,()->{
            if(tab!=CHAT && selected!=null) show(CHAT);
            else if(selected==null && tab!=MODELS) show(MODELS);
            else finish();
        });
        render();
    }
    @Override public void onConfigurationChanged(Configuration cfg) {
        super.onConfigurationChanged(cfg);
        render();
    }
    @Override protected void onDestroy() {
        alive=false;
        pause=true;
        transfers.shutdownNow();
        runner.release();
        super.onDestroy();
    }
    private void wake() {
        if (downloading!=null || running) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    private void show(int dest) {
        if(composer!=null) getSystemService(InputMethodManager.class).hideSoftInputFromWindow(composer.getWindowToken(),0);
        tab=dest;
        render();
    }
    private int dp(int size){ return size<0?size:Math.round(size*getResources().getDisplayMetrics().density); }
    private int screen(){ return getResources().getConfiguration().screenWidthDp; }
    private LinearLayout row(){
        LinearLayout r=new LinearLayout(this);r.setOrientation(LinearLayout.HORIZONTAL);
        r.setGravity(Gravity.CENTER_VERTICAL);return r;
    }
    private LinearLayout col(){
        LinearLayout r=new LinearLayout(this);r.setOrientation(LinearLayout.VERTICAL);return r;
    }
    private TextView txt(String s,int size,int color,boolean bold){
        TextView t=new TextView(this);
        t.setText(s);t.setTextColor(color);t.setTextSize(TypedValue.COMPLEX_UNIT_SP,size);
        t.setIncludeFontPadding(false);
        t.setTypeface(Typeface.create(Typeface.SANS_SERIF,bold?600:400,false));
        t.setLineSpacing(dp(3),1);t.setGravity(Gravity.CENTER_VERTICAL);
        return t;
    }
    private TextView label(String s,int color){
        TextView t=txt(s,11,color,true);
        t.setLetterSpacing(.1f);
        return t;
    }
    private void pad(View v,int lr,int tb){v.setPadding(dp(lr),dp(tb),dp(lr),dp(tb));}
    private void put(LinearLayout parent,View v,int w,int h,int top) {
        LinearLayout.LayoutParams p=new LinearLayout.LayoutParams(dp(w),dp(h));
        p.topMargin=dp(top);parent.addView(v,p);
    }
    private void add(LinearLayout parent,View v,int top){ put(parent,v,FILL,WRAP,top); }
    private void grow(LinearLayout parent,View v){
        boolean across=parent.getOrientation()==LinearLayout.HORIZONTAL;
        parent.addView(v,new LinearLayout.LayoutParams(across?0:FILL,across?WRAP:0,1f));
    }
    private void gap(LinearLayout p,int n){ put(p,new Space(this),n,n,0); }
    private GradientDrawable box(int color,int r,int edge){
        GradientDrawable bg=new GradientDrawable();
        bg.setColor(color);bg.setCornerRadius(dp(r));
        if (edge!=0) bg.setStroke(dp(1),edge);
        return bg;
    }
    private void click(View v,Runnable action){
        v.setClickable(true);v.setFocusable(true);
        v.setForeground(new RippleDrawable(android.content.res.ColorStateList.valueOf(0x27ffffff),null,box(WHITE,16,0)));
        v.setOnClickListener(b->action.run());
    }
    private Art icon(int kind,int color){return new Art(this,kind,color);}
    private View round(int kind,String desc,boolean solid,Runnable task){
        Art button=icon(kind,solid?INK:VIOLET);pad(button,12,12);
        button.setContentDescription(desc);
        button.setBackground(box(solid?VIOLET:0xff292d3d,40,0));
        click(button,task);
        return button;
    }
    private LinearLayout button(String title,int kind,boolean accent,Runnable task) {
        LinearLayout bar=row();bar.setGravity(Gravity.CENTER);pad(bar,12,13);
        bar.setBackground(box(accent?VIOLET:0xff2a2d3e,15,0));
        int ink=accent?INK:WHITE;
        if(kind>=0){put(bar,icon(kind,ink),20,20,0);gap(bar,8);}
        put(bar,txt(title,15,ink,true),WRAP,WRAP,0);
        click(bar,task);
        return bar;
    }
    private void say(String msg) {Toast.makeText(this,msg,Toast.LENGTH_SHORT).show();}
    private void alert(String title,String message) {
        new AlertDialog.Builder(this).setTitle(title).setMessage(message).setPositiveButton("OK",null).show();
    }
    private String size(long n){
        return n>=1000000000L?String.format(Locale.US,"%.2f GB",n/1e9):String.format(Locale.US,"%.0f MB",n/1e6);
    }
    private void render() {
        if (!alive) return;
        if(composer!=null) draft=composer.getText().toString();
        composer=null;
        transferLabel=null;transferBar=null;replyText=null;replyMeta=null;transcript=null;
        root.removeAllViews();
        side=Math.max(screen()<350?16:20,(screen()-550)/2);
        LinearLayout head=row();
        pad(head,side,9);
        put(head,icon(Art.BRAND,VIOLET),30,30,0);gap(head,8);
        TextView brand=txt("Foldlight",20,WHITE,true);brand.setLetterSpacing(-.035f);grow(head,brand);
        LinearLayout hardware=row();pad(hardware,12,9);
        hardware.setBackground(box(PANEL,25,LINE));
        int hc=npu?(npuPassed?MINT:VIOLET):SUB;
        put(hardware,icon(Art.CPU,hc),17,17,0);gap(hardware,6);
        put(hardware,txt(npu?"Hexagon NPU":"Local CPU",12,hc,true),WRAP,WRAP,0);
        click(hardware,()->show(DEVICE));
        put(head,hardware,WRAP,WRAP,0);
        add(root,head,0);
        scroll=new ScrollView(this);scroll.setVerticalScrollBarEnabled(false);
        scroll.setFillViewport(true);
        page=col();page.setPadding(dp(side),dp(9),dp(side),dp(18));
        scroll.addView(page,new FrameLayout.LayoutParams(FILL,WRAP));grow(root,scroll);
        if(tab==MODELS) models();
        else if(tab==CHAT) chat();
        else device();
        View line=new View(this);line.setBackgroundColor(LINE);
        put(root,line,FILL,1,0);
        LinearLayout nav=row();pad(nav,side,0);
        for(int i=0;i<3;i++) {
            final int dest=i;
            int color=i==tab?VIOLET:DIM;
            LinearLayout item=col();item.setGravity(Gravity.CENTER);pad(item,0,9);
            Art glyph=icon(Art.CHAT+i,color);
            pad(glyph,16,3);
            if (i==tab) glyph.setBackground(box(0xff302d4c,18,0));
            put(item,glyph,56,30,0);
            put(item,txt(TABS[i],12,color,true),WRAP,WRAP,4);
            click(item,()->show(dest));item.setSelected(i==tab);
            grow(nav,item);
        }
        add(root,nav,0);
    }
    private void heading(String title,String caption) {
        LinearLayout r=row();
        TextView h=txt(title,31,WHITE,true);h.setLetterSpacing(-.04f);grow(r,h);
        if(caption!=null)put(r,txt(caption,12,SUB,false),WRAP,WRAP,0);
        add(page,r,5);
    }
    private void models() {
        heading("Models",size(getFilesDir().getUsableSpace())+" free");
        Model best=ModelStore.ALL[0];
        FrameLayout hero=new FrameLayout(this);
        GradientDrawable backdrop=new GradientDrawable(GradientDrawable.Orientation.TL_BR,
                new int[]{0xff20223a,0xff2e2c58,0xff1d2032});
        backdrop.setCornerRadius(dp(24));backdrop.setStroke(dp(1),0xff43456c);
        hero.setClipToOutline(true);hero.setBackground(backdrop);
        hero.addView(icon(Art.GALLERY,WHITE),new FrameLayout.LayoutParams(FILL,dp(164)));
        LinearLayout front=col();pad(front,18,18);
        LinearLayout tagline=row();
        put(tagline,icon(Art.SPARK,VIOLET),16,16,0);gap(tagline,5);
        put(tagline,label("RECOMMENDED",VIOLET),WRAP,WRAP,0);
        add(front,tagline,0);
        TextView title=txt(best.name,screen()<340?22:25,WHITE,true);title.setLetterSpacing(-.03f);
        add(front,title,13);
        add(front,txt(metadata(best),14,0xffcfcee6,false),5);
        LinearLayout action=row();
        grow(action,modelButton(best,true));
        if(store.stored(best)>0 && downloading!=best){
            gap(action,8);
            put(action,round(Art.TRASH,"Delete "+best.name,false,()->erase(best)),44,44,0);
        }
        add(front,action,23);
        if(downloading==best) progress(front);
        hero.addView(front,new FrameLayout.LayoutParams(FILL,WRAP));add(page,hero,17);
        add(page,txt("More models",19,WHITE,true),23);
        for(int i=1;i<ModelStore.ALL.length;i++){
            Model m=ModelStore.ALL[i];
            LinearLayout card=col();pad(card,13,13);
            boolean current=m==selected;
            card.setBackground(box(PANEL,19,current?VIOLET:LINE));
            LinearLayout line=row();
            Art glyph=icon(Art.MINI+i-1,WHITE);
            glyph.setBackground(box(i==1?0xff1b3439:i==2?0xff302842:0xff392733,14,0));
            pad(glyph,3,3);
            int tile=screen()<345?39:46;
            put(line,glyph,tile,tile,0);gap(line,11);
            LinearLayout detail=col();
            add(detail,txt(m.name,screen()<345?15:16,WHITE,true),0);
            add(detail,txt(metadata(m),13,current?MINT:SUB,false),5);
            grow(line,detail);
            gap(line,3);
            put(line,modelButton(m,false),44,44,0);
            click(line,()->act(m));add(card,line,0);
            if (m.large) {
                LinearLayout note=row();put(note,txt("Experimental",12,PEACH,true),WRAP,WRAP,0);
                gap(note,7);grow(note,txt("Streams weights from storage",12,SUB,false));
                add(card,note,11);
            }
            if(m==downloading) progress(card);
            else if(store.stored(m)>0) {
                LinearLayout manage=row();
                grow(manage,txt(store.ready(m)?"Saved on this phone":size(store.stored(m))+" saved",12,SUB,false));
                TextView del=txt("Remove",13,PEACH,true);pad(del,7,9);click(del,()->erase(m));
                put(manage,del,WRAP,WRAP,0);add(card,manage,5);
            }
            add(page,card,11);
        }
        LinearLayout note=row();note.setGravity(Gravity.CENTER);
        put(note,icon(Art.LOCK,DIM),15,15,0);gap(note,6);
        put(note,txt("Chats stay on this phone",13,SUB,false),WRAP,WRAP,0);
        add(page,note,20);
    }
    private String metadata(Model m){
        return m==selected?"Selected  ·  "+size(m.bytes) : size(m.bytes)+"   ·   "+m.quant;
    }
    private View modelButton(Model m,boolean wide) {
        String title;
        int glyph;
        if (m==downloading) {title=pause?"Pausing…":"Pause download";glyph=Art.PAUSE;}
        else if(store.ready(m)) {title=m==selected?"Open chat":"Use model";glyph=m==selected?Art.CHECK:Art.ARROW;}
        else if (store.stored(m)>0) {title="Resume download";glyph=Art.DOWNLOAD;}
        else {title="Download model";glyph=Art.DOWNLOAD;}
        View button=wide?button(title,glyph,true,()->act(m)):round(glyph,title+" "+m.name,m==selected,()->act(m));
        if((downloading!=null && downloading!=m && !store.ready(m)) || (downloading==m && pause)) button.setAlpha(.5f);
        return button;
    }
    private void progress(LinearLayout card){
        transferBar=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);
        transferBar.setMax(1000);
        transferBar.setProgressTintList(android.content.res.ColorStateList.valueOf(VIOLET));
        put(card,transferBar,FILL,10,10);
        transferLabel=txt("",12,WHITE,false);add(card,transferLabel,3);
        updateProgress();
    }
    private void updateProgress(){
        if (transferLabel==null || downloading==null) return;
        int progress=(int)(1000*transferBytes/downloading.bytes);
        transferBar.setProgress(progress);
        transferLabel.setText((pause?"Pausing…":transferStage)+"  ·  "+size(transferBytes)+"   ("+(progress/10)+"%)");
    }
    private void act(Model m) {
        if (downloading==m){pause=true;updateProgress();return;}
        if (store.ready(m)) {
            if (running && selected!=m){say("Stop generation before switching models.");return;}
            if (selected!=m && (!turns.isEmpty() || !draft.isEmpty())) {
                new AlertDialog.Builder(this).setTitle("Switch to "+m.name+"?")
                   .setMessage("Switching models starts a new chat and clears your current messages.")
                   .setNegativeButton("Cancel",null)
                   .setPositiveButton("Switch",(d,w)->{clearChat();act(m);}).show();
                return;
            }
            if (selected!=m){
                selected=m;
                prefs.edit().putString("selected",m.id).apply();
                clearChat();resetResult();
            }
            show(CHAT);return;
        }
        if(downloading!=null){say("Pause the current download first.");return;}
        boolean resume=store.stored(m)>0;
        String msg=m.large?"This is the Q2_K version of the article’s model. The three files total 27.86 GB. Foldlight reads the lookup table and selected expert weights from storage as needed.\n\nGeneration can be slow on a 12 GB phone. You can choose Less RAM in Device.\n\n":"";
        msg+="Download "+size(m.bytes-store.stored(m))+" from Hugging Face over your current connection. Wi-Fi is recommended. Keep the app open or resume later.";
        new AlertDialog.Builder(this).setTitle(m.name).setMessage(msg).setNegativeButton("Cancel",null)
            .setPositiveButton(resume?"Resume":"Download",(d,w)->download(m)).show();
    }
    private void download(Model m) {
        if(downloading!=null) return;
        downloading=m;pause=false;transferStage="Preparing";transferBytes=store.stored(m);
        render();wake();
        transfers.execute(()->{
            String problem=null;
            try {
                store.download(m,(bytes,stage)->{
                    if (pause) return false;
                    runOnUiThread(()->{
                        if(!alive || m!=downloading) return;
                        transferBytes=bytes;transferStage=stage;updateProgress();
                    });
                    return true;
                });
            } catch(InterruptedIOException e){problem="paused";}
            catch(Exception e){problem=e.getMessage()==null?"Check your connection and resume.":e.getMessage();}
            String error=problem;
            runOnUiThread(()->{
                if(!alive) return;
                downloading=null;wake();
                if(error==null){
                    if(!running && (selected==null || (tab==MODELS && turns.isEmpty() && draft.isEmpty()))){act(m);return;}
                    say(m.name+" is ready.");
                } else if("paused".equals(error)) say("Paused. Tap download to resume.");
                else alert("Download stopped",error);
                if(tab==MODELS)render();
            });
        });
    }
    private void erase(Model m){
        if(downloading!=null || running){say("Pause the download or stop generation first.");return;}
        new AlertDialog.Builder(this).setTitle("Remove "+m.name+"?")
            .setMessage("This frees "+size(store.stored(m)+store.fastBytes(m))+" on this phone."+(m==selected?" The current chat will close.":""))
            .setNegativeButton("Cancel",null).setPositiveButton("Remove",(d,w)->{
                if(m==selected){selected=null;clearChat();resetResult();}
                try { store.delete(m); }catch(IOException e){say(e.getMessage());}
                if(selected==null) for(Model other:ModelStore.ALL) if(store.ready(other)){selected=other;break;}
                prefs.edit().putString("selected",selected==null?"":selected.id).apply();
                render();
            }).show();
    }
    private void bottom(){
        if (scroll!=null) scroll.post(()->{
            if(tab==CHAT && transcript!=null) scroll.scrollTo(0,page.getHeight());
        });
    }
    private void clearChat(){
        runner.release();
        turns.clear();footers.clear();draft="";
        if(composer!=null) composer.setText("");
        generated.reset();failure="";
    }
    private void resetResult(){
        sample.reset();measurements="";latestRate="";npuPassed=false;decodePassed=false;
        observed="";result="";status="";
        if (turns.size()%2==0 || running)failure="";
    }
    private void chat(){
        if(selected==null){
            gap(page,32);
            put(page,icon(Art.ORBIT,VIOLET),FILL,158,0);
            heading("Start a chat",null);
            add(page,txt("Choose a model to chat offline. Qwen3 1.7B is a good first choice.",16,SUB,false),10);
            add(page,button(downloading==null?"Choose a model":"View download",Art.MODELS,true,()->show(MODELS)),22);
            return;
        }
        LinearLayout title=row();
        TextView name=txt(selected.name,20,WHITE,true);
        put(title,name,WRAP,WRAP,0);
        put(title,icon(Art.DOWN,VIOLET),24,24,0);
        click(name,()->show(MODELS));click(title,()->show(MODELS));
        grow(title,new Space(this));
        Art create=icon(Art.CLEAR,VIOLET);pad(create,10,10);
        create.setContentDescription("New chat");
        click(create,()->{
            if(running){say("Stop generation first.");return;}
            if(turns.isEmpty()){clearChat();render();return;}
            new AlertDialog.Builder(this).setTitle("Start a new chat?").setMessage("This clears all messages in this chat.")
                .setNegativeButton("Cancel",null).setPositiveButton("New chat",(d,w)->{clearChat();render();}).show();
        });
        put(title,create,44,44,0);add(page,title,0);
        if(turns.isEmpty() && (!running || testing)) {
            grow(page,new Space(this));
            put(page,icon(Art.ORBIT,VIOLET),FILL,126,18);
            TextView greeting=txt("What’s on your mind?",25,WHITE,true);
            greeting.setLetterSpacing(-.035f);greeting.setGravity(Gravity.CENTER);add(page,greeting,10);
            TextView hint=txt("Private, on-device chat",14,SUB,false);
            hint.setGravity(Gravity.CENTER);add(page,hint,8);
            grow(page,new Space(this));
            for(String prompt:new String[]{"Why is the sky blue?","Give me three ideas for a short story."}) {
                LinearLayout example=row();pad(example,15,14);
                example.setBackground(box(PANEL,15,LINE));
                grow(example,txt(prompt,14,WHITE,false));put(example,icon(Art.ARROW,SUB),16,16,0);
                click(example,()->{if(!running){composer.setText(prompt);composer.setSelection(prompt.length());composer.requestFocus();}});
                add(page,example,9);
            }
        } else {
            transcript=col();add(page,transcript,3);
            for (int i=0;i<turns.size();i++){
                if(i%2==0){
                    LinearLayout out=row();out.setGravity(Gravity.END);
                    out.setPadding(dp(28),0,0,0);
                    TextView bubble=txt(turns.get(i),16,WHITE,false);
                    pad(bubble,16,12);bubble.setTextIsSelectable(true);
                    bubble.setBackground(box(0xff38345b,19,0));
                    put(out,bubble,WRAP,WRAP,0);add(transcript,out,16);
                } else answer(turns.get(i),footers.get(i/2));
            }
            if(turns.size()%2!=0) {
                answer(decoded(),running?status:failure);
                if(!running) {
                    replyMeta.setTextColor(PEACH);
                    LinearLayout row=row();
                    grow(row,button("Edit",Art.CLEAR,false,()->{
                        draft=turns.remove(turns.size()-1);composer.setText(draft);
                        generated.reset();failure="";render();composer.requestFocus();
                    }));
                    gap(row,8);
                    grow(row,button("Retry",Art.SEND,false,()->start(false)));
                    add(transcript,row,10);
                }
            }
            bottom();
        }
        LinearLayout dock=row();pad(dock,side,10);
        LinearLayout field=row();field.setBackground(box(PANEL,24,LINE));pad(field,6,6);
        composer=new EditText(this);
        composer.setTextColor(WHITE);composer.setHintTextColor(SUB);composer.setTextSize(16);
        composer.setBackground(null);pad(composer,10,4);composer.setMaxLines(5);
        composer.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_CAP_SENTENCES|InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        composer.setFilters(new InputFilter[]{new InputFilter.LengthFilter(8000)});
        composer.setText(draft);composer.setSelection(composer.length());
        composer.setHint(running?(testing?"Testing engine…":"Generating…"):turns.size()%2==1?"Edit or retry above":"Message Qwen");
        composer.setEnabled(!running && turns.size()%2==0);
        grow(field,composer);
        View send=round(running?Art.STOP:Art.SEND,running?"Stop":"Send",true,()->{
            if (running) {stop();return;}
            if(turns.size()%2!=0){say("Edit or retry the last message.");return;}
            String prompt=composer.getText().toString().trim();
            if(prompt.isEmpty()){composer.requestFocus();return;}
            turns.add(prompt);composer.setText("");start(false);
        });
        put(field,send,44,44,0);
        grow(dock,field);add(root,dock,0);
    }
    private void answer(String text,String detail){
        LinearLayout caption=row();put(caption,icon(Art.BRAND,VIOLET),21,21,0);gap(caption,6);
        put(caption,txt("Qwen",14,VIOLET,true),WRAP,WRAP,0);add(transcript,caption,21);
        replyText=txt("",16,WHITE,false);replyText.setText(ReplyFormat.style(text));replyText.setLineSpacing(dp(5),1);replyText.setTextIsSelectable(true);
        replyText.setVisibility(text.isEmpty()?View.GONE:View.VISIBLE);add(transcript,replyText,9);
        replyMeta=txt(detail,12,SUB,false);add(transcript,replyMeta,8);
    }
    private String decoded(){
        String text=new String(generated.toByteArray(),UTF_8);
        if (text.endsWith("\ufffd")) text=text.substring(0,text.length()-1);
        return text.trim();
    }
    private void start(boolean test){
        if(running || selected==null)return;
        if (getSystemService(PowerManager.class).getCurrentThermalStatus()>=PowerManager.THERMAL_STATUS_SEVERE){
            if(!test) {draft=turns.remove(turns.size()-1);if(composer!=null) composer.setText(draft);render();}
            alert("Phone is too warm","Let it cool down before using the model again.");return;
        }
        running=true;testing=test;resetResult();status="Starting engine…";
        if(!test) generated.reset();
        ArrayList<String> history=new ArrayList<>();
        if(test)history.add(selected.large
            ? "Explain how a rainbow forms after rain. Use at least one hundred words and no headings."
            : "Count from one to ten in English.");
        else history.addAll(turns.subList(Math.max(0,turns.size()-17),turns.size()));
        render();wake();
        runner.start(store.first(selected).getAbsolutePath(),npu,selected.large,history,
            test?(selected.large?64:24):(selected.large?prefs.getInt("limitLarge",Math.min(cap,256)):cap),
            selected.large?profile:0);
    }
    private void stop(){
        runner.release();
        onEvent(ERROR,"Stopped by you.".getBytes(UTF_8));
    }
    private void onEvent(int code, byte[] bytes) {
        if(!alive || !running)return;
        String value=new String(bytes,UTF_8);
        if(code==PIECE){
            if(testing)sample.write(bytes,0,bytes.length);
            else {
                generated.write(bytes,0,bytes.length);
                if(tab==CHAT && replyText!=null) {
                    boolean near=scroll.getScrollY()+scroll.getHeight()+dp(95)>=page.getHeight();
                    replyText.setVisibility(View.VISIBLE);replyText.setText(ReplyFormat.style(decoded()));
                    if(near) bottom();
                }
            }
            return;
        }
        if(code==STATUS){
            status=value;
            if(value.contains("tok/s"))latestRate=value;
        }
        if(code==VERIFIED){
            decodePassed=value.equals("HTP0_DECODE");
            npuPassed=decodePassed || value.equals("HTP0");
            observed=npuPassed?"Hexagon HTP0 + CPU":"CPU";
            status=observed+"  ·  Generating";
        }
        if(code==DONE || code==ERROR) {
            running=false;wake();
            if(code==DONE){
                String[] f=value.split(" ");
                String speed=f[1].equals("0.00")?"":f[1]+" tok/s  ·  ";
                if(testing && selected!=null && selected.large && (!npu || decodePassed)
                       && Integer.parseInt(f[0])>=16)
                    testedRates[npu?1:0][profile]=Float.parseFloat(f[1]);
                String note=f[4].equals("1")?"  ·  Limit reached":"";
                if(!f[3].equals("0") || (!testing && turns.size()>17))note+="\nUsing recent messages only";
                result=observed+"  ·  "+speed+f[0]+(f[0].equals("1")?" token":" tokens")+note;
                if(f.length>=13) {
                    measurements="Peak engine RAM  ·  "+f[5]+" MiB";
                    if(!f[6].equals("0"))measurements+="\nReused "+f[6]+" prompt tokens";
                    if(selected!=null && selected.large) {
                        result+="\n"+PROFILES[profile]+"  ·  "+f[5]+" MiB peak";
                        long requests=Long.parseLong(f[8]),reads=Long.parseLong(f[9]);
                        measurements+="\nExpert cache limit  ·  "+f[7]+" MiB";
                        if(requests>0) measurements+="\nExpert cache hits  ·  "+Math.round(100.0*(requests-reads)/requests)+"%";
                        measurements+="\nExpert reads  ·  "+f[10]+" MiB"+(f[11].equals("1")?" direct":" buffered");
                        if(f[12].equals("1"))measurements+="\nCache released under memory pressure";
                    }
                }
                status="First token in "+f[2]+" s after loading";
                if (!testing) {
                    turns.add(decoded());footers.add(result);
                    // Retain a bounded number of messages in memory.
                    if(turns.size()>80){turns.subList(0,2).clear();footers.remove(0);}
                    generated.reset();
                }
            } else {
                result=latestRate;status="";failure=value;
                if(!testing && !latestRate.isEmpty())failure+="\n"+latestRate;
            }
            boolean wasTest=testing;testing=false;
            if(tab==DEVICE || tab==CHAT)render();
            if(tab==MODELS || (wasTest && tab!=DEVICE)) say(code==DONE?"Finished. See Device for results.":failure);
            return;
        }
        if(tab==DEVICE && replyMeta!=null)replyMeta.setText(status);
        if(tab==CHAT && !testing && replyMeta!=null)replyMeta.setText(status);
    }
    private void switchEngine(boolean htp) {
        if (running){say("Stop generation to change engine.");return;}
        if(npu!=htp){runner.release();resetResult();npu=htp;prefs.edit().putBoolean("npu",npu).apply();render();}
    }
    private void profile(int which) {
        if(which==2 && profile!=2 && !running && !store.fastReady(selected)){
            new AlertDialog.Builder(this).setTitle("Use Fast mode?")
                .setMessage("The first run creates a 1.27 GB local cache. Keep 2.3 GB free. Fast mode uses lower precision and 4 of the usual 8 experts per layer, which can make answers less reliable. Your downloads stay unchanged.")
                .setNegativeButton("Cancel",null)
                .setPositiveButton("Use Fast",(d,w)->applyProfile(which)).show();
            return;
        }
        applyProfile(which);
    }
    private void applyProfile(int which) {
        if (running) {say("Stop generation to change mode.");return;}
        if (profile==which) return;
        int y=scroll.getScrollY();
        runner.release();resetResult();profile=which;
        prefs.edit().putInt("profile",profile).apply();
        render();scroll.post(()->scroll.scrollTo(0,y));
    }
    private void performance() {
        LinearLayout card=panel();
        add(card,txt("Qwen4 memory and speed",17,WHITE,true),0);
        LinearLayout options=row();
        for (int i=0;i<PROFILES.length;i++) {
            final int which=i;
            if(i>0)gap(options,5);
            grow(options,option(PROFILES[i],profile==i,()->profile(which)));
        }
        add(card,options,13);
        String hint=profile==0?"Uses all 8 selected experts. The cache adapts to available RAM.":
            profile==1?"Uses all 8 experts in smaller batches. Rereads their weights for each token, so replies can take longer.":
            "Experimental. Uses 4 experts and lower precision. Answers may be less accurate.";
        add(card,txt(hint,14,profile==2?PEACH:SUB,false),12);
        long bytes=store.fastBytes(selected);
        if(bytes>0 && !running) {
            TextView clear=txt("Clear Fast cache  ·  "+size(bytes),13,VIOLET,true);
            pad(clear,0,11);
            click(clear,()->{
                if(running){say("Stop generation first.");return;}
                runner.release();
                try {
                    store.clearFast(selected);
                    if(profile==2)applyProfile(0);else render();
                    say("Fast cache removed. The original model is still saved.");
                } catch(IOException ex) {say(ex.getMessage());}
            });
            add(card,clear,4);
        }
    }
    private void comparisons(){
        float[] rates=testedRates[npu?1:0];
        float scale=20f;
        int n=0;
        for(float r:rates)if(r>0){n++;scale=Math.max(scale,r);}
        if(n==0)return;
        LinearLayout card=panel();
        add(card,txt(npu?"Hexagon test speeds":"CPU test speeds",17,WHITE,true),0);
        add(card,txt("This session  ·  20 tok/s goal",13,SUB,false),5);
        for(int i=0;i<rates.length;i++){
            if(rates[i]<=0)continue;
            detail(card,PROFILES[i],String.format(Locale.US,"%.2f tok/s",rates[i]));
            LinearLayout track=row();
            track.setWeightSum(scale);track.setBackground(box(0xff323647,4,0));
            View bar=new View(this);bar.setBackground(box(i==profile?MINT:VIOLET,4,0));
            track.addView(bar,new LinearLayout.LayoutParams(0,FILL,rates[i]));
            track.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS);
            add(card,track,6);
        }
        if(n<PROFILES.length)
            add(card,txt("Select another mode and run the same test to compare.",13,SUB,false),13);
    }
    private LinearLayout panel(){
        LinearLayout card=col();card.setBackground(box(PANEL,19,LINE));pad(card,16,16);
        add(page,card,13);return card;
    }
    private TextView option(String name,boolean active,Runnable task){
        TextView choice=txt(name,14,active?INK:SUB,true);choice.setGravity(Gravity.CENTER);
        choice.setBackground(box(active?VIOLET:0xff232634,12,0));
        pad(choice,4,14);choice.setSelected(active);click(choice,task);return choice;
    }
    private void detail(LinearLayout card,String field,String value){
        LinearLayout r=row();
        put(r,txt(field,14,SUB,false),WRAP,WRAP,0);gap(r,12);
        TextView v=txt(value,14,WHITE,true);v.setGravity(Gravity.END);grow(r,v);add(card,r,13);
    }
    private void chooseLimit(boolean large, int value) {
        int old=scroll.getScrollY();
        if(large) prefs.edit().putInt("limitLarge",value).apply();
        else {cap=value;prefs.edit().putInt("limit",cap).apply();}
        render();scroll.post(()->scroll.scrollTo(0,old));
    }
    private void device(){
        heading("Device",null);
        LinearLayout engine=panel();
        add(engine,txt("Inference engine",17,WHITE,true),0);
        LinearLayout toggle=row();grow(toggle,option("Hexagon NPU",npu,()->switchEngine(true)));
        gap(toggle,6);grow(toggle,option("CPU",!npu,()->switchEngine(false)));add(engine,toggle,13);
        String hint=npu?"Uses the NPU for supported operations and the CPU for the rest. Test with a downloaded model.":"Runs the entire model on the CPU. No NPU offload is requested.";
        add(engine,txt(hint,14,SUB,false),13);
        if(selected!=null)add(engine,txt(selected.name,14,WHITE,true),14);
        if(npuPassed) {
            add(engine,txt("HTP0 matrix operation confirmed",14,MINT,true),10);
            add(engine,txt(decodePassed?"Detected during prompt and reply processing.":"Detected during prompt processing.",13,SUB,false),5);
        }
        if(!result.isEmpty())add(engine,txt(result,13,WHITE,true),7);
        String description=running?status:!failure.isEmpty()?failure:status.isEmpty()?(npu?"NPU unverified":"No test yet"):status;
        replyMeta=txt(description,13,failure.isEmpty()?SUB:PEACH,false);add(engine,replyMeta,7);
        if(selected==null)add(engine,button("Choose a model",Art.MODELS,true,()->show(MODELS)),14);
        else if(running) add(engine,button("Stop",Art.STOP,true,this::stop),14);
        else add(engine,button(npu?"Test NPU":"Test CPU",Art.CPU,true,()->start(true)),14);
        if(selected!=null && selected.large){performance();comparisons();}
        if(!measurements.isEmpty()){
            LinearLayout stats=panel();
            add(stats,txt("Last run",17,WHITE,true),0);
            TextView summary=txt(measurements,14,SUB,false);
            summary.setLineSpacing(dp(6),1);
            summary.setTextIsSelectable(true);
            add(stats,summary,10);
            add(stats,txt("Speed excludes the first token. Peak RAM covers the engine process since it started.",12,DIM,false),11);
            if(sample.size()>0 && selected!=null && selected.large){
                add(stats,txt("Test answer",14,WHITE,true),15);
                TextView reply=txt("",14,SUB,false);
                reply.setText(ReplyFormat.style(new String(sample.toByteArray(),UTF_8).replaceAll("\\uFFFD$","").trim()));
                reply.setTextIsSelectable(true);add(stats,reply,6);
            }
        }
        LinearLayout phone=panel();add(phone,txt("Hardware",17,WHITE,true),0);
        ActivityManager.MemoryInfo mem=new ActivityManager.MemoryInfo();
        getSystemService(ActivityManager.class).getMemoryInfo(mem);
        String chip=Build.SOC_MODEL;
        detail(phone,"Phone",Build.MODEL.startsWith("SM-F741")?"Galaxy Z Flip6":Build.MODEL);
        detail(phone,"Chip",chip==null||chip.isEmpty()?"Unknown":chip);
        detail(phone,"Available RAM",mem.availMem>0?size(mem.availMem):"Unavailable");
        detail(phone,"Free storage",size(getFilesDir().getUsableSpace()));
        LinearLayout setting=panel();add(setting,txt("Reply limit",17,WHITE,true),0);
        LinearLayout options=row();
        boolean large=selected!=null && selected.large;
        int limit=large?prefs.getInt("limitLarge",Math.min(256,cap)):cap;
        for(int n:large?new int[]{64,128,256}:new int[]{128,256,512}){
            if(options.getChildCount()>0) gap(options,6);
            grow(options,option(Integer.toString(n),limit==n,()->chooseLimit(large,n)));
        }
        add(setting,options,13);
        add(setting,txt(large?"Maximum tokens per Qwen4 answer. The speed test uses up to 64.":"Maximum tokens per Qwen3 answer.",13,SUB,false),11);
        add(page,txt("Network access is used for model downloads. Chats stay in memory and are cleared when you close the session.",13,SUB,false),20);
        TextView version=txt("Foldlight 1.1   ·   llama.cpp b13267   ·   Licenses",12,VIOLET,true);
        pad(version,0,13);click(version,this::licenses);add(page,version,5);
    }
    private void licenses(){
        try(InputStream in=getAssets().open("licenses.txt")){
            alert("Open source licenses",new String(in.readAllBytes(),UTF_8));
        }catch(IOException e){say("Could not read notices.");}
    }
}
