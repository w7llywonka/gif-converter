package app.foldlight;

import android.content.Context;
import android.graphics.*;
import android.view.View;
import static java.lang.Math.*;

/** Native, resolution-independent artwork and controls. */
final class Art extends View {
    static final int BRAND=0, DOWNLOAD=1, CPU=2, CHAT=3, MODELS=4, DEVICE=5,
        ARROW=6, TRASH=7, PAUSE=8, CHECK=9, SEND=10, STOP=11, CLEAR=12, LOCK=13,
        DOWN=14, SPARK=15, ORBIT=16, MINI=17, BIG=18, LAB=19, GALLERY=20;
    private final int type, color;
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path path = new Path();
    Art(Context c, int type, int color) {
        super(c);
        this.type=type;
        this.color=color;
        p.setStrokeJoin(Paint.Join.ROUND);
        p.setStrokeCap(Paint.Cap.ROUND);
    }
    private void trace(Canvas c,float... pts) {
        path.reset();
        path.moveTo(pts[0],pts[1]);
        for (int i=2;i<pts.length;i+=2) path.lineTo(pts[i],pts[i+1]);
        c.drawPath(path,p);
    }
    private void prism(Canvas c,int col,float... pts) {
        p.setStyle(Paint.Style.FILL);
        p.setColor(col);
        trace(c,pts);
    }
    private void stroke(Canvas c,float x,float y,float x2,float y2) { c.drawLine(x,y,x2,y2,p); }
    @Override protected void onDraw(Canvas c) {
        float w=getWidth(), h=getHeight(), size=min(w-getPaddingLeft()-getPaddingRight(),h-getPaddingTop()-getPaddingBottom());
        if (size<=0) return;
        c.save();
        p.setShader(null);
        p.setColor(color);
        p.setStyle(Paint.Style.STROKE);
        if(type==ORBIT || type == GALLERY || type>=MINI) {
            float scale=(type==GALLERY? min(h*1.15f,w*.57f) : size) / 100f;
            c.translate(type==GALLERY?w-scale*37:w/2f, type==GALLERY?min(h*.46f,scale*49):h/2f);
            c.scale(scale,scale);
            wave(c);
            c.restore();
            return;
        }
        c.translate((w-size)/2,(h-size)/2);
        c.scale(size/24,size/24);
        p.setStrokeWidth(1.75f);
        switch (type) {
            case BRAND:
                prism(c,0xff766ee7,1,14,12,8,23,14,12,21);
                prism(c,0xffaa9eff,1,10,12,4,23,10,12,16);
                prism(c,0xffd6d5ff,1,10,12,4,12,10,1,15);
                prism(c,0xff89ecff,12,10,23,5,23,10,12,16); break;
            case DOWNLOAD:
                trace(c,5,15,5,19,19,19,19,15); trace(c,7.5f,10,12,14.5f,16.5f,10);
                stroke(c,12,4,12,14); break;
            case DEVICE: case CPU:
                c.drawRoundRect(5,5,19,19,3,3,p);
                c.drawRoundRect(9,9,15,15,1,1,p);
                for (int a=0;a<4;a++) {
                    for(int x=9;x<=15;x+=6) stroke(c,x,2,x,5);
                    c.rotate(90,12,12);
                }
                break;
            case CHAT:
                path.reset();path.moveTo(8,19);path.lineTo(3.5f,21);path.lineTo(3.5f,8);
                path.quadTo(3.5f,4,8,4);path.lineTo(16,4);path.quadTo(20.5f,4,20.5f,8);
                path.lineTo(20.5f,15);path.quadTo(20.5f,19,16,19);path.close();c.drawPath(path,p);
                stroke(c,8,10,16,10);stroke(c,8,14,13,14);break;
            case MODELS: trace(c,2,7.5f,12,2.5f,22,7.5f,12,12.5f,2,7.5f);
                trace(c,2,12,12,17,22,12);trace(c,2,16.5f,12,21.5f,22,16.5f);break;
            case ARROW: trace(c,9,5,16,12,9,19);break;
            case DOWN: trace(c,6,9,12,15,18,9);break;
            case TRASH: trace(c,5,6,6.5f,21,17.5f,21,19,6);stroke(c,3,6,21,6);
                trace(c,9,5,9,3,15,3,15,5);stroke(c,10,10,10,16);stroke(c,14,10,14,16);break;
            case PAUSE: p.setStrokeWidth(3);stroke(c,8,6,8,18);stroke(c,16,6,16,18);break;
            case CHECK: trace(c,4,12,10,18,20,6);break;
            case SEND: trace(c,5,11,12,4,19,11);stroke(c,12,5,12,20);break;
            case STOP: p.setStyle(Paint.Style.FILL);c.drawRoundRect(5,5,19,19,2,2,p);break;
            case CLEAR: trace(c,12,4,5,4,4,5,4,19,5,20,19,20,20,19,20,12);
                trace(c,10,11,18,3,21,6,13,14,9,15,10,11);break;
            case LOCK: c.drawRoundRect(5,10,19,21,3,3,p);c.drawArc(8,3,16,15,180,180,false,p);
                stroke(c,12,14,12,16);break;
            case SPARK: trace(c,11,3,13.5f,10.5f,21,13,13.5f,15.5f,11,23,8.5f,15.5f,1,13,8.5f,10.5f,11,3);
                stroke(c,19,2,19,7);stroke(c,16.5f,4.5f,21.5f,4.5f);break;
        }
        c.restore();
    }
    private void wave(Canvas c) {
        boolean feature=type==GALLERY || type==ORBIT;
        int a=type==LAB?0xffffb476:type==MINI?0xff5de1bf:0xff7ceaff;
        int b=type==LAB?0xffff7897:type==MINI?0xff549dfb:0xff8c65ff;
        if(type==BIG) {a=0xffe1a7ff;b=0xff9370fa;}
        int count=feature?52:14;
        c.rotate(type==MINI?25:type==BIG?-8:type==LAB?12:-24);
        if (feature) {
            p.setStyle(Paint.Style.FILL);
            p.setShader(new RadialGradient(0,0,56,0x755752db,0x005752db,Shader.TileMode.CLAMP));
            c.drawCircle(0,0,56,p);
            p.setStyle(Paint.Style.STROKE);
        }
        p.setShader(new LinearGradient(0,-46,0,44,new int[]{a,feature?0xff9f9aff:a,b},
            null,Shader.TileMode.CLAMP));
        p.setStrokeWidth(feature?.44f:1.85f);
        p.setAlpha(feature?202:241);
        for(int i=0;i<count;i++) {
            double f=i/(count-1.0);
            path.reset();
            for(int j=0;j<=110;j++) {
                double t=j*PI/55;
                double r=1 + 0.12*cos(3*t+f*3) + .08*sin(2*t-5*f);
                double x=32*r*cos(t), y=14*r*sin(t);
                double twist=(f-.5)*2.8;
                float px=(float)(x*cos(twist)-y*sin(twist)+33*(f-.5));
                float py=(float)(x*sin(twist)+y*cos(twist)+7*sin(2*PI*f));
                if (j==0) path.moveTo(px,py); else path.lineTo(px,py);
            }
            path.close();c.drawPath(path,p);
        }
        p.setShader(null);
        p.setAlpha(255);
    }
}
