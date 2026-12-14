package app.foldlight;

import android.graphics.Typeface;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.ForegroundColorSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;

/** A small, non-HTML renderer. Text from the model never loads external content. */
final class ReplyFormat {
    private static final int SPAN = Spanned.SPAN_EXCLUSIVE_EXCLUSIVE;

    static CharSequence style(String text) {
        SpannableStringBuilder out = new SpannableStringBuilder();
        boolean code = false;
        for (String line : text.split("\n", -1)) {
            if (line.startsWith("```")) { code = !code; continue; }
            int start = out.length();
            if(code) {
                out.append(line);
                if(out.length()>start) out.setSpan(new TypefaceSpan("monospace"),start,out.length(),SPAN);
            } else {
                boolean heading = line.matches("^#{1,6} .+");
                if(heading) line=line.substring(line.indexOf(' ')+1);
                if(line.startsWith("- ") || line.startsWith("* ")) line="•  "+line.substring(2);
                int i=0;
                while(i<line.length()) {
                    String mark = line.startsWith("**",i) ? "**" : line.charAt(i)=='`' ? "`" : "";
                    int after=i+mark.length();
                    int end=mark.isEmpty() ? -1 : line.indexOf(mark,after);
                    if(end<=after) {out.append(line.charAt(i++));continue;}
                    int begin=out.length();
                    out.append(line,after,end);
                    if(mark.length()==2)out.setSpan(new StyleSpan(Typeface.BOLD),begin,out.length(),SPAN);
                    else {
                        out.setSpan(new TypefaceSpan("monospace"),begin,out.length(),SPAN);
                        out.setSpan(new ForegroundColorSpan(MainActivity.VIOLET),begin,out.length(),SPAN);
                    }
                    i=end+mark.length();
                }
                if(heading && out.length()>start)out.setSpan(new StyleSpan(Typeface.BOLD),start,out.length(),SPAN);
            }
            out.append('\n');
        }
        if(out.length()>0)out.delete(out.length()-1,out.length());
        return out;
    }
}
