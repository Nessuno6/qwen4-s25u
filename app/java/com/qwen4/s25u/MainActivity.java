package com.qwen4.s25u;

import android.app.Activity;
import android.app.Dialog;
import android.content.Intent;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.StyleSpan;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.animation.LinearInterpolator;
import android.view.animation.PathInterpolator;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class MainActivity extends Activity {
    private static final int ENGINE_PORT = 18080;
    private static final PathInterpolator ONEUI_EASE = new PathInterpolator(0.22f, 0.25f, 0f, 1f);

    private static class ChatMsg {
        boolean isUser;
        String text;
        String stats; // e.g. "TTFT 1.4s · Read 18.2 t/s · Write 7.5 t/s · 164 tok · 23.2s"
        ChatMsg(boolean u, String t) { this(u, t, ""); }
        ChatMsg(boolean u, String t, String s) { isUser = u; text = t; stats = s == null ? "" : s; }
    }

    private static class ChatSession {
        long id;
        String title;
        List<ChatMsg> msgs = new ArrayList<>();
        ChatSession(long id, String title) { this.id = id; this.title = title; }
    }

    private FrameLayout rootLayout;
    private ScrollView scrollView;
    private LinearLayout chatColumn;
    private View topFadeView;
    private View bottomFadeView;
    private LinearLayout headerBar;
    private TextView titleView;
    private TextView statusView;
    private LinearLayout topActionPill;
    private TextView historyBtn;
    private TextView loadToggleBtn;
    private LinearLayout inputCapsule;
    private EditText inputEdit;
    private ImageButton sendBtn;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private Process engineProc;
    private volatile boolean engineReady = false;
    private volatile boolean loadingEngine = false;
    private volatile boolean generating = false;
    private volatile HttpURLConnection activeConn;

    private final int activeTopK = 8; // Always Full Top-8 for maximum intelligence
    private volatile boolean autoScroll = true;
    private volatile String pendingIntentPrompt = null;
    private int topInset = 0;
    private int bottomInset = 0;
    private boolean darkMode = false;

    private final List<ChatSession> sessions = new ArrayList<>();
    private ChatSession currentChat;

    private int colBg, colCard, colGlass, colGlassRim, colText, colSub, colAccent, colUserBubble;

    private int dp(float v) {
        return Math.round(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }

    private void resolveColors() {
        int night = getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;
        darkMode = (night == Configuration.UI_MODE_NIGHT_YES);
        // Exact One UI 9 neutral gray scale
        colBg         = darkMode ? Color.parseColor("#010102") : Color.parseColor("#F3F3F5");
        colCard       = darkMode ? Color.parseColor("#17171A") : Color.parseColor("#FCFCFF");
        colGlass      = darkMode ? Color.parseColor("#EB3A3A3D") : Color.parseColor("#EBFCFCFF");
        colGlassRim   = darkMode ? Color.parseColor("#1FFFFFFF") : Color.parseColor("#14000000");
        colText       = darkMode ? Color.parseColor("#FAFAFC") : Color.parseColor("#010102");
        colSub        = darkMode ? Color.parseColor("#99999E") : Color.parseColor("#636368");
        colAccent     = Color.parseColor("#387AFF");
        colUserBubble = darkMode ? Color.parseColor("#1E3A6E") : Color.parseColor("#E3EEFF");
    }

    private GradientDrawable pillBg(int fill, int stroke, int radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(radiusDp));
        if (stroke != 0) d.setStroke(Math.max(1, dp(0.5f)), stroke);
        return d;
    }

    private GradientDrawable edgeFade(boolean top) {
        int transparent = Color.argb(0, Color.red(colBg), Color.green(colBg), Color.blue(colBg));
        int solid = colBg;
        return new GradientDrawable(
                top ? GradientDrawable.Orientation.TOP_BOTTOM : GradientDrawable.Orientation.BOTTOM_TOP,
                new int[]{solid, solid, transparent});
    }

    private void attachRecoil(View v, final float scale) {
        v.setOnTouchListener((view, ev) -> {
            if (ev.getAction() == MotionEvent.ACTION_DOWN) {
                view.animate().scaleX(scale).scaleY(scale).setDuration(100)
                        .setInterpolator(new LinearInterpolator()).start();
            } else if (ev.getAction() == MotionEvent.ACTION_UP || ev.getAction() == MotionEvent.ACTION_CANCEL) {
                view.animate().scaleX(1f).scaleY(1f).setDuration(350)
                        .setInterpolator(ONEUI_EASE).start();
            }
            return false;
        });
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().setDecorFitsSystemWindows(false);
        resolveColors();
        loadHistoryFromDisk();
        if (sessions.isEmpty()) {
            currentChat = new ChatSession(System.currentTimeMillis(), "New chat");
            sessions.add(0, currentChat);
        } else {
            currentChat = sessions.get(0);
        }
        buildUi();
        renderCurrentChat();
        handlePromptIntent(getIntent());
        startEngineIfNeeded();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handlePromptIntent(intent);
    }

    private void handlePromptIntent(Intent intent) {
        if (intent == null) return;
        String p = intent.getStringExtra("prompt");
        if (p == null || p.trim().isEmpty()) return;
        intent.removeExtra("prompt");
        if (intent.getBooleanExtra("new_chat", false)) {
            startNewChat();
        }
        final String clean = p.trim();
        if (engineReady && !generating) {
            ui.post(() -> {
                inputEdit.setText(clean);
                onSendOrStop();
            });
        } else {
            pendingIntentPrompt = clean;
        }
    }

    @Override
    public void onConfigurationChanged(Configuration newConfig) {
        super.onConfigurationChanged(newConfig);
        resolveColors();
        applyThemeColors();
    }

    private void buildUi() {
        rootLayout = new FrameLayout(this);
        rootLayout.setBackgroundColor(colBg);

        // Full-bleed scrolling chat column with rock-solid smart auto-scroll (never fights user!)
        scrollView = new ScrollView(this);
        scrollView.setClipToPadding(false);
        scrollView.setVerticalScrollBarEnabled(false);
        scrollView.setDescendantFocusability(ViewGroup.FOCUS_BLOCK_DESCENDANTS);
        final float[] lastTouchY = {0f};
        scrollView.setOnTouchListener((v, ev) -> {
            if (ev.getAction() == MotionEvent.ACTION_DOWN) {
                lastTouchY[0] = ev.getY();
            } else if (ev.getAction() == MotionEvent.ACTION_MOVE) {
                if (ev.getY() - lastTouchY[0] > dp(8)) {
                    autoScroll = false; // User dragged down to scroll UP -> stop auto-scrolling immediately!
                }
                lastTouchY[0] = ev.getY();
            }
            return false;
        });
        scrollView.setOnScrollChangeListener((v, scrollX, scrollY, oldScrollX, oldScrollY) -> {
            View child = scrollView.getChildAt(0);
            if (child == null) return;
            int distFromBottom = child.getBottom() - (scrollY + scrollView.getHeight());
            if (scrollY < oldScrollY && distFromBottom > dp(32)) {
                autoScroll = false;
            } else if (distFromBottom <= dp(24)) {
                autoScroll = true;
            }
        });

        chatColumn = new LinearLayout(this);
        chatColumn.setOrientation(LinearLayout.VERTICAL);
        chatColumn.setPadding(dp(10), dp(96), dp(10), dp(96));
        scrollView.addView(chatColumn, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        rootLayout.addView(scrollView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        // One UI 9 Progressive Edge Fades (prevent text from colliding with floating header/input)
        topFadeView = new View(this);
        topFadeView.setBackground(edgeFade(true));
        FrameLayout.LayoutParams tfLp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(104));
        tfLp.gravity = Gravity.TOP;
        rootLayout.addView(topFadeView, tfLp);

        bottomFadeView = new View(this);
        bottomFadeView.setBackground(edgeFade(false));
        FrameLayout.LayoutParams bfLp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(92));
        bfLp.gravity = Gravity.BOTTOM;
        rootLayout.addView(bottomFadeView, bfLp);

        // Floating Top Bar (Compact 64dp header + detached 48dp glass action pill)
        headerBar = new LinearLayout(this);
        headerBar.setOrientation(LinearLayout.HORIZONTAL);
        headerBar.setGravity(Gravity.CENTER_VERTICAL);
        headerBar.setPadding(dp(16), dp(10), dp(12), dp(8));

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);

        titleView = new TextView(this);
        titleView.setText("Qwen4");
        titleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        titleView.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        titleView.setTextColor(colText);

        statusView = new TextView(this);
        statusView.setText("Starting engine...");
        statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        statusView.setTextColor(colSub);
        statusView.setSingleLine(true);

        titleCol.addView(titleView);
        titleCol.addView(statusView);
        headerBar.addView(titleCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        // Detached 48dp One UI 9 glass action pill (Chats | Unload)
        topActionPill = new LinearLayout(this);
        topActionPill.setOrientation(LinearLayout.HORIZONTAL);
        topActionPill.setGravity(Gravity.CENTER_VERTICAL);
        topActionPill.setPadding(dp(4), dp(4), dp(4), dp(4));
        topActionPill.setBackground(pillBg(colGlass, colGlassRim, 999));
        topActionPill.setElevation(darkMode ? 0f : dp(4));

        historyBtn = new TextView(this);
        historyBtn.setText("Chats");
        historyBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        historyBtn.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        historyBtn.setTextColor(colText);
        historyBtn.setGravity(Gravity.CENTER);
        historyBtn.setPadding(dp(12), 0, dp(10), 0);
        historyBtn.setOnClickListener(v -> showHistorySheet());
        attachRecoil(historyBtn, 0.96f);
        topActionPill.addView(historyBtn, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(40)));

        loadToggleBtn = new TextView(this);
        loadToggleBtn.setText("Unload");
        loadToggleBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        loadToggleBtn.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        loadToggleBtn.setTextColor(colAccent);
        loadToggleBtn.setGravity(Gravity.CENTER);
        loadToggleBtn.setPadding(dp(9), 0, dp(11), 0);
        loadToggleBtn.setOnClickListener(v -> toggleLoadUnload());
        attachRecoil(loadToggleBtn, 0.96f);
        topActionPill.addView(loadToggleBtn, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(40)));

        headerBar.addView(topActionPill, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(48)));

        FrameLayout.LayoutParams hdrLp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        hdrLp.gravity = Gravity.TOP;
        rootLayout.addView(headerBar, hdrLp);

        // Thumb-zone floating glass input capsule
        inputCapsule = new LinearLayout(this);
        inputCapsule.setOrientation(LinearLayout.HORIZONTAL);
        inputCapsule.setGravity(Gravity.CENTER_VERTICAL);
        inputCapsule.setPadding(dp(18), dp(6), dp(6), dp(6));
        inputCapsule.setBackground(pillBg(colGlass, colGlassRim, 999));
        inputCapsule.setElevation(darkMode ? 0f : dp(4));

        inputEdit = new EditText(this);
        inputEdit.setHint("Message Qwen4...");
        inputEdit.setHintTextColor(colSub);
        inputEdit.setTextColor(colText);
        inputEdit.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        inputEdit.setBackground(null);
        inputEdit.setMaxLines(4);
        inputEdit.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES | InputType.TYPE_TEXT_FLAG_MULTI_LINE);
        inputEdit.setImeOptions(EditorInfo.IME_ACTION_SEND);
        inputEdit.setOnEditorActionListener((v, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_SEND) {
                onSendOrStop();
                return true;
            }
            return false;
        });
        inputCapsule.addView(inputEdit, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        sendBtn = new ImageButton(this);
        sendBtn.setImageResource(R.drawable.oui_ic_foldable_send);
        sendBtn.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
        sendBtn.setColorFilter(Color.WHITE);
        sendBtn.setBackground(pillBg(colAccent, 0, 999));
        sendBtn.setContentDescription("Send");
        sendBtn.setOnClickListener(v -> onSendOrStop());
        attachRecoil(sendBtn, 0.96f);
        inputCapsule.addView(sendBtn, new LinearLayout.LayoutParams(dp(44), dp(44)));

        FrameLayout.LayoutParams inLp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        inLp.gravity = Gravity.BOTTOM;
        inLp.setMargins(dp(10), 0, dp(10), dp(8));
        rootLayout.addView(inputCapsule, inLp);

        // Edge-to-edge + keyboard IME insets
        rootLayout.setOnApplyWindowInsetsListener((v, insets) -> {
            topInset = insets.getInsets(WindowInsets.Type.statusBars()).top;
            int navBottom = insets.getInsets(WindowInsets.Type.navigationBars()).bottom;
            int imeBottom = insets.getInsets(WindowInsets.Type.ime()).bottom;
            bottomInset = Math.max(navBottom, imeBottom);

            headerBar.setPadding(dp(16), topInset + dp(10), dp(12), dp(8));

            FrameLayout.LayoutParams tf = (FrameLayout.LayoutParams) topFadeView.getLayoutParams();
            tf.height = topInset + dp(104);
            topFadeView.setLayoutParams(tf);

            FrameLayout.LayoutParams bf = (FrameLayout.LayoutParams) bottomFadeView.getLayoutParams();
            bf.height = bottomInset + dp(84);
            bottomFadeView.setLayoutParams(bf);

            FrameLayout.LayoutParams lp = (FrameLayout.LayoutParams) inputCapsule.getLayoutParams();
            lp.setMargins(dp(10), 0, dp(10), bottomInset + dp(8));
            inputCapsule.setLayoutParams(lp);

            chatColumn.setPadding(dp(10), topInset + dp(84), dp(10), bottomInset + dp(86));
            return insets;
        });

        setContentView(rootLayout);
    }

    private void applyThemeColors() {
        rootLayout.setBackgroundColor(colBg);
        topFadeView.setBackground(edgeFade(true));
        bottomFadeView.setBackground(edgeFade(false));
        titleView.setTextColor(colText);
        statusView.setTextColor(colSub);
        historyBtn.setTextColor(colText);
        topActionPill.setBackground(pillBg(colGlass, colGlassRim, 999));
        topActionPill.setElevation(darkMode ? 0f : dp(4));
        updateLoadButton();
        inputCapsule.setBackground(pillBg(colGlass, colGlassRim, 999));
        inputCapsule.setElevation(darkMode ? 0f : dp(4));
        inputEdit.setTextColor(colText);
        inputEdit.setHintTextColor(colSub);
        renderCurrentChat();
    }

    private CharSequence formatMarkdown(String raw) {
        String s = raw.replace("</br>", "\n").replace("<br>", "\n").replace("<br/>", "\n");
        SpannableStringBuilder sb = new SpannableStringBuilder();
        int i = 0, n = s.length();
        while (i < n) {
            if (i + 1 < n && s.charAt(i) == '*' && s.charAt(i + 1) == '*') {
                int end = s.indexOf("**", i + 2);
                if (end > i + 2) {
                    int start = sb.length();
                    sb.append(s, i + 2, end);
                    sb.setSpan(new StyleSpan(Typeface.BOLD), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                }
            }
            if (s.charAt(i) == '*' && (i == 0 || s.charAt(i - 1) != '*') && (i + 1 < n && s.charAt(i + 1) != ' ' && s.charAt(i + 1) != '*')) {
                int end = s.indexOf('*', i + 1);
                if (end > i + 1 && s.charAt(end - 1) != ' ' && s.indexOf('\n', i + 1) != end) {
                    int nl = s.indexOf('\n', i + 1);
                    if (nl < 0 || nl > end) {
                        int start = sb.length();
                        sb.append(s, i + 1, end);
                        sb.setSpan(new StyleSpan(Typeface.ITALIC), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                        i = end + 1;
                        continue;
                    }
                }
            }
            sb.append(s.charAt(i++));
        }
        return sb;
    }

    private void renderCurrentChat() {
        chatColumn.removeAllViews();
        if (currentChat.msgs.isEmpty()) {
            TextView tv = addBubble("Qwen4-35B-A3B + 20B Engram running locally on your Galaxy S25 Ultra.", false);
            tv.setTextColor(colSub);
        } else {
            for (ChatMsg m : currentChat.msgs) {
                addBubbleWithStats(m.text, m.isUser, m.stats);
            }
        }
        autoScroll = true;
        scrollView.post(() -> scrollToBottomSafe());
    }

    private void scrollToBottomSafe() {
        View child = scrollView.getChildAt(0);
        if (child != null) {
            int y = Math.max(0, child.getBottom() - scrollView.getHeight());
            scrollView.scrollTo(0, y);
        }
    }

    private TextView addBubble(String text, boolean isUser) {
        return addBubbleWithStats(text, isUser, "")[0];
    }

    private TextView[] addBubbleWithStats(String text, boolean isUser, String stats) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(isUser ? Gravity.END : Gravity.START);
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rlp.setMargins(0, dp(5), 0, dp(5));

        int maxW = Math.round(getResources().getDisplayMetrics().widthPixels * (isUser ? 0.80f : 0.94f));

        if (isUser) {
            TextView tv = new TextView(this);
            tv.setText(text);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
            tv.setLineSpacing(0f, 1.25f);
            tv.setTextColor(colText);
            tv.setTextIsSelectable(true);
            tv.setPadding(dp(16), dp(12), dp(16), dp(12));
            tv.setBackground(pillBg(colUserBubble, 0, 26));
            tv.setMaxWidth(maxW);
            row.addView(tv);
            chatColumn.addView(row, rlp);
            if (autoScroll) scrollView.post(() -> { if (autoScroll) scrollToBottomSafe(); });
            return new TextView[]{tv, null};
        }

        // Assistant card: flat 26dp One UI 9 container with body + subtle stats footer
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(16), dp(12), dp(16), dp(12));
        card.setBackground(pillBg(colCard, 0, 26));

        TextView tv = new TextView(this);
        tv.setText(formatMarkdown(text));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        tv.setLineSpacing(0f, 1.25f);
        tv.setTextColor(colText);
        tv.setTextIsSelectable(true);
        tv.setMaxWidth(maxW - dp(32));
        card.addView(tv);

        TextView statsTv = new TextView(this);
        statsTv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        statsTv.setTextColor(colSub);
        statsTv.setPadding(0, dp(6), 0, 0);
        if (stats != null && !stats.isEmpty()) {
            statsTv.setText(stats);
            statsTv.setVisibility(View.VISIBLE);
        } else {
            statsTv.setVisibility(View.GONE);
        }
        card.addView(statsTv);

        row.addView(card);
        chatColumn.addView(row, rlp);
        if (autoScroll) {
            scrollView.post(() -> {
                if (autoScroll) scrollToBottomSafe();
            });
        }
        return new TextView[]{tv, statsTv};
    }

    private void startNewChat() {
        stopGeneration();
        if (!currentChat.msgs.isEmpty()) {
            currentChat = new ChatSession(System.currentTimeMillis(), "New chat");
            sessions.add(0, currentChat);
            saveHistoryToDisk();
        }
        renderCurrentChat();
    }

    private void showHistorySheet() {
        Dialog dlg = new Dialog(this);
        dlg.requestWindowFeature(Window.FEATURE_NO_TITLE);
        if (dlg.getWindow() != null) {
            dlg.getWindow().setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            dlg.getWindow().setGravity(Gravity.BOTTOM);
        }

        LinearLayout sheet = new LinearLayout(this);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setPadding(dp(16), dp(18), dp(16), dp(18));
        sheet.setBackground(pillBg(colCard, 0, 26));

        LinearLayout topRow = new LinearLayout(this);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);
        topRow.setPadding(dp(4), 0, dp(4), dp(12));

        TextView heading = new TextView(this);
        heading.setText("Chats");
        heading.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        heading.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        heading.setTextColor(colText);
        topRow.addView(heading, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView newBtn = new TextView(this);
        newBtn.setText("+ New chat");
        newBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        newBtn.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        newBtn.setTextColor(Color.WHITE);
        newBtn.setPadding(dp(16), dp(8), dp(16), dp(8));
        newBtn.setBackground(pillBg(colAccent, 0, 999));
        newBtn.setOnClickListener(v -> {
            dlg.dismiss();
            startNewChat();
        });
        attachRecoil(newBtn, 0.96f);
        topRow.addView(newBtn);
        sheet.addView(topRow);

        ScrollView listScroll = new ScrollView(this);
        LinearLayout listCol = new LinearLayout(this);
        listCol.setOrientation(LinearLayout.VERTICAL);

        for (int i = 0; i < sessions.size(); i++) {
            final ChatSession s = sessions.get(i);
            LinearLayout item = new LinearLayout(this);
            item.setOrientation(LinearLayout.HORIZONTAL);
            item.setGravity(Gravity.CENTER_VERTICAL);
            item.setPadding(dp(14), dp(12), dp(8), dp(12));
            boolean isCurrent = (s.id == currentChat.id);
            item.setBackground(pillBg(isCurrent ? colUserBubble : colBg, 0, 18));
            LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            ilp.setMargins(0, dp(4), 0, dp(4));

            LinearLayout info = new LinearLayout(this);
            info.setOrientation(LinearLayout.VERTICAL);
            TextView t = new TextView(this);
            t.setText(s.title);
            t.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
            t.setTypeface(Typeface.create(Typeface.DEFAULT, isCurrent ? Typeface.BOLD : Typeface.NORMAL));
            t.setTextColor(colText);
            t.setSingleLine(true);

            TextView sub = new TextView(this);
            sub.setText(s.msgs.size() + " messages");
            sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            sub.setTextColor(colSub);

            info.addView(t);
            info.addView(sub);
            info.setOnClickListener(v -> {
                stopGeneration();
                currentChat = s;
                renderCurrentChat();
                dlg.dismiss();
            });
            item.addView(info, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            ImageButton del = new ImageButton(this);
            del.setImageResource(R.drawable.oui_fab_sys_close);
            del.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
            del.setColorFilter(colSub);
            del.setBackground(null);
            del.setContentDescription("Delete chat");
            del.setOnClickListener(v -> {
                sessions.remove(s);
                if (s.id == currentChat.id) {
                    if (sessions.isEmpty()) {
                        currentChat = new ChatSession(System.currentTimeMillis(), "New chat");
                        sessions.add(currentChat);
                    } else {
                        currentChat = sessions.get(0);
                    }
                    renderCurrentChat();
                }
                saveHistoryToDisk();
                dlg.dismiss();
                showHistorySheet();
            });
            item.addView(del, new LinearLayout.LayoutParams(dp(38), dp(38)));
            listCol.addView(item, ilp);
        }

        listScroll.addView(listCol);
        int maxH = Math.round(getResources().getDisplayMetrics().heightPixels * 0.55f);
        sheet.addView(listScroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        listScroll.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, Math.min(maxH, dp(72) * Math.max(2, sessions.size()))));

        FrameLayout wrap = new FrameLayout(this);
        wrap.setPadding(dp(10), 0, dp(10), dp(12));
        wrap.addView(sheet, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        dlg.setContentView(wrap);
        if (dlg.getWindow() != null) {
            dlg.getWindow().setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        }
        dlg.show();
    }

    private File historyFile() {
        return new File(getFilesDir(), "chats.json");
    }

    private void saveHistoryToDisk() {
        try {
            JSONArray arr = new JSONArray();
            for (ChatSession s : sessions) {
                if (s.msgs.isEmpty() && s.id != currentChat.id) continue;
                JSONObject o = new JSONObject();
                o.put("id", s.id);
                o.put("title", s.title);
                JSONArray ma = new JSONArray();
                for (ChatMsg m : s.msgs) {
                    JSONObject mo = new JSONObject();
                    mo.put("u", m.isUser);
                    mo.put("t", m.text);
                    if (m.stats != null && !m.stats.isEmpty()) mo.put("s", m.stats);
                    ma.put(mo);
                }
                o.put("msgs", ma);
                arr.put(o);
            }
            try (FileOutputStream fos = new FileOutputStream(historyFile())) {
                fos.write(arr.toString().getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception ignored) {}
    }

    private void loadHistoryFromDisk() {
        sessions.clear();
        File f = historyFile();
        if (!f.exists()) return;
        try (FileInputStream fis = new FileInputStream(f)) {
            byte[] data = new byte[(int) f.length()];
            int got = fis.read(data);
            if (got <= 0) return;
            JSONArray arr = new JSONArray(new String(data, 0, got, StandardCharsets.UTF_8));
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                ChatSession s = new ChatSession(o.optLong("id", System.currentTimeMillis() + i),
                        o.optString("title", "Chat"));
                JSONArray ma = o.optJSONArray("msgs");
                if (ma != null) {
                    for (int j = 0; j < ma.length(); j++) {
                        JSONObject mo = ma.getJSONObject(j);
                        s.msgs.add(new ChatMsg(mo.optBoolean("u"), mo.optString("t"), mo.optString("s", "")));
                    }
                }
                sessions.add(s);
            }
        } catch (Exception ignored) {}
    }

    private void stopGeneration() {
        generating = false;
        HttpURLConnection c = activeConn;
        if (c != null) {
            new Thread(() -> {
                try { c.disconnect(); } catch (Exception ignored) {}
            }).start();
        }
        updateSendButton();
    }

    private void updateSendButton() {
        ui.post(() -> {
            if (generating) {
                sendBtn.setImageResource(R.drawable.oui_fab_sys_close);
                sendBtn.setBackground(pillBg(Color.parseColor("#E53935"), 0, 999));
                sendBtn.setContentDescription("Stop");
            } else {
                sendBtn.setImageResource(R.drawable.oui_ic_foldable_send);
                sendBtn.setBackground(pillBg(colAccent, 0, 999));
                sendBtn.setContentDescription("Send");
            }
        });
    }

    private File findModelDir() {
        File internal = getFilesDir();
        File extRoot = getExternalFilesDir(null);
        // Auto-import any staged model files from external dir into fast raw-F2FS internal storage
        if (internal != null) {
            File oldDenseQ3 = new File(internal, "qwen4_dense_q3.bin");
            if (oldDenseQ3.exists()) oldDenseQ3.delete();
        }
        if (internal != null && extRoot != null) {
            String[] staged = {
                "qwen4_mtp_dense.bin", "qwen4_mtp_experts.bin",
                "qwen4_experts_q3.bin", "qwen4_experts.bin"
            };
            for (String fname : staged) {
                File src = new File(extRoot, fname);
                File dst = new File(internal, fname);
                if (src.exists() && (!dst.exists() || dst.length() != src.length())) {
                    final String label = fname;
                    ui.post(() -> statusView.setText("Importing " + label + "..."));
                    try (FileInputStream in = new FileInputStream(src);
                         FileOutputStream out = new FileOutputStream(dst)) {
                        byte[] buf = new byte[4 * 1024 * 1024];
                        int r;
                        while ((r = in.read(buf)) > 0) out.write(buf, 0, r);
                        src.delete();
                    } catch (Exception ignored) {}
                }
            }
        }
        if (internal != null && new File(internal, "qwen4_dense.bin").exists()) return internal;
        File ext = new File(extRoot, "qwen4");
        if (new File(ext, "qwen4_dense.bin").exists()) return ext;
        if (extRoot != null && new File(extRoot, "qwen4_dense.bin").exists()) return extRoot;
        return internal != null ? internal : ext;
    }

    private boolean checkHealth() {
        HttpURLConnection conn = null;
        try {
            conn = (HttpURLConnection) new URL("http://127.0.0.1:" + ENGINE_PORT + "/health").openConnection();
            conn.setConnectTimeout(400);
            conn.setReadTimeout(400);
            return conn.getResponseCode() == 200;
        } catch (Exception e) {
            return false;
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    private void updateLoadButton() {
        ui.post(() -> {
            if (loadingEngine) {
                loadToggleBtn.setText("...");
                loadToggleBtn.setTextColor(colSub);
                loadToggleBtn.setEnabled(false);
            } else if (engineReady) {
                loadToggleBtn.setText("Unload");
                loadToggleBtn.setTextColor(Color.parseColor("#E53935"));
                loadToggleBtn.setEnabled(true);
            } else {
                loadToggleBtn.setText("Load");
                loadToggleBtn.setTextColor(colAccent);
                loadToggleBtn.setEnabled(true);
            }
        });
    }

    private void toggleLoadUnload() {
        if (loadingEngine) return;
        if (engineReady || (engineProc != null && engineProc.isAlive())) {
            unloadEngine();
        } else {
            startEngineIfNeeded();
        }
    }

    private void unloadEngine() {
        stopGeneration();
        engineReady = false;
        loadingEngine = false;
        Process p = engineProc;
        engineProc = null;
        if (p != null) {
            try { p.destroyForcibly(); } catch (Exception ignored) {}
        }
        ui.post(() -> statusView.setText("Unloaded · Tap Load to start"));
        updateLoadButton();
    }

    private void startEngineIfNeeded() {
        if (loadingEngine) return;
        loadingEngine = true;
        updateLoadButton();
        new Thread(() -> {
            if (checkHealth()) {
                engineReady = true;
                loadingEngine = false;
                ui.post(() -> statusView.setText("Ready · On-device Qwen4-35B"));
                updateLoadButton();
                return;
            }
            File modelDir = findModelDir();
            if (!new File(modelDir, "qwen4_dense.bin").exists()) {
                loadingEngine = false;
                ui.post(() -> statusView.setText("Model not found in " + modelDir.getAbsolutePath()));
                updateLoadButton();
                return;
            }
            try {
                String libDir = getApplicationInfo().nativeLibraryDir;
                String binPath = libDir + "/libqwen4_engine.so";
                ui.post(() -> statusView.setText("Loading Qwen4-35B weights..."));

                ProcessBuilder pb = new ProcessBuilder(
                        binPath,
                        "--dir", modelDir.getAbsolutePath(),
                        "--serve", String.valueOf(ENGINE_PORT),
                        "--max-tokens", "512",
                        "--temp", "0.3"
                );
                Map<String, String> env = pb.environment();
                env.put("LD_LIBRARY_PATH", "/system/lib64:/vendor/lib64:" + libDir);
                env.put("ADSP_LIBRARY_PATH", libDir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp");
                pb.redirectErrorStream(true);
                engineProc = pb.start();

                new Thread(() -> {
                    try (BufferedReader br = new BufferedReader(new InputStreamReader(engineProc.getInputStream()))) {
                        while (br.readLine() != null) {}
                    } catch (Exception ignored) {}
                }).start();

                for (int i = 0; i < 60; i++) {
                    Thread.sleep(500);
                    if (checkHealth()) {
                        engineReady = true;
                        loadingEngine = false;
                        ui.post(() -> {
                            statusView.setText("Ready · On-device Qwen4-35B");
                            if (pendingIntentPrompt != null && !generating) {
                                String pp = pendingIntentPrompt;
                                pendingIntentPrompt = null;
                                inputEdit.setText(pp);
                                onSendOrStop();
                            }
                        });
                        updateLoadButton();
                        return;
                    }
                    if (engineProc == null || !engineProc.isAlive()) {
                        loadingEngine = false;
                        ui.post(() -> statusView.setText("Engine stopped"));
                        updateLoadButton();
                        return;
                    }
                }
                loadingEngine = false;
                ui.post(() -> statusView.setText("Engine startup timed out"));
                updateLoadButton();
            } catch (Exception e) {
                loadingEngine = false;
                ui.post(() -> statusView.setText("Start error: " + e.getMessage()));
                updateLoadButton();
            }
        }).start();
    }

    private String buildMultiTurnBody() {
        StringBuilder sb = new StringBuilder();
        int start = Math.max(0, currentChat.msgs.size() - 10);
        for (int i = start; i < currentChat.msgs.size(); i++) {
            ChatMsg m = currentChat.msgs.get(i);
            sb.append('\u001E').append(m.isUser ? "user" : "assistant").append('\u001F').append(m.text);
        }
        return sb.toString();
    }

    private void onSendOrStop() {
        if (generating) {
            stopGeneration();
            return;
        }
        String prompt = inputEdit.getText().toString().trim();
        if (prompt.isEmpty() || !engineReady) return;
        inputEdit.setText("");

        if (currentChat.msgs.isEmpty()) {
            chatColumn.removeAllViews();
            currentChat.title = prompt.length() > 36 ? prompt.substring(0, 36) + "…" : prompt;
        }
        currentChat.msgs.add(new ChatMsg(true, prompt));
        final ChatMsg replyMsg = new ChatMsg(false, "");
        currentChat.msgs.add(replyMsg);
        saveHistoryToDisk();

        autoScroll = true;
        addBubble(prompt, true);
        final TextView[] pair = addBubbleWithStats("...", false, "");
        final TextView replyView = pair[0];
        final TextView statsView = pair[1];
        replyView.setTextIsSelectable(false); // Prevent TextView focus-scroll yank while streaming!
        generating = true;
        updateSendButton();
        statusView.setText("Reading prompt...");

        // Serialize turns BEFORE the empty assistant placeholder
        final StringBuilder payloadSb = new StringBuilder();
        int end = currentChat.msgs.size() - 1;
        int start = Math.max(0, end - 10);
        for (int i = start; i < end; i++) {
            ChatMsg m = currentChat.msgs.get(i);
            payloadSb.append('\u001E').append(m.isUser ? "user" : "assistant").append('\u001F').append(m.text);
        }
        final byte[] body = payloadSb.toString().getBytes(StandardCharsets.UTF_8);

        new Thread(() -> {
            HttpURLConnection conn = null;
            StringBuilder sb = new StringBuilder();
            String readTps = "--";
            String writeTps = "--";
            int promptToks = 0;
            int genToks = 0;
            final long tStart = System.nanoTime();
            long tFirstTok = 0;
            long tThinkStart = 0;
            long thinkMs = 0;
            boolean inThink = false;
            try {
                conn = (HttpURLConnection) new URL("http://127.0.0.1:" + ENGINE_PORT + "/chat?k=" + activeTopK).openConnection();
                activeConn = conn;
                conn.setRequestMethod("POST");
                conn.setDoOutput(true);
                conn.setConnectTimeout(5000);
                conn.setReadTimeout(120000);
                conn.setRequestProperty("Content-Type", "text/plain; charset=utf-8");
                conn.setFixedLengthStreamingMode(body.length);
                try (OutputStream os = conn.getOutputStream()) {
                    os.write(body);
                    os.flush();
                }

                try (BufferedReader br = new BufferedReader(
                        new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
                    String line;
                    while (generating && (line = br.readLine()) != null) {
                        if (line.startsWith("P:")) {
                            String[] parts = line.substring(2).split(",");
                            if (parts.length >= 1) readTps = parts[0];
                            if (parts.length >= 2) try { promptToks = Integer.parseInt(parts[1]); } catch (Exception ignored) {}
                            double ttftNow = (System.nanoTime() - tStart) / 1e9;
                            final String rStat = String.format("TTFT %.2fs · Read %s t/s", ttftNow, readTps);
                            ui.post(() -> statusView.setText(rStat));
                        } else if (line.startsWith("D:")) {
                            String[] parts = line.substring(2).split(",");
                            if (parts.length >= 1) writeTps = parts[0];
                            if (parts.length >= 2) try { genToks = Integer.parseInt(parts[1]); } catch (Exception ignored) {}
                            double ttftSec = (tFirstTok > 0 ? (tFirstTok - tStart) : (System.nanoTime() - tStart)) / 1e9;
                            final String dStat = String.format("TTFT %.2fs · Read %s · Write %s t/s", ttftSec, readTps, writeTps);
                            ui.post(() -> statusView.setText(dStat));
                        } else if (line.startsWith("T:\"") && line.endsWith("\"")) {
                            if (tFirstTok == 0) tFirstTok = System.nanoTime();
                            String piece = unescapeJson(line.substring(3, line.length() - 1));
                            sb.append(piece);
                            final String cur = sb.toString();
                            if (!inThink && cur.contains("<think>")) {
                                inThink = true;
                                tThinkStart = System.nanoTime();
                            }
                            if (inThink && cur.contains("</think>")) {
                                inThink = false;
                                thinkMs = (System.nanoTime() - tThinkStart) / 1_000_000L;
                            }
                            replyMsg.text = cur;
                            ui.post(() -> {
                                replyView.setText(formatMarkdown(cur));
                                if (autoScroll) {
                                    scrollView.post(() -> {
                                        if (autoScroll) scrollToBottomSafe();
                                    });
                                }
                            });
                        }
                    }
                }
            } catch (Exception e) {
                if (generating) {
                    final String msg = sb.length() > 0 ? sb.toString() : ("Error: " + e.getMessage());
                    replyMsg.text = msg;
                    ui.post(() -> replyView.setText(msg));
                }
            } finally {
                activeConn = null;
                if (conn != null) conn.disconnect();
                generating = false;
                if (inThink && tThinkStart > 0) thinkMs = (System.nanoTime() - tThinkStart) / 1_000_000L;
                double totalSec = (System.nanoTime() - tStart) / 1e9;
                double ttftSec = (tFirstTok > 0 ? (tFirstTok - tStart) : (System.nanoTime() - tStart)) / 1e9;
                StringBuilder st = new StringBuilder();
                st.append(String.format("TTFT %.2fs · Read %s t/s · Write %s t/s", ttftSec, readTps, writeTps));
                if (thinkMs > 0) st.append(String.format(" · Think %.1fs", thinkMs / 1000.0));
                if (genToks > 0) st.append(String.format(" · %d tok · %.1fs", genToks, totalSec));
                final String finalStats = st.toString();
                final int finalGen = genToks;
                final String finalHeader = String.format("TTFT %.2fs · Write %s t/s · %d tok", ttftSec, writeTps, finalGen);
                replyMsg.stats = finalStats;
                ui.post(() -> {
                    replyView.setTextIsSelectable(true);
                    if (statsView != null && finalGen > 0) {
                        statsView.setText(finalStats);
                        statsView.setVisibility(View.VISIBLE);
                    }
                    if (finalGen > 0) {
                        statusView.setText(finalHeader);
                    }
                });
                saveHistoryToDisk();
                updateSendButton();
            }
        }).start();
    }

    private static String unescapeJson(String s) {
        StringBuilder out = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                char n = s.charAt(++i);
                if (n == 'n') out.append('\n');
                else if (n == 'r') out.append('\r');
                else if (n == 't') out.append('\t');
                else out.append(n);
            } else {
                out.append(c);
            }
        }
        return out.toString();
    }

    @Override
    protected void onDestroy() {
        saveHistoryToDisk();
        stopGeneration();
        if (engineProc != null) {
            engineProc.destroy();
            engineProc = null;
        }
        super.onDestroy();
    }
}
