"""
实时字幕翻译
把电脑正在播放的声音（英语 / 日语 / 韩语）实时识别并翻译成中文，以悬浮字幕显示在屏幕上。
适用于任何播放器、浏览器、直播或语音直播软件——它抓取的是系统输出的声音。

操作：
  左键拖动      移动字幕窗口
  滚轮          调整字号
  Ctrl+滚轮     调整窗口宽度
  右键          菜单（识别语言、翻译引擎、显示原文、暂停、退出…）
"""
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
from collections import deque
from math import gcd

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
LOG_PATH = os.path.join(HERE, "error.log")
SR = 16000  # Whisper 需要 16kHz

DEFAULT_CONFIG = {
    "model": "small",            # tiny / base / small / medium / large-v3（越大越准越慢）
    "device": "cpu",             # 有 NVIDIA 显卡可改为 "cuda"
    "compute_type": "int8",      # cuda 时可用 "float16"
    "cpu_threads": 0,            # 0 = 自动
    "language": "auto",          # auto / en / ja / ko
    "translator": "google",      # google（免费，可能被限流） / claude（需 API Key）
    "claude_model": "claude-opus-5-5",   # 右键菜单可改为 Haiku 5.5（更快）/ Sonnet 5.5
    "anthropic_api_key": "",     # 可在右键菜单里填写；config.json 不会上传到 GitHub
    "translate_partial": True,   # 说话过程中也先给出临时翻译
    "show_original": True,
    "font_size": 24,
    "width_ratio": 0.7,
    "opacity": 0.82,
    "history_lines": 2,
    "max_segment_seconds": 8,
    "silence_seconds": 0.7,
}

LANG_NAMES = {"auto": "自动检测", "en": "英语", "ja": "日语", "ko": "韩语"}
ALLOWED_LANGS = ("en", "ja", "ko")

# Whisper 在静音/音乐时常见的“幻听”句子
HALLUCINATION_RE = re.compile(
    r"(thank(s| you) for watching|please subscribe|like and subscribe|"
    r"ご視聴ありがとうございました|チャンネル登録|おやすみなさい。?$|"
    r"시청해\s*주셔서\s*감사합니다|구독과\s*좋아요|"
    r"字幕|subtitles? by|amara\.org|MBC\s*뉴스)",
    re.IGNORECASE,
)


def log_error(msg):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except Exception:
        pass


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                cfg.update(json.load(f))
        except Exception as e:
            log_error(f"config.json 读取失败: {e}")
    save_config(cfg)
    return cfg


def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log_error(f"config.json 保存失败: {e}")


# ---------------------------------------------------------------- 音频采集
class LoopbackCapture:
    """用 WASAPI loopback 抓取默认扬声器正在播放的声音。"""

    def __init__(self):
        self.q = queue.Queue()
        self.pa = None
        self.stream = None
        self.device_name = ""
        self.rate = 48000
        self.channels = 2

    def start(self):
        import pyaudiowpatch as pyaudio

        self._pyaudio = pyaudio
        self.pa = pyaudio.PyAudio()
        wasapi = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        dev = self.pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if not dev.get("isLoopbackDevice"):
            for lb in self.pa.get_loopback_device_info_generator():
                if dev["name"] in lb["name"]:
                    dev = lb
                    break
            else:
                raise RuntimeError("找不到默认扬声器的 loopback 设备")
        self.rate = int(dev["defaultSampleRate"])
        self.channels = max(1, int(dev["maxInputChannels"]))
        self.device_name = dev["name"].replace(" [Loopback]", "")
        self.stream = self.pa.open(
            format=pyaudio.paFloat32,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=int(self.rate * 0.05),
            stream_callback=self._callback,
        )
        self.stream.start_stream()

    def _callback(self, in_data, frame_count, time_info, status):
        data = np.frombuffer(in_data, dtype=np.float32)
        if self.channels > 1:
            data = data.reshape(-1, self.channels).mean(axis=1)
        self.q.put(data.copy())
        return (None, self._pyaudio.paContinue)

    def stop(self):
        try:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
        except Exception:
            pass
        try:
            if self.pa:
                self.pa.terminate()
        except Exception:
            pass
        self.stream = None
        self.pa = None

    def read_all(self, timeout=0.2):
        """取出队列中所有音频，转成 16kHz 单声道。"""
        chunks = []
        try:
            chunks.append(self.q.get(timeout=timeout))
            while True:
                chunks.append(self.q.get_nowait())
        except queue.Empty:
            pass
        if not chunks:
            return None
        raw = np.concatenate(chunks)
        if self.rate == SR:
            return raw.astype(np.float32)
        from scipy.signal import resample_poly

        g = gcd(self.rate, SR)
        return resample_poly(raw, SR // g, self.rate // g).astype(np.float32)


# ---------------------------------------------------------------- 翻译
class RateLimited(Exception):
    pass


CLAUDE_MODELS = {
    "claude-haiku-5-5": "Claude Haiku 5.5（最快、最便宜）",
    "claude-sonnet-5-5": "Claude Sonnet 5.5（更通顺）",
    "claude-opus-5-5": "Claude Opus 5.5（最准）",
}
# 这些模型支持服务端拒答兜底（server-side fallbacks）
FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5")


class Translator(threading.Thread):
    GOOGLE_PARTIAL_GAP = 3.0   # Google：临时翻译至少间隔 3 秒，避免被限流
    CLAUDE_PARTIAL_GAP = 1.2

    def __init__(self, cfg, ui_q):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.ui_q = ui_q
        self.final_q = queue.Queue()
        self.pending = deque(maxlen=3)  # 限流期间等待翻译的整句（只留最近 3 句）
        self.partial = None  # (text, lang)，只保留最新一条
        self.partial_lock = threading.Lock()
        self.last_request = 0.0
        self.context = deque(maxlen=4)
        self.running = True
        self._claude = None
        self._claude_key = None
        self.google_backoff = 0.0
        self.google_blocked_until = 0.0
        self.claude_blocked_until = 0.0
        self._notice = ""

    # ---------- 对外接口
    def add_final(self, line_id, text, lang):
        self.final_q.put((line_id, text, lang))

    def set_partial(self, text, lang):
        with self.partial_lock:
            self.partial = (text, lang) if text else None

    def notice(self, text):
        if text != self._notice:
            self._notice = text
            self.ui_q.put(("notice", text))

    # ---------- 选择引擎
    def api_key(self):
        return (self.cfg.get("anthropic_api_key") or "").strip() or os.environ.get("ANTHROPIC_API_KEY", "")

    def engine(self):
        """本次实际使用的引擎：claude / google。"""
        if self.cfg.get("translator") == "claude":
            if not self.api_key():
                self.notice("已选 Claude 但还没填 API Key，暂用 Google 翻译（右键 → 设置 Claude API Key）")
                return "google"
            if time.time() >= self.claude_blocked_until:
                return "claude"
        return "google"

    def blocked_for(self, engine):
        until = self.google_blocked_until if engine == "google" else self.claude_blocked_until
        return max(0.0, until - time.time())

    def translate(self, text, lang, engine=None):
        engine = engine or self.engine()
        self.last_request = time.time()
        if engine == "claude":
            try:
                return self._translate_claude(text, lang)
            except Exception as e:  # Key 无效、限流、网络错误：这一句改用 Google
                log_error(f"Claude 翻译失败，改用 Google: {e!r}")
        return self._translate_google(text, lang)

    # ---------- Google
    def _translate_google(self, text, lang):
        import urllib.error
        import urllib.parse
        import urllib.request

        if self.blocked_for("google"):
            raise RateLimited("google")
        src = lang if lang in ALLOWED_LANGS else "auto"
        data = urllib.parse.urlencode({"client": "gtx", "sl": src, "tl": "zh-CN", "dt": "t", "q": text})
        req = urllib.request.Request(
            "https://translate.googleapis.com/translate_a/single",
            data=data.encode("utf-8"),
            headers={"User-Agent": "Mozilla/5.0",
                     "Content-Type": "application/x-www-form-urlencoded;charset=utf-8"},
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                result = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                # 被限流：暂停一段时间（30 秒起，每次翻倍，最多 5 分钟）
                self.google_backoff = min(300.0, max(30.0, self.google_backoff * 2))
                self.google_blocked_until = time.time() + self.google_backoff
                log_error(f"Google 翻译限流，暂停 {self.google_backoff:.0f} 秒")
                raise RateLimited("google")
            raise
        self.google_backoff = 0.0
        return "".join(part[0] for part in (result[0] or []) if part and part[0])

    # ---------- Claude
    def _translate_claude(self, text, lang):
        import anthropic

        key = self.api_key()
        if self._claude is None or key != self._claude_key:
            self._claude = anthropic.Anthropic(api_key=key, max_retries=1, timeout=20.0)
            self._claude_key = key
        model = self.cfg.get("claude_model", "claude-opus-5-5")
        ctx = "\n".join(self.context)
        prompt = (
            (f"前文（仅供参考，不要翻译）：\n{ctx}\n\n" if ctx else "")
            + f"需要翻译的字幕（{LANG_NAMES.get(lang, '外语')}）：\n{text}"
        )
        params = dict(
            model=model,
            max_tokens=2000,
            output_config={"effort": "low"},  # 字幕翻译不需要深度思考，低 effort 出字更快
            system=(
                "你是视频/直播的实时字幕翻译。把用户给出的字幕翻译成自然、口语化的简体中文。"
                "语音识别结果可能有错字或不完整，请按最合理的意思翻译。"
                "只输出译文本身，不要解释、不要加引号。"
            ),
            messages=[{"role": "user", "content": prompt}],
        )
        try:
            if model in FALLBACK_MODELS:
                resp = self._claude.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
            else:
                resp = self._claude.messages.create(**params)
        except anthropic.AuthenticationError:
            self.claude_blocked_until = time.time() + 60
            self.notice("Claude API Key 无效，暂用 Google 翻译（右键 → 设置 Claude API Key）")
            raise
        except anthropic.PermissionDeniedError:
            self.claude_blocked_until = time.time() + 60
            self.notice("这个 API Key 没有权限使用所选模型，暂用 Google 翻译")
            raise
        except anthropic.RateLimitError as e:
            wait = float(e.response.headers.get("retry-after") or 20)
            self.claude_blocked_until = time.time() + wait
            self.notice(f"Claude 请求过快或额度不足，{wait:.0f} 秒内暂用 Google 翻译")
            raise
        if resp.stop_reason == "refusal":
            return self._translate_google(text, lang)
        self.notice("")
        return "".join(b.text for b in resp.content if b.type == "text").strip()

    # ---------- 主循环
    def run(self):
        while self.running:
            try:
                self.pending.append(self.final_q.get(timeout=0.15))
                while True:
                    self.pending.append(self.final_q.get_nowait())
            except queue.Empty:
                pass

            if not self.pending:
                self._maybe_partial()
                continue

            engine = self.engine()
            left = self.blocked_for("google") if engine == "google" else 0
            if left:
                self.notice(f"Google 翻译被限流，约 {left:.0f} 秒后自动恢复并补上译文"
                            "（换成 Claude 可避免：右键 → 翻译引擎）")
                continue
            line_id, text, lang = self.pending[0]
            try:
                zh = self.translate(text, lang, engine)
            except RateLimited:
                continue  # 句子留在 pending 里，恢复后再翻
            except Exception as e:
                log_error(f"翻译失败: {e!r}")
                zh = "（翻译失败：网络异常）"
            self.pending.popleft()
            if engine == "google" and self.cfg.get("translator") != "claude":
                self.notice("")
            self.context.append(text)
            self.ui_q.put(("translated", line_id, zh))

    def _maybe_partial(self):
        if not self.cfg.get("translate_partial", True):
            return
        engine = self.engine()
        if engine == "google" and self.blocked_for("google"):
            return
        gap = self.GOOGLE_PARTIAL_GAP if engine == "google" else self.CLAUDE_PARTIAL_GAP
        if time.time() - self.last_request < gap:
            return
        with self.partial_lock:
            item, self.partial = self.partial, None
        if not item:
            return
        text, lang = item
        try:
            zh = self.translate(text, lang, engine)
            self.ui_q.put(("partial_zh", text, zh))
        except Exception as e:
            log_error(f"临时翻译失败: {e!r}")


# ---------------------------------------------------------------- 语音识别
class Engine(threading.Thread):
    def __init__(self, cfg, ui_q):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.ui_q = ui_q
        self.running = True
        self.paused = False
        self.reconnect_requested = False
        self.capture = None
        self.model = None
        self.cur_lang = None
        self.next_id = 0
        self.translator = Translator(cfg, ui_q)

    def ui(self, *msg):
        self.ui_q.put(msg)

    def run(self):
        try:
            self._run()
        except Exception as e:
            log_error(traceback.format_exc())
            self.ui("status", f"出错了：{e}（详见 error.log）")

    def _open_capture(self):
        if self.capture:
            self.capture.stop()
        self.capture = LoopbackCapture()
        self.capture.start()
        self.ui("status", f"正在监听：{self.capture.device_name}　｜　右键打开菜单")

    def _run(self):
        self.ui("status", f"正在加载语音识别模型「{self.cfg['model']}」…（首次运行需下载，请稍候）")
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            self.cfg["model"],
            device=self.cfg.get("device", "cpu"),
            compute_type=self.cfg.get("compute_type", "int8"),
            cpu_threads=int(self.cfg.get("cpu_threads", 0)),
        )
        self.translator.start()
        self._open_capture()

        buf = np.zeros(0, dtype=np.float32)
        new_since_run = 0
        last_audio = time.time()
        has_pending_text = False

        while self.running:
            if self.reconnect_requested:
                self.reconnect_requested = False
                buf = np.zeros(0, dtype=np.float32)
                try:
                    self._open_capture()
                except Exception as e:
                    self.ui("status", f"音频设备连接失败：{e}")

            audio = self.capture.read_all(timeout=0.2)
            if self.paused:
                buf = np.zeros(0, dtype=np.float32)
                continue
            now = time.time()
            if audio is not None and len(audio):
                buf = np.concatenate([buf, audio])
                new_since_run += len(audio)
                last_audio = now

            silence_s = float(self.cfg.get("silence_seconds", 0.7))
            tail = buf[-int(silence_s * SR):]
            silent_tail = (now - last_audio > silence_s) or (
                len(tail) >= int(silence_s * SR) * 0.9 and np.sqrt(np.mean(tail ** 2)) < 0.004
            )
            too_long = len(buf) >= float(self.cfg.get("max_segment_seconds", 8)) * SR

            if len(buf) < int(0.4 * SR):
                if silent_tail and not has_pending_text:
                    buf = buf[-int(0.2 * SR):]
                continue
            # 节流：新音频不足 0.5 秒且不是句尾，就不重复识别
            if new_since_run < int(0.5 * SR) and not (silent_tail and has_pending_text) and not too_long:
                continue

            new_since_run = 0
            segs, lang = self._transcribe(buf)

            if not segs:
                has_pending_text = False
                self.ui("partial", "")
                self.translator.set_partial("", None)
                if silent_tail or too_long:
                    buf = buf[-int(0.3 * SR):]
                if now - last_audio > 10:
                    self.cur_lang = None  # 长时间无声后重新检测语言
                continue

            if silent_tail:
                self._commit(" ".join(s.text.strip() for s in segs), lang)
                buf = np.zeros(0, dtype=np.float32)
                has_pending_text = False
                self.ui("partial", "")
                self.translator.set_partial("", None)
                continue

            if len(segs) >= 2 or too_long:
                keep_from = segs[-1].start if len(segs) >= 2 else None
                done = segs[:-1] if keep_from is not None else segs
                self._commit(" ".join(s.text.strip() for s in done), lang)
                if keep_from is not None:
                    buf = buf[int(keep_from * SR):]
                    segs = segs[-1:]
                else:
                    buf = np.zeros(0, dtype=np.float32)
                    segs = []

            partial = " ".join(s.text.strip() for s in segs).strip()
            has_pending_text = bool(partial)
            self.ui("partial", partial)
            self.translator.set_partial(partial, lang)

    def _transcribe(self, audio):
        setting = self.cfg.get("language", "auto")
        lang = setting if setting in ALLOWED_LANGS else self.cur_lang
        kwargs = dict(
            beam_size=1,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300),
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        segments, info = self.model.transcribe(audio, language=lang, **kwargs)
        if lang is None:
            # 自动检测：只在 英/日/韩 中选
            probs = dict(info.all_language_probs or [])
            best = max(ALLOWED_LANGS, key=lambda l: probs.get(l, 0.0))
            if best != info.language:
                segments, info = self.model.transcribe(audio, language=best, **kwargs)
            lang = best
            if len(audio) > 1.5 * SR:
                self.cur_lang = best
        segs = [s for s in segments if self._keep(s)]
        return segs, lang

    @staticmethod
    def _keep(s):
        t = s.text.strip()
        if not t:
            return False
        if s.no_speech_prob > 0.7 and s.avg_logprob < -0.8:
            return False
        if s.avg_logprob < -1.2:
            return False
        if len(t) < 60 and HALLUCINATION_RE.search(t):
            return False
        if re.fullmatch(r"[\W_]+", t):
            return False
        return True

    def _commit(self, text, lang):
        text = text.strip()
        if not text:
            return
        line_id = self.next_id
        self.next_id += 1
        self.ui("final", line_id, text, lang)
        self.translator.add_final(line_id, text, lang)

    def stop(self):
        self.running = False
        self.translator.running = False
        if self.capture:
            self.capture.stop()


# ---------------------------------------------------------------- 悬浮字幕窗口
class Overlay:
    BG = "#101014"

    def __init__(self, cfg):
        import tkinter as tk
        import tkinter.font as tkfont

        self.tk = tk
        self.tkfont = tkfont
        self.cfg = cfg
        self.ui_q = queue.Queue()
        self.engine = Engine(cfg, self.ui_q)

        self.lines = deque(maxlen=int(cfg.get("history_lines", 2)))  # [id, orig, zh]
        self.partial = ""
        self.partial_zh = ("", "")
        self.status = "启动中…"
        self.notice = ""  # 翻译服务的提示（限流、缺少 API Key 等），问题解决前一直显示

        self.root = tk.Tk()
        self.root.title("实时字幕翻译")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", float(cfg.get("opacity", 0.82)))
        self.root.configure(bg=self.BG)

        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.width = int(sw * float(cfg.get("width_ratio", 0.7)))
        self.x = int(cfg.get("x", (sw - self.width) // 2))
        self.bottom = int(cfg.get("bottom", sh - int(sh * 0.08)))

        self.body = tk.Frame(self.root, bg=self.BG, padx=18, pady=10)
        self.body.pack(fill="both", expand=True)

        self._build_menu()
        self.root.bind_all("<ButtonPress-1>", self._drag_start)
        self.root.bind_all("<B1-Motion>", self._drag_move)
        self.root.bind_all("<ButtonRelease-1>", lambda e: self._save_pos())
        self.root.bind_all("<Button-3>", self._show_menu)
        self.root.bind_all("<MouseWheel>", self._wheel)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

        self.render()
        self.engine.start()
        self.root.after(50, self._poll)

    # ---------- 菜单
    def _build_menu(self):
        tk = self.tk
        m = tk.Menu(self.root, tearoff=0)
        self.lang_var = tk.StringVar(value=self.cfg.get("language", "auto"))
        lm = tk.Menu(m, tearoff=0)
        for code in ("auto", "en", "ja", "ko"):
            lm.add_radiobutton(label=LANG_NAMES[code], value=code, variable=self.lang_var,
                               command=self._set_lang)
        m.add_cascade(label="识别语言", menu=lm)

        self.tr_var = tk.StringVar(value=self.cfg.get("translator", "google"))
        tm = tk.Menu(m, tearoff=0)
        tm.add_radiobutton(label="Google 翻译（免费，可能被限流）", value="google", variable=self.tr_var,
                           command=self._set_translator)
        tm.add_radiobutton(label="Claude（更通顺、更稳定，需 API Key）", value="claude", variable=self.tr_var,
                           command=self._set_translator)
        m.add_cascade(label="翻译引擎", menu=tm)

        self.model_var = tk.StringVar(value=self.cfg.get("claude_model", "claude-opus-5-5"))
        cm = tk.Menu(m, tearoff=0)
        for mid, label in CLAUDE_MODELS.items():
            cm.add_radiobutton(label=label, value=mid, variable=self.model_var, command=self._set_model)
        m.add_cascade(label="Claude 模型", menu=cm)
        m.add_command(label="设置 Claude API Key…", command=self._set_key)

        self.orig_var = tk.BooleanVar(value=self.cfg.get("show_original", True))
        m.add_checkbutton(label="显示原文", variable=self.orig_var, command=self._toggle_orig)
        self.partial_var = tk.BooleanVar(value=self.cfg.get("translate_partial", True))
        m.add_checkbutton(label="边说边译（临时翻译）", variable=self.partial_var,
                          command=self._toggle_partial)
        m.add_separator()
        m.add_command(label="暂停 / 继续", command=self._toggle_pause)
        m.add_command(label="清空字幕", command=self._clear)
        m.add_command(label="重新连接音频设备（换了耳机/音箱时）", command=self._reconnect)
        m.add_separator()
        m.add_command(label="退出", command=self.quit)
        self.menu = m

    def _show_menu(self, e):
        self.menu.tk_popup(e.x_root, e.y_root)

    def _set_lang(self):
        self.cfg["language"] = self.lang_var.get()
        self.engine.cur_lang = None
        save_config(self.cfg)

    def _set_translator(self):
        v = self.tr_var.get()
        self.cfg["translator"] = v
        save_config(self.cfg)
        if v == "claude" and not self.engine.translator.api_key():
            self._set_key()
        elif v == "google":
            self.engine.translator.notice("")

    def _set_model(self):
        self.cfg["claude_model"] = self.model_var.get()
        save_config(self.cfg)

    def _set_key(self):
        from tkinter import simpledialog

        self.root.attributes("-topmost", False)  # 让输入框显示在字幕窗口上面
        try:
            key = simpledialog.askstring(
                "Claude API Key",
                "粘贴你的 Anthropic API Key（sk-ant-…）。\n"
                "在 console.anthropic.com → API Keys 创建。\n"
                "Key 只保存在本机的 config.json 里。留空则清除。",
                parent=self.root, show="*")
        finally:
            self.root.attributes("-topmost", True)
        if key is None:  # 点了取消
            return
        self.cfg["anthropic_api_key"] = key.strip()
        if key.strip():
            self.cfg["translator"] = "claude"
            self.tr_var.set("claude")
        save_config(self.cfg)
        tr = self.engine.translator
        tr.claude_blocked_until = 0.0
        tr.notice("")

    def _toggle_orig(self):
        self.cfg["show_original"] = self.orig_var.get()
        save_config(self.cfg)
        self.render()

    def _toggle_partial(self):
        self.cfg["translate_partial"] = self.partial_var.get()
        save_config(self.cfg)

    def _toggle_pause(self):
        self.engine.paused = not self.engine.paused
        self.partial = ""
        self.status = "已暂停（右键 → 暂停/继续）" if self.engine.paused else "继续监听"
        self.render()

    def _clear(self):
        self.lines.clear()
        self.partial = ""
        self.render()

    def _reconnect(self):
        self.engine.reconnect_requested = True

    # ---------- 交互
    def _drag_start(self, e):
        self._dx = e.x_root - self.root.winfo_x()
        self._dy = e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        self.x = e.x_root - self._dx
        y = e.y_root - self._dy
        self.bottom = y + self.root.winfo_height()
        self.root.geometry(f"+{self.x}+{y}")

    def _save_pos(self):
        self.cfg["x"], self.cfg["bottom"] = self.x, self.bottom
        save_config(self.cfg)

    def _wheel(self, e):
        step = 1 if e.delta > 0 else -1
        if e.state & 0x0004:  # Ctrl：调整宽度
            sw = self.root.winfo_screenwidth()
            r = min(1.0, max(0.25, float(self.cfg.get("width_ratio", 0.7)) + step * 0.05))
            self.cfg["width_ratio"] = round(r, 2)
            center = self.x + self.width // 2
            self.width = int(sw * r)
            self.x = center - self.width // 2
        else:
            self.cfg["font_size"] = min(60, max(12, int(self.cfg.get("font_size", 24)) + step * 2))
        save_config(self.cfg)
        self.render()

    # ---------- 渲染
    def _poll(self):
        changed = False
        try:
            while True:
                msg = self.ui_q.get_nowait()
                kind = msg[0]
                if kind == "status":
                    self.status = msg[1]
                elif kind == "final":
                    _, line_id, text, lang = msg
                    zh = self.partial_zh[1] if self.partial_zh[0] and self.partial_zh[0] in text else ""
                    self.lines.append([line_id, text, zh, True])  # True = 译文待更新
                    self.status = ""
                elif kind == "translated":
                    _, line_id, zh = msg
                    for ln in self.lines:
                        if ln[0] == line_id:
                            ln[2], ln[3] = zh, False
                elif kind == "partial":
                    self.partial = msg[1]
                    if msg[1]:
                        self.status = ""
                elif kind == "notice":
                    self.notice = msg[1]
                elif kind == "partial_zh":
                    self.partial_zh = (msg[1], msg[2])
                changed = True
        except queue.Empty:
            pass
        if changed:
            self.render()
        self.root.after(50, self._poll)

    def render(self):
        tk = self.tk
        for w in self.body.winfo_children():
            w.destroy()
        fs = int(self.cfg.get("font_size", 24))
        wrap = self.width - 40
        zh_font = ("Microsoft YaHei UI", fs, "bold")
        orig_font = ("Segoe UI", max(10, int(fs * 0.6)))
        show_orig = self.cfg.get("show_original", True)

        def add(text, font, fg):
            tk.Label(self.body, text=text, font=font, fg=fg, bg=self.BG, wraplength=wrap,
                     justify="center").pack(fill="x")

        for _, orig, zh, pending in self.lines:
            if show_orig:
                add(orig, orig_font, "#9aa0aa")
            add(zh or "…", zh_font, "#c8c8c8" if pending else "#ffffff")

        if self.partial:
            if show_orig:
                add(self.partial, orig_font, "#6f7580")
            pz = self.partial_zh[1] if self.partial_zh[0] and (
                self.partial.startswith(self.partial_zh[0][:10])) else ""
            if pz:
                add(pz, zh_font, "#e0c070")

        if self.notice:
            add(self.notice, ("Microsoft YaHei UI", 11), "#ffb347")
        if self.status:
            add(self.status, ("Microsoft YaHei UI", 11), "#7fb0ff")
        if not self.lines and not self.partial and not self.status:
            add("（等待声音…）", ("Microsoft YaHei UI", 11), "#555b66")

        self.root.update_idletasks()
        h = self.body.winfo_reqheight()
        self.root.geometry(f"{self.width}x{h}+{self.x}+{self.bottom - h}")

    def quit(self):
        self.engine.stop()
        self.root.destroy()

    def mainloop(self):
        self.root.mainloop()


def main():
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    cfg = load_config()
    if "--test" in sys.argv:
        return selftest(cfg)
    Overlay(cfg).mainloop()


def selftest(cfg):
    """命令行自检：录 5 秒系统声音并识别、翻译。"""
    cap = LoopbackCapture()
    cap.start()
    print("监听设备:", cap.device_name, cap.rate, "Hz", cap.channels, "ch")
    time.sleep(5)
    audio = cap.read_all(timeout=0.5)
    cap.stop()
    n = 0 if audio is None else len(audio)
    print(f"采集到 {n / SR:.1f} 秒音频, RMS={0 if not n else float(np.sqrt(np.mean(audio ** 2))):.4f}")
    if n:
        from faster_whisper import WhisperModel

        e = Engine(cfg, queue.Queue())
        e.model = WhisperModel(cfg["model"], device=cfg["device"], compute_type=cfg["compute_type"])
        t = time.time()
        segs, lang = e._transcribe(audio)
        text = " ".join(s.text.strip() for s in segs)
        print(f"识别({lang}, {time.time() - t:.1f}s):", text)
        if text:
            print("翻译:", e.translator.translate(text, lang))


if __name__ == "__main__":
    main()
