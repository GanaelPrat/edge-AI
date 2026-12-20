import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime

for _sp in glob.glob("/app/.cache/.venv/lib/python*/site-packages"):
    if _sp not in sys.path:
        sys.path.insert(0, _sp)

PKG_DIR = "/app/.cache/site-packages"
os.makedirs(PKG_DIR, exist_ok=True)
if PKG_DIR not in sys.path:
    sys.path.append(PKG_DIR)


def _clean_duplicate_cv2():
    # Use the UNO Q container's pre-installed headless cv2 instead of PyPI opencv-python
    for _p in glob.glob(os.path.join(PKG_DIR, "cv2*")) + glob.glob(os.path.join(PKG_DIR, "opencv_python*")):
        if os.path.isdir(_p):
            shutil.rmtree(_p, ignore_errors=True)
        else:
            os.remove(_p)


_clean_duplicate_cv2()

try:
    import flask, rapidocr, onnxruntime, docx, fpdf, paho.mqtt.client, spellchecker
except ImportError:
    pkgs = ["flask", "rapidocr", "onnxruntime", "python-docx", "fpdf2", "paho-mqtt", "pyspellchecker"]
    if shutil.which("uv"):
        subprocess.check_call(["uv", "pip", "install", "--target", PKG_DIR, *pkgs])
    else:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--target", PKG_DIR, *pkgs])
    _clean_duplicate_cv2()

import cv2
import numpy as np
import paho.mqtt.client as mqtt
from flask import Flask, jsonify, render_template_string, request, send_from_directory
from rapidocr import RapidOCR
from docx import Document
from fpdf import FPDF
from spellchecker import SpellChecker
from arduino.app_utils import App, Bridge

OUTPUT_DIR = "/home/arduino/Documents/scans"
MQTT_CONFIG_PATH = os.path.join(OUTPUT_DIR, "mqtt_config.json")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)
try:
    ocr_engine = RapidOCR(
        params={
            "Det.limit_side_len": 1600,
            "Det.limit_type": "max",
            "Det.box_thresh": 0.35,
            "Det.unclip_ratio": 1.8,
        }
    )
except Exception as exc:
    print(f"[RapidOCR] Custom params fallback: {exc}")
    ocr_engine = RapidOCR()
spell_checkers = {}
for _lang in ("fr", "en"):
    try:
        spell_checkers[_lang] = SpellChecker(language=_lang)
    except Exception as exc:
        print(f"[SpellChecker] Could not load '{_lang}' dictionary: {exc}")

camera_lock = threading.Lock()
scan_lock = threading.Lock()
state_lock = threading.Lock()
mqtt_lock = threading.Lock()
mqtt_reconnect_lock = threading.Lock()

mqtt_client = None
mqtt_log = deque(maxlen=40)
sharpness_history = deque(maxlen=24)
last_processed_jpeg = None

device_state = {
    "status": "BOOT",
    "resolution": "...",
    "sharpness": 0.0,
    "scans_total": 0,
    "scans_ok": 0,
    "scans_err": 0,
    "last_ocr_ms": 0,
    "last_trigger": "-",
    "last_scan_at": "-",
    "last_text": "",
    "last_pdf": "",
    "last_docx": "",
    "mqtt_connected": False,
    "mqtt_error": "Not connected yet",
}


def load_mqtt_config():
    """Load persisted MQTT broker settings or fall back to environment defaults."""
    config = {
        "broker_host": os.environ.get("MQTT_BROKER", "localhost"),
        "broker_port": int(os.environ.get("MQTT_PORT", "1883")),
        "topic_prefix": os.environ.get("MQTT_PREFIX", "unoq/scanner").strip("/") or "unoq/scanner",
    }
    if os.path.exists(MQTT_CONFIG_PATH):
        try:
            with open(MQTT_CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                config["broker_host"] = str(saved.get("broker_host") or config["broker_host"]).strip()
                config["broker_port"] = int(saved.get("broker_port") or config["broker_port"])
                prefix = str(saved.get("topic_prefix") or config["topic_prefix"]).strip("/")
                if prefix:
                    config["topic_prefix"] = prefix
        except Exception as exc:
            print(f"[MQTT] Config load warning: {exc}")
    return config


mqtt_config = load_mqtt_config()


def open_usb_camera():
    """Find the first working UVC webcam node and configure MJPG 1080p (fallback 720p)."""
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            # Request MJPG before resolution so V4L2 unlocks 1080p/720p modes
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            for width, height in ((1920, 1080), (1280, 720)):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                if actual_w >= width:
                    break

            # Enable autofocus if the webcam supports it (ignored on fixed-focus cams like Brio 100)
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

            # Warm up a few frames so auto-exposure settles
            ok, frame = False, None
            for _ in range(5):
                ok, frame = cap.read()

            if ok and frame is not None:
                h, w = frame.shape[:2]
                print(f"[Camera] Connected on /dev/video{idx} at {w}x{h}")
                return cap
        cap.release()
    raise RuntimeError("No USB camera found on /dev/video0..5")


camera = open_usb_camera()


def _camera_keepalive():
    """Continuously grab frames to flush V4L2 buffers and keep auto-exposure active."""
    while True:
        with camera_lock:
            camera.grab()
        time.sleep(0.06)


threading.Thread(target=_camera_keepalive, daemon=True).start()


def capture_fresh_frame():
    """Grab and decode the latest camera frame."""
    with camera_lock:
        camera.grab()
        ok, frame = camera.read()
    return ok, frame


def crop_center(frame, crop_ratio: float = 1.0):
    """Return a centered ROI when crop_ratio is in [0.35, 1.0)."""
    if not (0.35 <= crop_ratio < 1.0):
        return frame, None
    h, w = frame.shape[:2]
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return frame[y0 : y0 + ch, x0 : x0 + cw], (x0, y0, x0 + cw, y0 + ch)


def compute_sharpness(frame, crop_ratio: float = 1.0) -> float:
    """Estimate focus/sharpness on the active region using Laplacian variance."""
    roi, _ = crop_center(frame, crop_ratio)
    if crop_ratio >= 1.0:
        h, w = roi.shape[:2]
        roi = roi[h // 6 : 5 * h // 6, w // 6 : 5 * w // 6]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def capture_sharpest_frame(attempts: int = 3, crop_ratio: float = 1.0):
    """Capture a short burst and keep the sharpest frame to reduce hand-tremor blur."""
    best_frame = None
    best_score = -1.0
    for _ in range(max(1, attempts)):
        ok, frame = capture_fresh_frame()
        if ok and frame is not None:
            score = compute_sharpness(frame, crop_ratio=crop_ratio)
            if score > best_score:
                best_score = score
                best_frame = frame
    return (best_frame is not None), best_frame


def preprocess_for_ocr(frame, crop_ratio: float = 1.0, mode: str = "doc"):
    """Crop, normalize uneven lighting/shadows, and enhance pen strokes for RapidOCR."""
    roi, _ = crop_center(frame, crop_ratio)
    h, w = roi.shape[:2]

    # Upscale cropped regions so small/distant handwriting glyphs have more pixels
    if w < 1200:
        scale = min(2.0, 1440.0 / max(1, w))
        roi = cv2.resize(roi, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    if mode == "standard":
        blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
        sharpened = cv2.addWeighted(gray, 1.4, blurred, -0.4, 0)
        return cv2.convertScaleAbs(sharpened, alpha=1.2, beta=5)

    # Estimate slow illumination gradient and divide it out to whiten shadows
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=35)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)

    if mode == "bw":
        denoised = cv2.GaussianBlur(norm, (3, 3), 0)
        return cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
        )

    # Default "doc" mode: preserve smooth anti-aliased strokes on clean white paper
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(norm)
    blurred = cv2.GaussianBlur(contrasted, (0, 0), sigmaX=1.0)
    return cv2.addWeighted(contrasted, 1.35, blurred, -0.35, 0)


def _record_mqtt_event(direction: str, topic: str, payload: str):
    mqtt_log.appendleft(
        {
            "ts": datetime.now().strftime("%H:%M:%S"),
            "dir": direction,
            "topic": topic,
            "payload": payload if len(payload) <= 180 else payload[:177] + "...",
        }
    )


def mqtt_publish(subtopic: str, payload, retain: bool = False):
    """Publish a message to `<topic_prefix>/<subtopic>` and log it for the dashboard."""
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    with state_lock:
        prefix = mqtt_config["topic_prefix"]
        connected = device_state["mqtt_connected"]
    topic = f"{prefix}/{subtopic}"

    sent = False
    with mqtt_lock:
        if mqtt_client is not None and connected:
            try:
                info = mqtt_client.publish(topic, text, qos=0, retain=retain)
                sent = info.rc == mqtt.MQTT_ERR_SUCCESS
            except Exception as exc:
                print(f"[MQTT] Publish warning: {exc}")

    _record_mqtt_event("PUB" if sent else "LOCAL", topic, text)


def _create_mqtt_client():
    """Instantiate a paho-mqtt client compatible with both v2 and v1 APIs."""
    cid = f"unoq-scanner-{os.getpid()}"
    if hasattr(mqtt, "CallbackAPIVersion"):
        return mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2, client_id=cid)
    return mqtt.Client(client_id=cid)


def mqtt_connect():
    """Start (or restart) non-blocking MQTT client connection to configured broker."""
    global mqtt_client
    with state_lock:
        host = mqtt_config["broker_host"]
        port = int(mqtt_config["broker_port"])
        prefix = mqtt_config["topic_prefix"]
        device_state["mqtt_connected"] = False
        device_state["mqtt_error"] = f"Connecting to {host}:{port}..."

    def on_connect(client, userdata, flags, reason_code, properties=None):
        ok = str(reason_code) in ("0", "Success") or reason_code == 0
        with state_lock:
            device_state["mqtt_connected"] = ok
            device_state["mqtt_error"] = "" if ok else f"Broker refused: {reason_code}"
            cur_status = device_state["status"]
        if ok:
            cmd_topic = f"{prefix}/cmd"
            client.subscribe(cmd_topic)
            _record_mqtt_event("SUB", cmd_topic, "(subscribed)")
            mqtt_publish("status", cur_status, retain=True)
            print(f"[MQTT] Connected to {host}:{port}, subscribed to {cmd_topic}")

    def on_connect_fail(client, userdata):
        with state_lock:
            device_state["mqtt_connected"] = False
            device_state["mqtt_error"] = f"Cannot reach {host}:{port}"

    def on_disconnect(client, userdata, *args):
        with state_lock:
            device_state["mqtt_connected"] = False
            if not device_state["mqtt_error"]:
                device_state["mqtt_error"] = "Disconnected from broker"

    def on_message(client, userdata, msg):
        payload = msg.payload.decode("utf-8", errors="replace").strip()
        _record_mqtt_event("SUB", msg.topic, payload)
        cmd = payload.upper()
        lang = "auto"
        if payload.startswith("{"):
            try:
                data = json.loads(payload)
                if isinstance(data, dict):
                    cmd = str(data.get("cmd", "")).upper()
                    if data.get("lang") is not None:
                        lang = str(data.get("lang")).lower()
            except Exception:
                pass
        if cmd == "SCAN":
            threading.Thread(target=perform_scan, kwargs={"trigger": "mqtt", "lang": lang}, daemon=True).start()

    with mqtt_reconnect_lock:
        with mqtt_lock:
            old_client = mqtt_client
            mqtt_client = None

        if old_client is not None:
            try:
                old_client.loop_stop()
                old_client.disconnect()
            except Exception:
                pass

        client = _create_mqtt_client()
        client.will_set(f"{prefix}/status", "OFFLINE", qos=0, retain=True)
        client.on_connect = on_connect
        client.on_connect_fail = on_connect_fail
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        client.reconnect_delay_set(min_delay=2, max_delay=30)

        with mqtt_lock:
            mqtt_client = client
        try:
            client.connect_async(host, port, keepalive=60)
            client.loop_start()
        except Exception as exc:
            with mqtt_lock:
                if mqtt_client is client:
                    mqtt_client = None
            with state_lock:
                device_state["mqtt_connected"] = False
                device_state["mqtt_error"] = str(exc)


def publish_telemetry():
    """Publish current Edge AI scanner metrics to MQTT."""
    with state_lock:
        payload = {
            "status": device_state["status"],
            "resolution": device_state["resolution"],
            "sharpness": round(device_state["sharpness"], 1),
            "scans_total": device_state["scans_total"],
            "scans_ok": device_state["scans_ok"],
            "scans_err": device_state["scans_err"],
            "last_ocr_ms": device_state["last_ocr_ms"],
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
    mqtt_publish("telemetry", payload)


def _telemetry_loop():
    """Sample sharpness periodically and publish MQTT telemetry every 3 seconds."""
    while True:
        time.sleep(3.0)
        ok, frame = capture_fresh_frame()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            sharpness = compute_sharpness(frame)
            with state_lock:
                device_state["resolution"] = f"{w}x{h}"
                device_state["sharpness"] = sharpness
                sharpness_history.append({"t": datetime.now().strftime("%H:%M:%S"), "v": round(sharpness, 1)})
        publish_telemetry()


def notify_mcu(status: str):
    """Send non-blocking status update to STM32 LED matrix and MQTT status topic."""
    with state_lock:
        device_state["status"] = status
    mqtt_publish("status", status, retain=True)
    try:
        Bridge.notify("set_status", status)
    except Exception as exc:
        print(f"[Bridge warning] {exc}")


def save_to_word(text: str, filepath: str):
    doc = Document()
    doc.add_heading("Scanned Handwritten Notes", level=1)
    doc.add_paragraph(f"Captured: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph("")
    for line in text.splitlines():
        doc.add_paragraph(line)
    doc.save(filepath)


def save_to_pdf(text: str, filepath: str):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Scanned Handwritten Notes", ln=True)
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 8, f"Captured: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(6)

    pdf.set_font("Helvetica", size=12)
    safe_text = text.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 7, safe_text)
    pdf.output(filepath)


_ELISION_PREFIXES = ("l", "d", "c", "j", "m", "n", "s", "t", "qu", "jusqu", "lorsqu", "puisqu")
_TOKEN_RE = re.compile(r"^([^\wÀ-ÿ]*)(.*?)([^\wÀ-ÿ]*)$", re.UNICODE)


def _apply_case(template: str, candidate: str) -> str:
    """Preserve capitalization pattern from the original OCR token."""
    if len(template) > 1 and template.isupper():
        return candidate.upper()
    if template[:1].isupper():
        return candidate[:1].upper() + candidate[1:]
    return candidate


def _ocr_variants(word: str):
    """Generate likely normalized spellings from common OCR character confusions."""
    base = word.replace("0", "o").replace("5", "s").replace("3", "e").replace("8", "b").replace("@", "a")
    variants = [base.replace("1", "l"), base.replace("1", "i")]
    if "rn" in base:
        variants.append(base.replace("1", "l").replace("rn", "m"))
    if "vv" in base:
        variants.append(base.replace("1", "l").replace("vv", "w"))
    # Deduplicate while preserving order
    seen = set()
    out = []
    for v in variants:
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _lookup_word_candidates(core: str, checkers):
    """Return (best_word, changed, uncertain, suggestions) for a single word token."""
    lower = core.lower()
    if not checkers or len(lower) <= 1 or core.isdigit() or not any(ch.isalpha() for ch in core):
        return core, False, False, [core]

    # Check if exact lowercase word already exists in any active dictionary
    if any(lower in sc for sc in checkers):
        alts = []
        for sc in checkers:
            for c in sc.candidates(lower) or ():
                if c != lower and c not in alts:
                    alts.append(c)
        alts.sort(key=lambda w: max(sc.word_frequency[w] for sc in checkers), reverse=True)
        suggestions = [_apply_case(core, w) for w in [lower, *alts[:4]]]
        return core, False, False, suggestions

    # Try normalizing visual OCR errors (e.g. 0->o, 1->l/i, rn->m)
    variants = _ocr_variants(lower)
    direct_hits = [v for v in variants if any(v in sc for sc in checkers)]
    if direct_hits:
        direct_hits.sort(key=lambda w: max(sc.word_frequency[w] for sc in checkers), reverse=True)
        best = _apply_case(core, direct_hits[0])
        suggestions = [_apply_case(core, w) for w in direct_hits[:4]]
        if core not in suggestions:
            suggestions.append(core)
        return best, best != core, False, suggestions[:5]

    # Edit-distance candidates (Norvig / Levenshtein <= 2) on raw and normalized forms
    pool = set()
    for probe in [lower, variants[0]]:
        for sc in checkers:
            cands = sc.candidates(probe)
            if cands:
                pool.update(cands)
        if pool:
            break

    ranked = [w for w in pool if any(w in sc for sc in checkers)]
    ranked.sort(key=lambda w: max(sc.word_frequency[w] for sc in checkers), reverse=True)

    if ranked:
        best = _apply_case(core, ranked[0])
        suggestions = [_apply_case(core, w) for w in ranked[:4]]
        if core not in suggestions:
            suggestions.append(core)
        return best, best != core, True, suggestions[:5]

    return core, False, True, [core]


def correct_ocr_text(raw_text: str, lang: str = "auto"):
    """Apply offline FR/EN keyboard-style word prediction and return tokens + corrected text."""
    lang = (lang or "auto").lower()
    disabled = lang in ("off", "none", "disabled")
    if disabled:
        active = []
    elif lang in ("fr", "en") and lang in spell_checkers:
        active = [spell_checkers[lang]]
    else:
        active = [spell_checkers[k] for k in ("fr", "en") if k in spell_checkers]

    tokens = []
    out_lines = []
    corrections_count = 0

    for line_idx, line in enumerate(raw_text.splitlines()):
        if line_idx > 0:
            tokens.append({"newline": True})

        line_parts = []
        for raw_piece in line.split():
            m = _TOKEN_RE.match(raw_piece)
            prefix, body, suffix = m.groups() if m else ("", raw_piece, "")
            elision = ""
            core = body

            for sep in ("'", "’"):
                if sep in body:
                    head, tail = body.split(sep, 1)
                    if head.lower() in _ELISION_PREFIXES and tail:
                        elision = head + sep
                        core = tail
                        break

            best, changed, uncertain, suggestions = _lookup_word_candidates(core, active)
            if changed:
                corrections_count += 1

            tok_id = len(tokens)
            tokens.append(
                {
                    "id": tok_id,
                    "newline": False,
                    "prefix": prefix,
                    "elision": elision,
                    "raw": core,
                    "word": best,
                    "suffix": suffix,
                    "changed": changed,
                    "uncertain": uncertain,
                    "suggestions": suggestions,
                }
            )
            line_parts.append(f"{prefix}{elision}{best}{suffix}")

        out_lines.append(" ".join(line_parts))

    return {
        "corrected_text": raw_text if disabled else "\n".join(out_lines),
        "corrections_count": 0 if disabled else corrections_count,
        "tokens": tokens,
    }


HTML_PAGE = r"""
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>UNO Q Handwriting Scanner</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px; margin: 24px auto; padding: 0 16px; background: #111; color: #eee; }
    .nav { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; padding-bottom: 10px; border-bottom: 1px solid #2a2a2a; }
    .nav-links a { color: #4dd0e1; text-decoration: none; margin-right: 16px; font-weight: 600; }
    .nav-links a.active { color: #fff; border-bottom: 2px solid #00979d; padding-bottom: 4px; }
    .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; font-weight: 600; }
    .badge-ok { background: #1b5e20; color: #a5d6a7; }
    .badge-off { background: #4a2c00; color: #ffcc80; }
    img { width: 100%; border-radius: 10px; border: 1px solid #333; background: #000; }
    button { background: #00979d; color: #fff; border: none; padding: 14px 22px; font-size: 16px; border-radius: 8px; cursor: pointer; margin-top: 12px; }
    button:disabled { opacity: 0.5; }
    pre { background: #1e1e1e; padding: 14px; border-radius: 8px; white-space: pre-wrap; border: 1px solid #333; }
    a.dl { display: inline-block; margin-right: 14px; color: #4dd0e1; font-weight: bold; }
    .meta { display: flex; justify-content: space-between; align-items: center; margin: 8px 0; font-size: 14px; color: #bbb; }
    .sharp-ok { color: #4caf50; font-weight: bold; }
    .sharp-low { color: #ffb74d; font-weight: bold; }
    .hint { font-size: 13px; color: #aaa; margin-top: 6px; }
    .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 12px; }
    .controls button { margin-top: 0; }
    select, input.inline-edit { background: #1a1a1a; color: #eee; border: 1px solid #3a3a3a; border-radius: 8px; padding: 10px 12px; font-size: 14px; }
    .suggest-bar { display: none; flex-wrap: wrap; gap: 8px; align-items: center; background: #192226; border: 1px solid #00979d; border-radius: 8px; padding: 10px; margin: 10px 0; }
    .suggest-bar.open { display: flex; }
    .chip { background: #263238; color: #e0f7fa; border: 1px solid #37474f; padding: 6px 12px; border-radius: 999px; font-size: 14px; cursor: pointer; margin-top: 0; }
    .chip:hover { background: #00979d; color: #fff; }
    .token-box { background: #1e1e1e; padding: 14px; border-radius: 8px; border: 1px solid #333; line-height: 1.8; min-height: 54px; }
    .tok { cursor: pointer; padding: 2px 4px; border-radius: 4px; }
    .tok:hover { background: #2d383c; }
    .tok-fixed { border-bottom: 2px solid #4dd0e1; color: #b2ebf2; }
    .tok-warn { border-bottom: 2px dashed #ffb74d; color: #ffe0b2; }
    .tok-active { background: #00979d !important; color: #fff !important; }
    .btn-sec { background: #2d2d2d; padding: 8px 14px; font-size: 14px; margin-top: 8px; }
  </style>
</head>
<body>
  <div class="nav">
    <div class="nav-links">
      <a href="/" class="active">Scanner</a>
      <a href="/dashboard">MQTT Dashboard</a>
    </div>
    <span id="mqttBadge" class="badge badge-off">MQTT: ...</span>
  </div>
  <h2>Arduino UNO Q — Handwriting to PDF &amp; Word</h2>
  <img id="preview" alt="Camera preview" />
  <div class="meta">
    <span id="camInfo">Resolution: ...</span>
    <span id="sharpInfo">Sharpness: ...</span>
  </div>
  <div class="hint">Fixed-focus webcams (e.g. Logitech Brio 100) are sharpest around 45–60 cm from the page.</div>
  <div class="controls">
    <button id="scanBtn" onclick="runScan()">Capture &amp; Convert</button>
    <select id="langSelect" title="Spell-check dictionary">
      <option value="auto">Correction: FR + EN</option>
      <option value="fr">Correction: Français</option>
      <option value="en">Correction: English</option>
      <option value="off">Correction: Désactivée (brut)</option>
    </select>
    <select id="cropSelect" onchange="refreshPreview()" title="Zone de capture">
      <option value="0.7" selected>Zone: Centre (70%)</option>
      <option value="0.5">Zone: Zoom serré (50%)</option>
      <option value="0.35">Zone: Macro numérique (35%)</option>
      <option value="1.0">Zone: Image complète (100%)</option>
    </select>
    <select id="procSelect" title="Traitement d'image">
      <option value="doc" selected>Image: Document (anti-ombre)</option>
      <option value="bw">Image: N&amp;B fort contraste</option>
      <option value="standard">Image: Standard</option>
    </select>
    <span id="status">Ready</span>
  </div>
  <h3>Recognized Text <span id="corrBadge" class="hint" style="font-weight:normal;"></span></h3>
  <div id="suggestBar" class="suggest-bar">
    <span class="hint" style="margin:0;">Suggestions:</span>
    <div id="suggestChips" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
    <input id="customWord" class="inline-edit" size="14" placeholder="Mot manuel..." />
    <button class="chip" onclick="applyCustomWord()">OK</button>
  </div>
  <div id="output" class="token-box">Point the camera at clear handwriting on white paper, then click Capture &amp; Convert.</div>
  <div id="editActions" style="display:none;margin-top:8px;">
    <button class="btn-sec" id="saveEditsBtn" onclick="exportEditedText()">Update PDF &amp; Word with edits</button>
    <span id="editStatus" class="hint" style="margin-left:8px;"></span>
  </div>
  <details id="rawWrap" style="display:none;margin-top:10px;">
    <summary class="hint" style="cursor:pointer;">Voir image prétraitée &amp; texte OCR brut</summary>
    <img id="procPreview" alt="Preprocessed OCR input" style="margin-top:8px;" />
    <pre id="rawOutput"></pre>
  </details>
  <div id="links" style="margin-top:12px;"></div>

  <script>
    let previewUrl = null;
    let refreshing = false;

    async function refreshPreview() {
      if (refreshing) return;
      refreshing = true;
      try {
        const crop = document.getElementById('cropSelect').value;
        const res = await fetch(`/snapshot?crop=${encodeURIComponent(crop)}&t=${Date.now()}`);
        if (!res.ok) return;
        const resHeader = res.headers.get('X-Resolution');
        const sharpHeader = parseFloat(res.headers.get('X-Sharpness') || '0');
        if (resHeader) {
          document.getElementById('camInfo').textContent = 'Resolution: ' + resHeader;
        }
        const sharpEl = document.getElementById('sharpInfo');
        sharpEl.textContent = 'Sharpness: ' + Math.round(sharpHeader);
        sharpEl.className = sharpHeader >= 80 ? 'sharp-ok' : 'sharp-low';

        const blob = await res.blob();
        const nextUrl = URL.createObjectURL(blob);
        document.getElementById('preview').src = nextUrl;
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = nextUrl;
      } catch (_) {
      } finally {
        refreshing = false;
      }
    }

    refreshPreview();
    setInterval(refreshPreview, 700);

    async function refreshMqttBadge() {
      try {
        const res = await fetch('/api/dashboard');
        if (!res.ok) return;
        const data = await res.json();
        const b = document.getElementById('mqttBadge');
        b.textContent = data.mqtt_connected ? 'MQTT: Connected' : 'MQTT: Offline';
        b.className = 'badge ' + (data.mqtt_connected ? 'badge-ok' : 'badge-off');
      } catch (_) {}
    }
    refreshMqttBadge();
    setInterval(refreshMqttBadge, 3000);

    let scanTokens = [];
    let selectedTokenId = null;

    function escapeHtml(s) {
      return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    function buildTextFromTokens() {
      let lines = [[]];
      for (const tok of scanTokens) {
        if (tok.newline) {
          lines.push([]);
        } else {
          lines[lines.length - 1].push((tok.prefix || '') + (tok.elision || '') + tok.word + (tok.suffix || ''));
        }
      }
      return lines.map(parts => parts.join(' ')).join('\n');
    }

    function renderTokens() {
      const box = document.getElementById('output');
      if (!scanTokens.length) return;
      let html = '';
      for (const tok of scanTokens) {
        if (tok.newline) {
          html += '<br>';
          continue;
        }
        const cls = ['tok'];
        if (tok.changed) cls.push('tok-fixed');
        else if (tok.uncertain) cls.push('tok-warn');
        if (tok.id === selectedTokenId) cls.push('tok-active');
        html += escapeHtml(tok.prefix || '') + escapeHtml(tok.elision || '') +
          `<span class="${cls.join(' ')}" onclick="selectToken(${tok.id})">${escapeHtml(tok.word)}</span>` +
          escapeHtml(tok.suffix || '') + ' ';
      }
      box.innerHTML = html;
    }

    function selectToken(tokId) {
      selectedTokenId = tokId;
      renderTokens();
      const tok = scanTokens.find(t => t.id === tokId);
      if (!tok) return;
      const bar = document.getElementById('suggestBar');
      const chips = document.getElementById('suggestChips');
      bar.classList.add('open');
      document.getElementById('customWord').value = tok.word;
      const list = Array.from(new Set([...(tok.suggestions || []), tok.raw, tok.word]));
      chips.innerHTML = list.map(w =>
        `<button class="chip" data-word="${escapeHtml(w)}" onclick="pickSuggestion(this.dataset.word)">${escapeHtml(w)}</button>`
      ).join('');
    }

    function pickSuggestion(word) {
      const tok = scanTokens.find(t => t.id === selectedTokenId);
      if (!tok) return;
      tok.word = word;
      tok.changed = (word !== tok.raw);
      renderTokens();
      selectToken(selectedTokenId);
      document.getElementById('editActions').style.display = 'block';
      document.getElementById('editStatus').textContent = 'Modified (click button to update PDF/Word)';
    }

    function applyCustomWord() {
      const val = document.getElementById('customWord').value.trim();
      if (val) pickSuggestion(val);
    }

    async function exportEditedText() {
      const btn = document.getElementById('saveEditsBtn');
      const st = document.getElementById('editStatus');
      btn.disabled = true;
      st.textContent = 'Exporting...';
      try {
        const res = await fetch('/api/export', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: buildTextFromTokens() }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Export failed');
        document.getElementById('links').innerHTML =
          `<a class="dl" href="/files/${data.pdf}" download>Download PDF</a>` +
          `<a class="dl" href="/files/${data.docx}" download>Download Word (.docx)</a>`;
        st.textContent = 'PDF & Word updated!';
      } catch (e) {
        st.textContent = 'Error: ' + e.message;
      } finally {
        btn.disabled = false;
      }
    }

    async function runScan() {
      const btn = document.getElementById('scanBtn');
      const status = document.getElementById('status');
      const lang = document.getElementById('langSelect').value;
      const crop = parseFloat(document.getElementById('cropSelect').value) || 1.0;
      const mode = document.getElementById('procSelect').value;
      btn.disabled = true;
      status.textContent = 'Running AI OCR...';
      try {
        const res = await fetch('/scan', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ lang, crop, mode }),
        });
        const raw = await res.text();
        let data = {};
        try { data = JSON.parse(raw); } catch (_) {}
        if (!res.ok) throw new Error(data.error || raw || 'Scan failed');

        scanTokens = data.tokens || [];
        selectedTokenId = null;
        document.getElementById('suggestBar').classList.remove('open');
        document.getElementById('editActions').style.display = 'none';
        if (scanTokens.length) {
          renderTokens();
        } else {
          document.getElementById('output').textContent = data.text || '(No text detected)';
        }
        document.getElementById('corrBadge').textContent =
          lang === 'off'
            ? '(Correction disabled — click any word to edit manually)'
            : data.corrections_count
              ? `(${data.corrections_count} auto-corrected — click any word for suggestions)`
              : '(Click any word for suggestions)';
        document.getElementById('rawOutput').textContent = data.raw_text || '';
        document.getElementById('procPreview').src = '/last_processed?t=' + Date.now();
        document.getElementById('rawWrap').style.display = data.raw_text ? 'block' : 'none';
        document.getElementById('links').innerHTML =
          `<a class="dl" href="/files/${data.pdf}" download>Download PDF</a>` +
          `<a class="dl" href="/files/${data.docx}" download>Download Word (.docx)</a>`;
        status.textContent = 'Saved!';
      } catch (e) {
        status.textContent = 'Error: ' + e.message;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


DASHBOARD_PAGE = r"""
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>UNO Q — MQTT Edge AI Dashboard</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; background: #111; color: #eee; }
    .nav { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; padding-bottom: 10px; border-bottom: 1px solid #2a2a2a; }
    .nav-links a { color: #4dd0e1; text-decoration: none; margin-right: 16px; font-weight: 600; }
    .nav-links a.active { color: #fff; border-bottom: 2px solid #00979d; padding-bottom: 4px; }
    .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; font-weight: 600; }
    .badge-ok { background: #1b5e20; color: #a5d6a7; }
    .badge-off { background: #4a2c00; color: #ffcc80; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .card { background: #1a1a1a; border: 1px solid #2e2e2e; border-radius: 10px; padding: 14px; margin-bottom: 14px; }
    .kpi-label { font-size: 12px; color: #999; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 26px; font-weight: 700; margin-top: 6px; color: #fff; }
    .kpi-sub { font-size: 12px; color: #aaa; margin-top: 4px; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: end; }
    label { display: block; font-size: 12px; color: #aaa; margin-bottom: 4px; }
    input { background: #111; color: #eee; border: 1px solid #3a3a3a; border-radius: 6px; padding: 8px 10px; font-size: 14px; }
    button { background: #00979d; color: #fff; border: none; padding: 9px 15px; font-size: 14px; border-radius: 7px; cursor: pointer; }
    button.sec { background: #2d2d2d; color: #ddd; }
    button:disabled { opacity: 0.5; }
    .log { font-family: ui-monospace, monospace; font-size: 12px; max-height: 260px; overflow-y: auto; background: #121212; border: 1px solid #2a2a2a; border-radius: 8px; padding: 10px; }
    .log-row { padding: 4px 0; border-bottom: 1px solid #1f1f1f; word-break: break-word; }
    .tag { display: inline-block; min-width: 44px; text-align: center; padding: 1px 6px; border-radius: 4px; font-size: 11px; margin-right: 6px; }
    .tag-pub { background: #004d40; color: #80cbc4; }
    .tag-sub { background: #1a237e; color: #9fa8da; }
    .tag-local { background: #3e2723; color: #ffab91; }
    pre { background: #121212; padding: 12px; border-radius: 8px; white-space: pre-wrap; border: 1px solid #2a2a2a; margin: 8px 0 0; }
    a.dl { color: #4dd0e1; margin-right: 12px; font-weight: 600; }
  </style>
</head>
<body>
  <div class="nav">
    <div class="nav-links">
      <a href="/">Scanner</a>
      <a href="/dashboard" class="active">MQTT Dashboard</a>
    </div>
    <span id="mqttBadge" class="badge badge-off">MQTT: ...</span>
  </div>

  <h2>Edge AI — MQTT Telemetry &amp; Remote Control</h2>

  <div class="grid">
    <div class="card">
      <div class="kpi-label">Device Status</div>
      <div class="kpi-val" id="kStatus">-</div>
      <div class="kpi-sub" id="kRes">Camera: -</div>
    </div>
    <div class="card">
      <div class="kpi-label">Sharpness</div>
      <div class="kpi-val" id="kSharp">-</div>
      <svg id="spark" width="100%" height="36" viewBox="0 0 200 36" preserveAspectRatio="none"></svg>
    </div>
    <div class="card">
      <div class="kpi-label">OCR Scans</div>
      <div class="kpi-val" id="kScans">0 / 0</div>
      <div class="kpi-sub" id="kErr">Errors: 0</div>
    </div>
    <div class="card">
      <div class="kpi-label">Last OCR Latency</div>
      <div class="kpi-val" id="kLatency">- ms</div>
      <div class="kpi-sub" id="kTrigger">Trigger: -</div>
    </div>
  </div>

  <div class="card">
    <div class="kpi-label" style="margin-bottom:8px;">MQTT Broker Configuration</div>
    <div class="row">
      <div><label>Broker Host</label><input id="bHost" size="22" /></div>
      <div><label>Port</label><input id="bPort" size="6" type="number" /></div>
      <div><label>Topic Prefix</label><input id="bPrefix" size="18" /></div>
      <button onclick="saveMqttConfig()">Apply &amp; Reconnect</button>
      <button class="sec" onclick="setPreset('localhost')">Preset: localhost</button>
      <button class="sec" onclick="setPreset('test.mosquitto.org')">Preset: test.mosquitto.org</button>
    </div>
    <div class="kpi-sub" id="mqttInfo" style="margin-top:8px;"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content: space-between; align-items: center;">
      <div>
        <div class="kpi-label">Remote Control &amp; Last OCR Output</div>
        <div class="kpi-sub" id="lastMeta">No scan yet</div>
      </div>
      <button id="cmdBtn" onclick="sendRemoteScan()">Publish MQTT "SCAN" Command</button>
    </div>
    <pre id="lastText">(No OCR result yet)</pre>
    <div id="lastLinks" style="margin-top:8px;"></div>
  </div>

  <div class="card">
    <div class="kpi-label" style="margin-bottom:8px;">Live MQTT Topic Stream (PUB / SUB / LOCAL)</div>
    <div class="log" id="mqttLog">Waiting for events...</div>
  </div>

  <script>
    let configLoaded = false;

    function setPreset(host) {
      document.getElementById('bHost').value = host;
      document.getElementById('bPort').value = 1883;
    }

    function drawSparkline(points) {
      const svg = document.getElementById('spark');
      if (!points || points.length < 2) { svg.innerHTML = ''; return; }
      const vals = points.map(p => p.v);
      const min = Math.min(...vals);
      const max = Math.max(...vals, min + 1);
      const coords = vals.map((v, i) => {
        const x = (i / (vals.length - 1)) * 200;
        const y = 32 - ((v - min) / (max - min)) * 28;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(' ');
      svg.innerHTML = `<polyline fill="none" stroke="#4dd0e1" stroke-width="2" points="${coords}" />`;
    }

    async function refreshDashboard() {
      try {
        const res = await fetch('/api/dashboard');
        if (!res.ok) return;
        const d = await res.json();

        const badge = document.getElementById('mqttBadge');
        badge.textContent = d.mqtt_connected ? 'MQTT: Connected' : 'MQTT: Offline';
        badge.className = 'badge ' + (d.mqtt_connected ? 'badge-ok' : 'badge-off');

        document.getElementById('kStatus').textContent = d.status;
        document.getElementById('kRes').textContent = 'Camera: ' + d.resolution;
        document.getElementById('kSharp').textContent = Math.round(d.sharpness);
        document.getElementById('kScans').textContent = `${d.scans_ok} / ${d.scans_total}`;
        document.getElementById('kErr').textContent = `Errors: ${d.scans_err}`;
        document.getElementById('kLatency').textContent = d.last_ocr_ms ? `${d.last_ocr_ms} ms` : '- ms';
        document.getElementById('kTrigger').textContent = `Trigger: ${d.last_trigger} (${d.last_scan_at})`;
        drawSparkline(d.sharpness_history);

        if (!configLoaded) {
          document.getElementById('bHost').value = d.config.broker_host;
          document.getElementById('bPort').value = d.config.broker_port;
          document.getElementById('bPrefix').value = d.config.topic_prefix;
          configLoaded = true;
        }
        document.getElementById('mqttInfo').textContent =
          (d.mqtt_connected
            ? `Connected to ${d.config.broker_host}:${d.config.broker_port}`
            : `Not connected (${d.mqtt_error || 'broker unreachable'})`) +
          ` | Topics: ${d.config.topic_prefix}/{status,telemetry,result,cmd}`;

        document.getElementById('lastText').textContent = d.last_text || '(No OCR result yet)';
        if (d.last_pdf && d.last_docx) {
          document.getElementById('lastMeta').textContent = `Last scan: ${d.last_scan_at} via ${d.last_trigger}`;
          document.getElementById('lastLinks').innerHTML =
            `<a class="dl" href="/files/${d.last_pdf}" download>Download PDF</a>` +
            `<a class="dl" href="/files/${d.last_docx}" download>Download Word (.docx)</a>`;
        }

        const logEl = document.getElementById('mqttLog');
        logEl.innerHTML = (d.mqtt_log || []).map(item => {
          const cls = item.dir === 'PUB' ? 'tag-pub' : (item.dir === 'SUB' ? 'tag-sub' : 'tag-local');
          return `<div class="log-row"><span class="tag ${cls}">${item.dir}</span>` +
                 `<span style="color:#888">${item.ts}</span> ` +
                 `<strong style="color:#4dd0e1">${item.topic}</strong> → ` +
                 `<span>${escapeHtml(item.payload)}</span></div>`;
        }).join('') || 'No MQTT messages yet.';
      } catch (_) {}
    }

    function escapeHtml(s) {
      return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    }

    async function saveMqttConfig() {
      const payload = {
        broker_host: document.getElementById('bHost').value.trim(),
        broker_port: parseInt(document.getElementById('bPort').value, 10) || 1883,
        topic_prefix: document.getElementById('bPrefix').value.trim(),
      };
      await fetch('/api/mqtt/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      setTimeout(refreshDashboard, 600);
    }

    async function sendRemoteScan() {
      const btn = document.getElementById('cmdBtn');
      btn.disabled = true;
      try {
        const res = await fetch('/api/mqtt/cmd', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) alert(data.error || 'MQTT command failed');
      } finally {
        btn.disabled = false;
        setTimeout(refreshDashboard, 400);
      }
    }

    refreshDashboard();
    setInterval(refreshDashboard, 1500);
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/dashboard")
def dashboard():
    return render_template_string(DASHBOARD_PAGE)


@app.route("/api/dashboard")
def api_dashboard():
    with state_lock:
        payload = dict(device_state)
        payload["config"] = dict(mqtt_config)
        payload["mqtt_log"] = list(mqtt_log)
        payload["sharpness_history"] = list(sharpness_history)
    return jsonify(payload)


@app.route("/api/mqtt/config", methods=["POST"])
def api_mqtt_config():
    body = request.get_json(silent=True) or {}
    host = str(body.get("broker_host") or "").strip()
    if not host:
        return jsonify({"error": "broker_host is required"}), 400
    port = int(body.get("broker_port") or 1883)
    prefix = str(body.get("topic_prefix") or "unoq/scanner").strip("/") or "unoq/scanner"

    with state_lock:
        mqtt_config["broker_host"] = host
        mqtt_config["broker_port"] = port
        mqtt_config["topic_prefix"] = prefix
        to_save = dict(mqtt_config)

    try:
        with open(MQTT_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2)
    except Exception as exc:
        print(f"[MQTT] Config save warning: {exc}")

    mqtt_connect()
    return jsonify({"ok": True, "config": to_save})


@app.route("/api/mqtt/cmd", methods=["POST"])
def api_mqtt_cmd():
    with state_lock:
        connected = device_state["mqtt_connected"]
        prefix = mqtt_config["topic_prefix"]
    if not connected:
        return jsonify({"error": "Connect to an MQTT broker first (or run a local Mosquitto broker)."}), 503

    mqtt_publish("cmd", "SCAN")
    return jsonify({"ok": True, "topic": f"{prefix}/cmd", "payload": "SCAN"})


@app.route("/snapshot")
def snapshot():
    try:
        crop_ratio = float(request.args.get("crop", "1.0"))
    except ValueError:
        crop_ratio = 1.0

    ok, frame = capture_fresh_frame()
    if not ok or frame is None:
        return ("Camera read failed", 500)

    h, w = frame.shape[:2]
    sharpness = compute_sharpness(frame, crop_ratio=crop_ratio)
    with state_lock:
        device_state["resolution"] = f"{w}x{h}"
        device_state["sharpness"] = sharpness

    # Draw crop guide on a copy for preview only (never on the OCR input)
    preview = frame.copy()
    _, box = crop_center(preview, crop_ratio)
    if box is not None:
        x0, y0, x1, y1 = box
        cv2.rectangle(preview, (x0, y0), (x1, y1), (225, 208, 77), 3)

    if w > 960:
        preview = cv2.resize(preview, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)

    _, jpeg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
    headers = {
        "Content-Type": "image/jpeg",
        "X-Resolution": f"{w}x{h}",
        "X-Sharpness": f"{sharpness:.1f}",
        "Cache-Control": "no-store",
    }
    return jpeg.tobytes(), 200, headers


@app.route("/last_processed")
def last_processed():
    with state_lock:
        data = last_processed_jpeg
    if not data:
        return ("No processed image yet", 404)
    return data, 200, {"Content-Type": "image/jpeg", "Cache-Control": "no-store"}


def extract_ocr_lines(ocr_output):
    """Normalize RapidOCR v2+ (RapidOCROutput) and v1 tuple outputs into sorted text lines."""
    if isinstance(ocr_output, tuple):
        items = ocr_output[0] or []
        items = sorted(items, key=lambda item: item[0][0][1])
        return [item[1] for item in items if item and len(item) >= 2]

    boxes = getattr(ocr_output, "boxes", None)
    txts = getattr(ocr_output, "txts", None)
    if boxes is None or txts is None or len(txts) == 0:
        return []

    paired = sorted(zip(boxes, txts), key=lambda pair: float(pair[0][0][1]))
    return [txt for _, txt in paired if txt]


def perform_scan(trigger: str = "web", lang: str = "auto", crop: float = 0.7, mode: str = "doc"):
    """Capture sharpest 1080p frame, preprocess page, run OCR + spell-check, export, and publish MQTT."""
    global last_processed_jpeg
    with scan_lock:
        t0 = time.monotonic()
        notify_mcu("OCR")
        ok, frame = capture_sharpest_frame(attempts=3, crop_ratio=crop)

        if not ok or frame is None:
            with state_lock:
                device_state["scans_total"] += 1
                device_state["scans_err"] += 1
                device_state["last_trigger"] = trigger
                device_state["last_scan_at"] = datetime.now().strftime("%H:%M:%S")
            notify_mcu("ERR")
            publish_telemetry()
            return {"error": "Failed to capture frame from camera"}, 500

        try:
            enhanced = preprocess_for_ocr(frame, crop_ratio=crop, mode=mode)
            _, proc_jpg = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with state_lock:
                last_processed_jpeg = proc_jpg.tobytes()

            lines = extract_ocr_lines(ocr_engine(enhanced))
            elapsed_ms = int((time.monotonic() - t0) * 1000)

            if not lines:
                with state_lock:
                    device_state["scans_total"] += 1
                    device_state["scans_err"] += 1
                    device_state["last_ocr_ms"] = elapsed_ms
                    device_state["last_trigger"] = trigger
                    device_state["last_scan_at"] = datetime.now().strftime("%H:%M:%S")
                notify_mcu("ERR")
                publish_telemetry()
                return {"error": "No handwriting detected. Improve lighting or focus."}, 422

            raw_text = "\n".join(lines)
            corrected = correct_ocr_text(raw_text, lang=lang)
            extracted_text = corrected["corrected_text"]

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            pdf_name = f"handwriting_{stamp}.pdf"
            docx_name = f"handwriting_{stamp}.docx"

            save_to_pdf(extracted_text, os.path.join(OUTPUT_DIR, pdf_name))
            save_to_word(extracted_text, os.path.join(OUTPUT_DIR, docx_name))

            now_hms = datetime.now().strftime("%H:%M:%S")
            with state_lock:
                device_state["scans_total"] += 1
                device_state["scans_ok"] += 1
                device_state["last_ocr_ms"] = elapsed_ms
                device_state["last_trigger"] = trigger
                device_state["last_scan_at"] = now_hms
                device_state["last_text"] = extracted_text
                device_state["last_pdf"] = pdf_name
                device_state["last_docx"] = docx_name

            notify_mcu("OK!")
            result_payload = {
                "text": extracted_text,
                "raw_text": raw_text,
                "corrections_count": corrected["corrections_count"],
                "pdf": pdf_name,
                "docx": docx_name,
                "ocr_ms": elapsed_ms,
                "trigger": trigger,
                "timestamp": now_hms,
            }
            mqtt_publish("result", result_payload)
            publish_telemetry()
            return {
                "text": extracted_text,
                "raw_text": raw_text,
                "corrections_count": corrected["corrections_count"],
                "tokens": corrected["tokens"],
                "pdf": pdf_name,
                "docx": docx_name,
            }, 200
        except Exception as exc:
            with state_lock:
                device_state["scans_total"] += 1
                device_state["scans_err"] += 1
                device_state["last_trigger"] = trigger
                device_state["last_scan_at"] = datetime.now().strftime("%H:%M:%S")
            notify_mcu("ERR")
            publish_telemetry()
            return {"error": f"OCR failed: {exc}"}, 500


@app.route("/scan", methods=["POST"])
def scan():
    body_in = request.get_json(silent=True) or {}
    lang = str(body_in.get("lang") or "auto").lower()
    try:
        crop = float(body_in.get("crop") or 0.7)
    except (TypeError, ValueError):
        crop = 0.7
    mode = str(body_in.get("mode") or "doc").lower()
    body, code = perform_scan(trigger="web", lang=lang, crop=crop, mode=mode)
    return jsonify(body), code


@app.route("/api/export", methods=["POST"])
def api_export():
    body_in = request.get_json(silent=True) or {}
    text = str(body_in.get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text to export"}), 400

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_name = f"handwriting_{stamp}.pdf"
    docx_name = f"handwriting_{stamp}.docx"
    save_to_pdf(text, os.path.join(OUTPUT_DIR, pdf_name))
    save_to_word(text, os.path.join(OUTPUT_DIR, docx_name))

    with state_lock:
        device_state["last_text"] = text
        device_state["last_pdf"] = pdf_name
        device_state["last_docx"] = docx_name
    return jsonify({"text": text, "pdf": pdf_name, "docx": docx_name})


@app.route("/files/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


def start_web_server():
    mqtt_connect()
    threading.Thread(target=_telemetry_loop, daemon=True).start()
    notify_mcu("RDY")
    app.run(host="0.0.0.0", port=5001, threaded=True)


threading.Thread(target=start_web_server, daemon=True).start()

# Mandatory App Lab entry point
App.run()