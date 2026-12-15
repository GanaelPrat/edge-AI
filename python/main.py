import glob
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime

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
    import flask, rapidocr, onnxruntime, docx, fpdf
except ImportError:
    pkgs = ["flask", "rapidocr", "onnxruntime", "python-docx", "fpdf2"]
    if shutil.which("uv"):
        subprocess.check_call(["uv", "pip", "install", "--target", PKG_DIR, *pkgs])
    else:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--target", PKG_DIR, *pkgs])
    _clean_duplicate_cv2()

import cv2
from rapidocr import RapidOCR
from flask import Flask, jsonify, render_template_string, send_from_directory
from docx import Document
from fpdf import FPDF
from arduino.app_utils import App, Bridge

OUTPUT_DIR = "/home/arduino/Documents/scans"
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)
ocr_engine = RapidOCR()
camera_lock = threading.Lock()


def open_usb_camera():
    """Find the first working UVC webcam node (often /dev/video2 on UNO Q)."""
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"[Camera] Connected on /dev/video{idx}")
                return cap
        cap.release()
    raise RuntimeError("No USB camera found on /dev/video0..5")


camera = open_usb_camera()


def notify_mcu(status: str):
    """Send non-blocking status update to STM32 LED matrix."""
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


HTML_PAGE = """
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>UNO Q Handwriting Scanner</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 760px; margin: 24px auto; padding: 0 16px; background: #111; color: #eee; }
    img { width: 100%; border-radius: 10px; border: 1px solid #333; background: #000; }
    button { background: #00979d; color: #fff; border: none; padding: 14px 22px; font-size: 16px; border-radius: 8px; cursor: pointer; margin-top: 12px; }
    button:disabled { opacity: 0.5; }
    pre { background: #1e1e1e; padding: 14px; border-radius: 8px; white-space: pre-wrap; border: 1px solid #333; }
    a.dl { display: inline-block; margin-right: 14px; color: #4dd0e1; font-weight: bold; }
  </style>
</head>
<body>
  <h2>Arduino UNO Q — Handwriting to PDF &amp; Word</h2>
  <img id="preview" src="/snapshot" alt="Camera preview" />
  <div>
    <button id="scanBtn" onclick="runScan()">Capture &amp; Convert</button>
    <span id="status" style="margin-left:12px;">Ready</span>
  </div>
  <h3>Recognized Text</h3>
  <pre id="output">Point the camera at clear handwriting on white paper, then click Capture &amp; Convert.</pre>
  <div id="links"></div>

  <script>
    setInterval(() => {
      document.getElementById('preview').src = '/snapshot?t=' + Date.now();
    }, 800);

    async function runScan() {
      const btn = document.getElementById('scanBtn');
      const status = document.getElementById('status');
      btn.disabled = true;
      status.textContent = 'Running AI OCR...';
      try {
        const res = await fetch('/scan', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Scan failed');
        document.getElementById('output').textContent = data.text || '(No text detected)';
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


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/snapshot")
def snapshot():
    with camera_lock:
        ok, frame = camera.read()
    if not ok:
        return ("Camera read failed", 500)
    _, jpeg = cv2.imencode(".jpg", frame)
    return jpeg.tobytes(), 200, {"Content-Type": "image/jpeg"}


@app.route("/scan", methods=["POST"])
def scan():
    notify_mcu("OCR")
    with camera_lock:
        # Flush buffered frame so we capture the newest image
        camera.grab()
        ok, frame = camera.read()

    if not ok or frame is None:
        notify_mcu("ERR")
        return jsonify({"error": "Failed to capture frame from camera"}), 500

    # Light grayscale + contrast boost improves faint pen ink detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.convertScaleAbs(gray, alpha=1.25, beta=10)

    result, _ = ocr_engine(enhanced)
    if not result:
        notify_mcu("ERR")
        return jsonify({"error": "No handwriting detected. Improve lighting or focus."}), 422

    # Sort detected text lines top-to-bottom
    result.sort(key=lambda item: item[0][0][1])
    extracted_text = "\n".join(line[1] for line in result)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_name = f"handwriting_{stamp}.pdf"
    docx_name = f"handwriting_{stamp}.docx"

    save_to_pdf(extracted_text, os.path.join(OUTPUT_DIR, pdf_name))
    save_to_word(extracted_text, os.path.join(OUTPUT_DIR, docx_name))

    notify_mcu("OK!")
    return jsonify({"text": extracted_text, "pdf": pdf_name, "docx": docx_name})


@app.route("/files/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


def start_web_server():
    notify_mcu("RDY")
    app.run(host="0.0.0.0", port=5001, threaded=True)


threading.Thread(target=start_web_server, daemon=True).start()

# Mandatory App Lab entry point
App.run()