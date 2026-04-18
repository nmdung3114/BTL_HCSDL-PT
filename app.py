# =============================================================================
# GIAI DOAN 5: WEB SERVER (Flask Backend)
# =============================================================================
# Nhiem vu:
#   - Phuc vu giao dien HTML (index.html)
#   - POST /api/search: Nhan file WAV, goi search_engine, tra JSON
#   - GET  /api/audio/<filename>: Phat file WAV nguon de HTML <audio> nghe
#   - GET  /api/status: Kiem tra trang thai CSDL
# =============================================================================

import os
import tempfile
from flask import Flask, request, jsonify, send_from_directory, render_template, send_file
from search_engine import run_search, get_collection

# ──────────────────────────────────────────────
# KHOI TAO FLASK
# ──────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR  = os.path.join(BASE_DIR, "ViSpeech_500_Male_5s")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, "templates"),
            static_folder=os.path.join(BASE_DIR, "static"))

# Tat cache Jinja2 de template luon duoc doc moi tu file
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "ogg", "flac"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.after_request
def add_no_cache(response):
    """Them header no-cache cho HTML va static files de browser khong cache cu."""
    if response.content_type.startswith("text/html") or \
       response.content_type.startswith("text/css") or \
       response.content_type.startswith("application/javascript"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

@app.route("/favicon.ico")
def favicon():
    """Tra ve favicon mac dinh de tranh loi 404 tren browser."""
    return '', 204

@app.route("/")
def index():
    """Phuc vu trang chu (giao dien chinh)."""
    return render_template("index.html")

@app.route("/api/status")
def api_status():
    """Kiem tra CSDL da san sang chua."""
    try:
        col = get_collection()
        count = col.count()
        return jsonify({
            "ok":    True,
            "count": count,
            "message": f"CSDL san sang: {count} ban ghi trong ChromaDB."
        })
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)}), 500

@app.route("/api/search", methods=["POST"])
def api_search():
    """
    Endpoint tim kiem chinh.
    Nhan: multipart/form-data chua truong 'audio' la file am thanh.
    Tra ve: JSON chua Top 5 ket qua + metadata doi chieu.
    """
    if "audio" not in request.files:
        return jsonify({"error": "Khong tim thay truong 'audio' trong request."}), 400

    file = request.files["audio"]

    if file.filename == "":
        return jsonify({"error": "Ten file trong."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"Dinh dang file khong ho tro. Chi chap nhan: {ALLOWED_EXTENSIONS}"}), 400

    # Luu file tam thoi
    suffix = "." + file.filename.rsplit(".", 1)[1].lower()
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=UPLOAD_DIR)
    try:
        file.save(tmp_file.name)
        tmp_file.close()

        # Goi dong co tim kiem (Giai doan 4)
        result = run_search(tmp_file.name)

        return jsonify(result)

    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Loi xu ly: {str(e)}"}), 500
    finally:
        # Don dep file tam
        if os.path.exists(tmp_file.name):
            os.remove(tmp_file.name)

@app.route("/api/audio/<path:filename>")
def serve_audio(filename):
    """
    Phuc vu file WAV goc tu thu muc ViSpeech_500_Male_5s
    de HTML <audio> co the phat truc tiep.
    """
    safe_name = os.path.basename(filename)   # Bao mat: khong cho di ra ngoai thu muc
    return send_from_directory(AUDIO_DIR, safe_name)

# ──────────────────────────────────────────────
# KHOI DONG SERVER
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  CBAR — Content-Based Audio Retrieval")
    print("  Giai doan 5: Khoi dong Web Server (Flask)")
    print("=" * 60)
    print(f"  Thu muc audio: {AUDIO_DIR}")
    print(f"  Truy cap tai: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    # use_reloader=False: Tranh Flask tu dong restart khi dang xu ly request lon
    # threaded=True: Moi request chay tren thread rieng, khong bi block
    app.run(
        debug=False,
        host="0.0.0.0",
        port=5000,
        threaded=True,
        use_reloader=False
    )
