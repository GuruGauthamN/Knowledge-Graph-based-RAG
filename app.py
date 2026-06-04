from flask import Flask, render_template, request, jsonify
import os, sys, threading, time, webbrowser
from threading import Timer
from dotenv import load_dotenv
from graph_rag_vectorv4 import GraphRAGEngine

app = Flask(__name__)

# ---------- PATHS ----------
BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(BASE_DIR, ".env")
BACKEND_LOG = os.path.join(BASE_DIR, "backend.log")

load_dotenv(ENV_PATH)

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
OPENAI_KEY = os.getenv("OPENAI_KEY", "") or os.getenv("OPENAI_API_KEY", "")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1")

_engine = None
_engine_lock = threading.Lock()
_engine_ready = False
_engine_error = None


def resolve_path(filename: str) -> str:
    return os.path.join(BASE_DIR, filename)


def get_engine():
    global _engine, _engine_ready, _engine_error
    with _engine_lock:
        if _engine is None:
            try:
                _engine = GraphRAGEngine(
                    neo4j_uri=NEO4J_URI,
                    neo4j_user=NEO4J_USER,
                    neo4j_pw=NEO4J_PASSWORD,
                    openai_key=OPENAI_KEY,
                    embed_model=OPENAI_EMBED_MODEL,
                    chat_model=OPENAI_MODEL,
                )
                _engine_ready = True
                _engine_error = None
            except Exception as exc:
                _engine_ready = False
                _engine_error = str(exc)
                raise
    return _engine


def warm_engine():
    try:
        get_engine()
    except Exception as exc:
        app.logger.error("Engine warm-up failed: %s", exc)


def log_interaction(question: str, answer: str):
    try:
        with open(BACKEND_LOG, "a", encoding="utf-8") as logf:
            logf.write("\n===== QUESTION =====\n")
            logf.write(question + "\n")
            logf.write("----- ANSWER -----\n")
            logf.write(answer + "\n")
            logf.write("===== END =====\n")
    except OSError:
        pass


# kick off warm-up thread immediately so embeddings load in background
threading.Thread(target=warm_engine, daemon=True).start()


# ---------- ROUTES ----------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    user_question = request.json.get("question", "").strip()
    mode = (request.json.get("mode") or "retrieval").lower()
    if mode not in ("retrieval", "hybrid"):
        mode = "retrieval"
    if not user_question:
        return jsonify({"answer": "Please enter a question."})

    try:
        engine = get_engine()
        answer = engine.answer(user_question, mode=mode).strip()
        if not answer:
            answer = "[No response returned]"
        log_interaction(user_question, answer)
        return jsonify({"answer": answer})
    except Exception as exc:
        return jsonify({"answer": f"Error: {exc}"})


@app.route("/status")
def status():
    return jsonify({"ready": _engine_ready, "error": _engine_error})


@app.route("/shutdown", methods=["POST"])
def shutdown():
    func = request.environ.get("werkzeug.server.shutdown")
    if func is None:
        os._exit(0)
    func()
    eng = _engine
    if eng:
        eng.close()
    return "Server shutting down..."


def open_browser():
    webbrowser.open_new("http://127.0.0.1:8080")


def auto_exit_after_timeout(seconds=900):
    time.sleep(seconds)
    eng = _engine
    if eng:
        eng.close()
    os._exit(0)


if __name__ == "__main__":
    Timer(1.5, open_browser).start()
    threading.Thread(target=auto_exit_after_timeout, daemon=True).start()
    app.run(host="0.0.0.0", port=8080, debug=False)
