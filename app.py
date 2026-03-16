# app.py
from pathlib import Path
import json, time, sqlite3, subprocess, sys, shutil, threading, queue
from typing import Tuple

from flask import Flask, jsonify, request, render_template, send_file
from flask_cors import CORS

# --------------------
# Config (anpassen)
# --------------------
SCRIPT_DIR = Path(__file__).resolve().parent          # Projekt-Root
INDEX_PATH = SCRIPT_DIR / "sql/hnsw/hnsw_index.bin"
DB_PATH    = SCRIPT_DIR / "sql/db/ideenbatterie.db"
TOOLS_DIR  = SCRIPT_DIR / "tools"                     # enthält embeddings_build.py & index_build_hnsw.py

# Subprocess-Defaults
PYTHON_EXE   = sys.executable
SP_TIMEOUT_S = 1200  # konservativer Timeout pro Build-Schritt

# --------------------
# Flask
# --------------------
app = Flask(__name__)
CORS(app)

# --------------------
# Task Queue  [TASK-01]
# Serialisiert alle Indexierungsjobs – ein einziger Worker-Thread
# verhindert RAM-Überlastung durch gleichzeitige ML-Modell-Loads.
# --------------------
_index_queue: queue.Queue = queue.Queue()

# --------------------
# DB helpers
# --------------------
def db():
    con = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    con.row_factory = sqlite3.Row
    # pragmas für weniger Lock-Konflikte + bessere Performance
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA temp_store=MEMORY;")
    con.execute("PRAGMA busy_timeout=5000;")
    return con

def ensure_edges_table(con):
    con.execute("""
        CREATE TABLE IF NOT EXISTS edges(
            src  INTEGER NOT NULL,
            dst  INTEGER NOT NULL,
            w    REAL    NOT NULL,
            kind TEXT    NOT NULL DEFAULT 'semantic',
            ts   INTEGER,
            PRIMARY KEY (src, dst, kind)
        )
    """)

def ensure_schema():
    con = db()
    cur = con.cursor()

    # artifacts
    cur.execute("""
    CREATE TABLE IF NOT EXISTS artifacts (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        title            TEXT,
        content          TEXT,
        content_md       TEXT,
        origin           TEXT,
        ts               INTEGER,
        type             TEXT,          -- idea | question | answer
        tags             TEXT,          -- JSON-Array
        research_question TEXT,
        node_color       TEXT,
        node_scale       REAL,
        creator_alias    TEXT,
        publish          INTEGER DEFAULT 0,
        status           TEXT
    );""")

    # Spalten nachrüsten (idempotent)
    for col_sql in [
        "ALTER TABLE artifacts ADD COLUMN type TEXT",
        "ALTER TABLE artifacts ADD COLUMN tags TEXT",
        "ALTER TABLE artifacts ADD COLUMN research_question TEXT",
        "ALTER TABLE artifacts ADD COLUMN ts INTEGER",
        "ALTER TABLE artifacts ADD COLUMN node_color TEXT",
        "ALTER TABLE artifacts ADD COLUMN node_scale REAL",
        "ALTER TABLE artifacts ADD COLUMN creator_alias TEXT",
        "ALTER TABLE artifacts ADD COLUMN publish INTEGER DEFAULT 0",
        "ALTER TABLE artifacts ADD COLUMN status TEXT",
    ]:
        try:
            cur.execute(col_sql)
        except sqlite3.OperationalError:
            pass

    # Sicherheits-Migration: alle bestehenden Fragen ohne expliziten Status auf 'pending' setzen.
    cur.execute("""
        UPDATE artifacts
        SET status = 'pending'
        WHERE type = 'question'
          AND (status IS NULL OR LOWER(status) NOT IN ('approved', 'pending', 'disapproved'))
    """)

    # embeddings (nur Schema; Befüllung übernimmt embeddings_build.py)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        a_id           INTEGER PRIMARY KEY,
        embedding_json TEXT NOT NULL,
        ts             INTEGER NOT NULL,
        FOREIGN KEY(a_id) REFERENCES artifacts(id) ON DELETE CASCADE
    );""")

    # words (Vokabular für den Ideen-Modus)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS words (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        category TEXT,
        word     TEXT
    );""")

    # edges (von Index-Tool befüllt)
    ensure_edges_table(con)

    # View, die embeddings_build.py erwartet
    cur.execute("""
    CREATE VIEW IF NOT EXISTS emb_text AS
    SELECT id AS a_id, content AS src
    FROM artifacts
    WHERE content IS NOT NULL AND TRIM(content) <> '';
    """)

    con.commit()
    con.close()

# --------------------
# Tool-Aufrufe (extern)
# --------------------
def run_embeddings_build(force: bool = False, purge: bool = False) -> dict:
    """Ruft tools/embeddings_build.py auf (fehlende Embeddings werden gebaut)."""
    cmd = [PYTHON_EXE, str(TOOLS_DIR / "embeddings_build.py")]
    if force:
        cmd.append("--force")
    if purge:
        cmd.append("--purge")
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=SP_TIMEOUT_S, cwd=TOOLS_DIR
        )
        return {
            "ok": res.returncode == 0,
            "code": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "cmd": cmd,
        }
    except subprocess.TimeoutExpired as e:
        return {"ok": False, "code": -1, "stdout": e.stdout, "stderr": "Timeout", "cmd": cmd}

def run_index_build(pad_self_edges: bool = False) -> dict:
    """Ruft tools/index_build_hnsw.py auf (schreibt/aktualisiert edges aus Embeddings)."""
    cmd = [PYTHON_EXE, str(TOOLS_DIR / "index_build_hnsw.py")]
    if pad_self_edges:
        cmd.append("--pad-self-edges")
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=SP_TIMEOUT_S, cwd=TOOLS_DIR
        )
        return {
            "ok": res.returncode == 0,
            "code": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "cmd": cmd,
        }
    except subprocess.TimeoutExpired as e:
        return {"ok": False, "code": -1, "stdout": e.stdout, "stderr": "Timeout", "cmd": cmd}

def run_index_upsert_one(a_id: int,
                        pad_self_edges: bool = True,
                        threshold: float = 0.95,
                        top_k: int = 5) -> dict:
    """Calls tools/index_upsert_one.py for a single new artifact."""
    cmd = [
        PYTHON_EXE,
        str(TOOLS_DIR / "index_upsert_one.py"),
        "--id", str(a_id),
        "--top-k", str(top_k),
        "--sim-threshold", str(threshold),
    ]

    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=SP_TIMEOUT_S,
            cwd=TOOLS_DIR,
        )
        return {
            "ok": res.returncode == 0,
            "code": res.returncode,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "cmd": cmd,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "code": -1,
            "stdout": "",
            "stderr": "Timeout",
            "cmd": cmd,
        }

# --------------------
# Graph JSON
# --------------------
def fetch_graph() -> Tuple[list, list]:
    """Build nodes/links JSON; anonymisiert abgelehnte Fragen."""
    con = db()
    nodes = []
    for r in con.execute("""
            SELECT id, title, ts, node_color, node_scale, creator_alias, type, status
            FROM artifacts
        """).fetchall():
        disapproved = (r["type"] == "question" and r["status"] == "disapproved")
        nodes.append({
            "id": r["id"],
            "title":   None if disapproved else r["title"],
            "ts":      r["ts"],
            "node_color": r["node_color"],
            "node_scale": r["node_scale"],
            "creator": None if disapproved else r["creator_alias"],
            "type":    r["type"],
        })
    links = [
        {"source": r["src"], "target": r["dst"], "w": r["w"]}
        for r in con.execute("SELECT src, dst, w FROM edges").fetchall()
    ]
    con.close()
    return nodes, links

# --------------------
# Routes
# --------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route('/mode/idea')
def mode_idea():
    return render_template('mode_idea.html')

@app.route('/mode/question')
def mode_question():
    return render_template('mode_question.html')

@app.route('/mode/answer')
def mode_answer():
    return render_template('mode_answer.html')

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/api/data")
def api_data():
    nodes, links = fetch_graph()
    return jsonify({"nodes": nodes, "links": links})

@app.post("/api/add")
def api_add():
    payload = request.get_json(force=True) or {}
    title   = (payload.get("title")   or "").strip()
    content = (payload.get("content") or "").strip()
    origin  = (payload.get("origin")  or "api").strip()
    type_   = (payload.get("type")    or "idea").strip()
    research_question = (payload.get("research_question") or "").strip()
    tags    = payload.get("tags") or []

    if not content:
        return jsonify({"ok": False, "error": "content required"}), 400

    ts_now = int(time.time())
    if not title:
        title = f"{type_.capitalize()} {ts_now}"
    content_md = f"# {title}\n\n---\n\n## Inhalt\n{content}"

    # Fragen immer als 'pending' eintragen – serverseitig erzwungen.
    status = "pending" if type_ == "question" else None

    con = db()
    try:
        cur = con.cursor()
        cur.execute("BEGIN IMMEDIATE")
        cur.execute("""
            INSERT INTO artifacts (title, content, content_md, origin, ts, type, tags, research_question, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (title, content, content_md, origin, ts_now, type_, json.dumps(tags, ensure_ascii=False), research_question, status))
        new_id = cur.lastrowid
        con.commit()
    except sqlite3.OperationalError as e:
        try: con.rollback()
        except: pass
        msg = str(e).lower()
        if "locked" in msg:
            return jsonify({"ok": False, "error": "database is locked"}), 503
        return jsonify({"ok": False, "error": str(e)}), 500
    finally:
        try: con.close()
        except: pass

    _index_queue.put(new_id)
    return jsonify({"ok": True, "id": new_id}), 200

@app.get("/api/words")
def api_words():
    """
    Gibt alle Wörter aus der words-Tabelle zurück.
    Optional:
    ?category=energie   -> nur Wörter dieser Kategorie
    ?limit=50           -> max. Anzahl (Default 100)
    ?random=1           -> zufällige Reihenfolge
    """
    category = request.args.get("category")
    limit    = int(request.args.get("limit", 100))
    random   = request.args.get("random") == "1"

    con = db()
    cur = con.cursor()

    sql = "SELECT id, category, word FROM words"
    params = []

    if category:
        sql += " WHERE category = ?"
        params.append(category)

    if random:
        sql += " ORDER BY RANDOM()"
    else:
        sql += " ORDER BY category, word"

    sql += f" LIMIT {limit}"

    rows = cur.execute(sql, params).fetchall()
    con.close()

    return jsonify([dict(r) for r in rows])

@app.get("/api/questions")
def api_questions():
    """Fragen für den Answer-Modus: nur approved."""
    con = db()
    rows = con.execute("""
        SELECT id, title, content, research_question
        FROM artifacts
        WHERE type = 'question'
          AND LOWER(status) = 'approved'
          AND content IS NOT NULL AND TRIM(content) <> ''
        ORDER BY ts DESC
        LIMIT 200
    """).fetchall()
    con.close()
    return jsonify([dict(r) for r in rows]), 200

# --------------------
# Hintergrund-Indexierung
# --------------------
def _background_index(new_id: int):
    """Läuft im Worker-Thread; baut Embedding + Index für new_id."""
    run_embeddings_build(force=False, purge=False)
    if INDEX_PATH.exists():
        res = run_index_upsert_one(new_id, threshold=0.95, top_k=5)
        if not res["ok"]:
            run_index_build(pad_self_edges=False)
    else:
        run_index_build(pad_self_edges=False)

def _index_worker():
    """Persistenter Worker-Thread – verarbeitet _index_queue serialisiert."""
    while True:
        new_id = _index_queue.get()
        try:
            _background_index(new_id)
        except Exception:
            pass
        finally:
            _index_queue.task_done()

# --------------------
# DB-Backup
# --------------------
@app.post("/api/backup")
def api_backup():
    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    dest = DB_PATH.parent / f"ideenbatterie_backup_{ts}.db"
    try:
        shutil.copy2(DB_PATH, dest)
        return jsonify({"ok": True, "file": dest.name})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# --------------------
# DB-Download
# --------------------
@app.get("/api/db/download")
def api_db_download():
    """Sendet die aktuelle DB als Download an den Browser."""
    return send_file(DB_PATH, as_attachment=True, download_name="ideenbatterie.db")

# --------------------
# Statistik
# --------------------
@app.get("/api/stats")
def api_stats():
    """Anzahl Artefakte nach Typ."""
    con = db()
    stats = {
        "ideas":              con.execute("SELECT COUNT(*) FROM artifacts WHERE type='idea'").fetchone()[0],
        "questions":          con.execute("SELECT COUNT(*) FROM artifacts WHERE type='question'").fetchone()[0],
        "questions_pending":  con.execute("SELECT COUNT(*) FROM artifacts WHERE type='question' AND LOWER(status)='pending'").fetchone()[0],
        "answers":            con.execute("SELECT COUNT(*) FROM artifacts WHERE type='answer'").fetchone()[0],
    }
    con.close()
    return jsonify(stats)

# --------------------
# Fragen-Freigabe (Admin)
# --------------------
@app.get("/api/questions/pending")
def api_questions_pending():
    """Gibt Fragen zurück, die noch nicht freigegeben sind (nur pending, kein disapproved)."""
    con = db()
    rows = con.execute("""
        SELECT id, title, content, ts
        FROM artifacts
        WHERE type = 'question'
          AND LOWER(status) = 'pending'
          AND content IS NOT NULL AND TRIM(content) != ''
        ORDER BY ts DESC
        LIMIT 100
    """).fetchall()
    con.close()
    return jsonify([dict(r) for r in rows])

@app.post("/api/questions/<int:q_id>/approve")
def api_approve_question(q_id):
    """Setzt status='approved' für eine Frage."""
    con = db()
    con.execute(
        "UPDATE artifacts SET status='approved' WHERE id=? AND type='question'",
        (q_id,)
    )
    con.commit()
    con.close()
    return jsonify({"ok": True})

@app.post("/api/questions/<int:q_id>/disapprove")
def api_disapprove_question(q_id):
    """Setzt status='disapproved'; Frage bleibt im Graph, Inhalt wird anonymisiert."""
    con = db()
    con.execute(
        "UPDATE artifacts SET status='disapproved' WHERE id=? AND type='question'",
        (q_id,)
    )
    con.commit()
    con.close()
    return jsonify({"ok": True})

# --------------------
# Admin: Manuell triggern
# --------------------
@app.post("/api/rebuild/embeddings")
def api_rebuild_embeddings():
    force = request.args.get("force") == "1"
    purge = request.args.get("purge") == "1"
    res = run_embeddings_build(force=force, purge=purge)
    return jsonify(res), (200 if res["ok"] else 500)

@app.post("/api/rebuild/index")
def api_rebuild_index():
    pad = request.args.get("pad_self_edges") == "1"
    res = run_index_build(pad_self_edges=pad)
    return jsonify(res), (200 if res["ok"] else 500)

# --------------------
# Main
# --------------------
if __name__ == "__main__":
    ensure_schema()
    threading.Thread(target=_index_worker, daemon=True).start()
    app.run(host="127.0.0.1", port=5001, debug=True)
