"""
Flask API endpoint tests.

All tests use an in-process Flask test client with a temp SQLite database.
Background indexing (embeddings + HNSW) is mocked out — we're testing
the HTTP layer and business logic, not the ML pipeline.
"""
import sqlite3
import time
from unittest.mock import patch, MagicMock


# ── /health ───────────────────────────────────────────────────────────────────

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["ok"] is True


# ── /api/data ─────────────────────────────────────────────────────────────────

def test_api_data_empty(client):
    r = client.get("/api/data")
    assert r.status_code == 200
    body = r.get_json()
    assert "nodes" in body and "links" in body
    assert body["nodes"] == []
    assert body["links"] == []


def test_api_data_returns_artifact(client, app_db):
    con = sqlite3.connect(str(app_db.DB_PATH))
    con.execute(
        "INSERT INTO artifacts (title, content, type, ts, node_color, node_scale) VALUES (?,?,?,?,?,?)",
        ("Test Idee", "Ein Test", "idea", int(time.time()), "#00ff00", 1.0),
    )
    con.commit()
    con.close()

    body = client.get("/api/data").get_json()
    assert len(body["nodes"]) == 1
    assert body["nodes"][0]["title"] == "Test Idee"
    assert body["links"] == []


# ── /api/add ──────────────────────────────────────────────────────────────────

def test_api_add_requires_content(client):
    r = client.post("/api/add", json={})
    assert r.status_code == 400
    assert r.get_json()["ok"] is False


@patch("threading.Thread")
def test_api_add_idea(mock_thread, client):
    mock_thread.return_value = MagicMock()
    r = client.post("/api/add", json={"content": "Tolle Idee", "type": "idea"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True
    assert isinstance(body["id"], int)


@patch("threading.Thread")
def test_api_add_question_always_pending(mock_thread, client, app_db):
    """Questions must be stored as 'pending' regardless of what the client sends."""
    mock_thread.return_value = MagicMock()

    # Client tries to sneak in status='approved' — server must ignore it
    r = client.post("/api/add", json={
        "content": "Warum ist Energie wichtig?",
        "type": "question",
        "status": "approved",
    })
    assert r.status_code == 200
    artifact_id = r.get_json()["id"]

    con = sqlite3.connect(str(app_db.DB_PATH))
    row = con.execute("SELECT status FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
    con.close()
    assert row[0] == "pending", "question must be stored as 'pending', not 'approved'"


@patch("threading.Thread")
def test_api_add_idea_status_is_null(mock_thread, client, app_db):
    """Ideas and answers should have NULL status (moderation doesn't apply)."""
    mock_thread.return_value = MagicMock()

    r = client.post("/api/add", json={"content": "Eine Idee", "type": "idea"})
    artifact_id = r.get_json()["id"]

    con = sqlite3.connect(str(app_db.DB_PATH))
    row = con.execute("SELECT status FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
    con.close()
    assert row[0] is None


@patch("threading.Thread")
def test_api_add_auto_generates_title(mock_thread, client, app_db):
    """When no title is provided, a default title should be generated."""
    mock_thread.return_value = MagicMock()

    r = client.post("/api/add", json={"content": "Inhalt ohne Titel", "type": "idea"})
    artifact_id = r.get_json()["id"]

    con = sqlite3.connect(str(app_db.DB_PATH))
    row = con.execute("SELECT title FROM artifacts WHERE id=?", (artifact_id,)).fetchone()
    con.close()
    assert row[0] is not None and row[0] != ""


# ── /api/questions ────────────────────────────────────────────────────────────

def test_api_questions_empty(client):
    r = client.get("/api/questions")
    assert r.status_code == 200
    assert r.get_json() == []


def test_api_questions_only_approved(client, app_db):
    """Only questions with status='approved' should appear."""
    ts = int(time.time())
    con = sqlite3.connect(str(app_db.DB_PATH))
    con.executemany(
        "INSERT INTO artifacts (title, content, type, ts, status) VALUES (?,?,?,?,?)",
        [
            ("Pending Q",  "Noch nicht freigegeben", "question", ts, "pending"),
            ("Approved Q", "Freigegeben",             "question", ts, "approved"),
            ("Idea",       "Keine Frage",              "idea",     ts, None),
        ],
    )
    con.commit()
    con.close()

    data = client.get("/api/questions").get_json()
    assert len(data) == 1
    assert data[0]["title"] == "Approved Q"


def test_api_questions_excludes_empty_content(client, app_db):
    ts = int(time.time())
    con = sqlite3.connect(str(app_db.DB_PATH))
    con.executemany(
        "INSERT INTO artifacts (title, content, type, ts, status) VALUES (?,?,?,?,?)",
        [
            ("Empty Q",   "",      "question", ts, "approved"),
            ("Blank Q",   "   ",   "question", ts, "approved"),
            ("Valid Q",   "Text",  "question", ts, "approved"),
        ],
    )
    con.commit()
    con.close()

    data = client.get("/api/questions").get_json()
    assert len(data) == 1
    assert data[0]["title"] == "Valid Q"


# ── /api/questions/pending ────────────────────────────────────────────────────

def test_api_questions_pending_empty(client):
    r = client.get("/api/questions/pending")
    assert r.status_code == 200
    assert r.get_json() == []


def test_api_questions_pending_lists_unapproved(client, app_db):
    ts = int(time.time())
    con = sqlite3.connect(str(app_db.DB_PATH))
    con.executemany(
        "INSERT INTO artifacts (title, content, type, ts, status) VALUES (?,?,?,?,?)",
        [
            ("Pending Q",  "Inhalt", "question", ts, "pending"),
            ("Approved Q", "Inhalt", "question", ts, "approved"),
        ],
    )
    con.commit()
    con.close()

    data = client.get("/api/questions/pending").get_json()
    assert len(data) == 1
    assert data[0]["title"] == "Pending Q"


# ── /api/questions/<id>/approve ───────────────────────────────────────────────

def test_api_approve_question(client, app_db):
    ts = int(time.time())
    con = sqlite3.connect(str(app_db.DB_PATH))
    con.execute(
        "INSERT INTO artifacts (title, content, type, ts, status) VALUES (?,?,?,?,?)",
        ("My Q", "Inhalt", "question", ts, "pending"),
    )
    con.commit()
    q_id = con.execute("SELECT last_insert_rowid()").fetchone()[0]
    con.close()

    r = client.post(f"/api/questions/{q_id}/approve")
    assert r.status_code == 200
    assert r.get_json()["ok"] is True

    con = sqlite3.connect(str(app_db.DB_PATH))
    row = con.execute("SELECT status FROM artifacts WHERE id=?", (q_id,)).fetchone()
    con.close()
    assert row[0] == "approved"


def test_api_approve_nonexistent_question(client):
    """Approving a nonexistent ID should still return ok (no-op UPDATE)."""
    r = client.post("/api/questions/99999/approve")
    assert r.status_code == 200
    assert r.get_json()["ok"] is True


# ── /api/backup ───────────────────────────────────────────────────────────────

def test_api_backup_creates_file(client, app_db):
    r = client.post("/api/backup")
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True
    assert body["file"].startswith("powerPlan_backup_")
    assert body["file"].endswith(".db")
    # The backup file should actually exist next to the temp DB
    backup_path = app_db.DB_PATH.parent / body["file"]
    assert backup_path.exists()


# ── /api/words ────────────────────────────────────────────────────────────────

def test_api_words_empty(client):
    r = client.get("/api/words")
    assert r.status_code == 200
    assert r.get_json() == []


def test_api_words_category_filter(client, app_db):
    con = sqlite3.connect(str(app_db.DB_PATH))
    con.executemany(
        "INSERT INTO words (category, word) VALUES (?,?)",
        [("energie", "Sonne"), ("energie", "Wind"), ("wasser", "Regen")],
    )
    con.commit()
    con.close()

    data = client.get("/api/words?category=energie").get_json()
    assert len(data) == 2
    assert {d["word"] for d in data} == {"Sonne", "Wind"}


def test_api_words_limit(client, app_db):
    con = sqlite3.connect(str(app_db.DB_PATH))
    con.executemany(
        "INSERT INTO words (category, word) VALUES (?,?)",
        [(f"cat{i}", f"word{i}") for i in range(10)],
    )
    con.commit()
    con.close()

    data = client.get("/api/words?limit=3").get_json()
    assert len(data) == 3


# ── ensure_schema security migration ─────────────────────────────────────────

def test_ensure_schema_sets_unreviewed_questions_to_pending(tmp_path, monkeypatch):
    """
    ensure_schema() must set questions that lack an explicit status to 'pending'.
    This guards against unmoderated content appearing in Answer mode after a
    DB import or direct DB manipulation.
    """
    import app as flask_app

    db_file = tmp_path / "migration_test.db"
    monkeypatch.setattr(flask_app, "DB_PATH", db_file)

    # Pre-populate the DB with a question that has no status (simulates a
    # pre-moderation DB or direct import)
    con = sqlite3.connect(str(db_file))
    con.execute("""
        CREATE TABLE artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT, content TEXT, content_md TEXT, origin TEXT, ts INTEGER,
            type TEXT, tags TEXT, research_question TEXT,
            node_color TEXT, node_scale REAL, creator_alias TEXT,
            publish INTEGER DEFAULT 0, status TEXT
        )
    """)
    con.execute(
        "INSERT INTO artifacts (title, content, type, status) VALUES (?,?,?,?)",
        ("Old Q", "Inhalt", "question", None),  # NULL status — dangerous
    )
    con.commit()
    con.close()

    # Running ensure_schema should migrate the NULL status to 'pending'
    flask_app.ensure_schema()

    con = sqlite3.connect(str(db_file))
    row = con.execute("SELECT status FROM artifacts WHERE title='Old Q'").fetchone()
    con.close()
    assert row[0] == "pending"
