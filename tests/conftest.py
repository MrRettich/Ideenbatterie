"""
Shared pytest fixtures for Ideenbatterie tests.

Patches app.DB_PATH to a temp SQLite file so tests never touch the real DB.
"""
import sys
import sqlite3
from pathlib import Path

import pytest

# Make app.py importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def app_db(tmp_path, monkeypatch):
    """
    Flask app with DB_PATH redirected to a fresh temp database.

    Yields the patched app module so individual tests can inspect DB state
    directly via app_db.DB_PATH if needed.
    """
    import app as flask_app

    db_file = tmp_path / "test_ideenbatterie.db"
    monkeypatch.setattr(flask_app, "DB_PATH", db_file)

    flask_app.ensure_schema()

    # words table is not created by ensure_schema (populated externally)
    con = sqlite3.connect(str(db_file))
    con.execute("CREATE TABLE IF NOT EXISTS words (id INTEGER, category TEXT, word TEXT)")
    con.commit()
    con.close()

    yield flask_app


@pytest.fixture
def client(app_db):
    """Flask test client backed by the temp database."""
    app_db.app.config["TESTING"] = True
    with app_db.app.test_client() as c:
        yield c
