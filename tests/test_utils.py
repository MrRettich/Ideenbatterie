"""
Unit tests for pure utility functions in the tools/ scripts.

No Flask, no network, no ML model required — just torch and sqlite3.
"""
import sys
import sqlite3
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_src/ideenbatterie/tools"))

from embeddings_build import mean_pool, table_exists, ensure_embeddings_table


# ── mean_pool ─────────────────────────────────────────────────────────────────

def test_mean_pool_uniform_mask():
    """All tokens equally weighted when mask is all ones."""
    # shape: (batch=1, seq=3, dim=4)
    hidden = torch.tensor([[[1., 2., 3., 4.],
                             [5., 6., 7., 8.],
                             [9., 10., 11., 12.]]])
    mask = torch.ones(1, 3, dtype=torch.long)
    result = mean_pool(hidden, mask)
    expected = torch.tensor([[5., 6., 7., 8.]])  # row-wise mean
    assert torch.allclose(result, expected)


def test_mean_pool_respects_mask():
    """Masked-out tokens (mask=0) must not contribute to the mean."""
    hidden = torch.tensor([[[1., 0.],
                             [3., 0.],
                             [99., 99.]]])  # third token should be ignored
    mask = torch.tensor([[1, 1, 0]])
    result = mean_pool(hidden, mask)
    expected = torch.tensor([[2., 0.]])  # mean of first two tokens only
    assert torch.allclose(result, expected)


def test_mean_pool_single_token():
    hidden = torch.tensor([[[7., 3., 5.]]])
    mask = torch.ones(1, 1, dtype=torch.long)
    result = mean_pool(hidden, mask)
    assert torch.allclose(result, torch.tensor([[7., 3., 5.]]))


def test_mean_pool_batch_shape():
    """Output shape is (batch, dim), independent of sequence length."""
    hidden = torch.ones(4, 6, 8)
    mask = torch.ones(4, 6, dtype=torch.long)
    result = mean_pool(hidden, mask)
    assert result.shape == (4, 8)


def test_mean_pool_all_masked_does_not_divide_by_zero():
    """All-zero mask should not produce NaN (clamped denominator)."""
    hidden = torch.ones(1, 3, 4)
    mask = torch.zeros(1, 3, dtype=torch.long)
    result = mean_pool(hidden, mask)
    assert not torch.isnan(result).any()


# ── table_exists ──────────────────────────────────────────────────────────────

def test_table_exists_true():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE foo (id INTEGER)")
    assert table_exists(con.cursor(), "foo") is True
    con.close()


def test_table_exists_false():
    con = sqlite3.connect(":memory:")
    assert table_exists(con.cursor(), "nonexistent") is False
    con.close()


def test_table_exists_case_sensitive():
    """SQLite table names are case-sensitive in sqlite_master queries."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE MyTable (id INTEGER)")
    cur = con.cursor()
    assert table_exists(cur, "MyTable") is True
    assert table_exists(cur, "mytable") is False
    con.close()


# ── ensure_embeddings_table ───────────────────────────────────────────────────

def test_ensure_embeddings_table_creates_table():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE artifacts (id INTEGER PRIMARY KEY)")
    cur = con.cursor()
    ensure_embeddings_table(cur)
    assert table_exists(cur, "embeddings") is True
    con.close()


def test_ensure_embeddings_table_correct_columns():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE artifacts (id INTEGER PRIMARY KEY)")
    cur = con.cursor()
    ensure_embeddings_table(cur)
    cols = {row[1] for row in cur.execute("PRAGMA table_info(embeddings)")}
    assert {"a_id", "embedding_json", "ts"} <= cols
    con.close()


def test_ensure_embeddings_table_idempotent():
    """Calling twice must not raise — CREATE TABLE IF NOT EXISTS semantics."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE artifacts (id INTEGER PRIMARY KEY)")
    cur = con.cursor()
    ensure_embeddings_table(cur)
    ensure_embeddings_table(cur)  # second call must be a no-op
    con.close()
