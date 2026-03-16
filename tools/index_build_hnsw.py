# tools/index_build_hnsw.py
# -------------------------------------------------------------------
# Full-Rebuild:
#  - garantiert pro Node min. 1 "semantic"-Edge (bester Nachbar), auch < threshold
#  - optional self_pad bis TOP_K
#  - PRIMARY KEY (src, dst, kind) in edges
#  - Signaturdatei für Driftschutz
#  - JSON-Status
# -------------------------------------------------------------------
from pathlib import Path
import sqlite3, json, time, hashlib, argparse, random, sys
import numpy as np
import hnswlib

# ─────────────────────────────────────────────────────────────────────
# Pfade
# ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR        = Path(__file__).resolve().parent   # .../tools
IDEENBATTERIE_DIR = SCRIPT_DIR.parent                 # Projekt-Root

DB_PATH    = IDEENBATTERIE_DIR / "sql/db/ideenbatterie.db"
INDEX_PATH = IDEENBATTERIE_DIR / "sql/hnsw/hnsw_index.bin"
SIG_PATH   = INDEX_PATH.with_suffix(".sig")
INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# HNSW / Graph-Parameter
# ─────────────────────────────────────────────────────────────────────
TOP_K             = 5
SIM_THRESHOLD     = 0.95
M                  = 32
EF_CONSTRUCTION    = 200
EF_SEARCH          = 96
HEADROOM_FACTOR    = 1.3
HEADROOM_CONST     = 256

# ─────────────────────────────────────────────────────────────────────
# Utils
# ─────────────────────────────────────────────────────────────────────
def _now_ts() -> int:
    return int(time.time())

def _l2_normalize(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        n = np.linalg.norm(x)
        return x / (n + 1e-12)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (n + 1e-12)

def _vecs_signature(vecs_all: np.ndarray, ids_all: np.ndarray) -> str:
    h = hashlib.sha1()
    h.update(ids_all.astype(np.int64).tobytes())
    h.update(np.ascontiguousarray(vecs_all).astype(np.float32).tobytes())
    return h.hexdigest()

def _rand_nonzero_weight() -> float:
    w = 0.0
    while w == 0.0:
        w = random.uniform(-1.0, 1.0)
        if abs(w) < 1e-9:
            w = 0.0
    return w

def _json_out(obj: dict):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False))
    sys.stdout.flush()

# ─────────────────────────────────────────────────────────────────────
# DB
# ─────────────────────────────────────────────────────────────────────
def ensure_edges_table(cur: sqlite3.Cursor):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS edges (
            src  INTEGER NOT NULL,
            dst  INTEGER NOT NULL,
            w    REAL    NOT NULL,
            kind TEXT    NOT NULL DEFAULT 'semantic',
            ts   INTEGER,
            PRIMARY KEY (src, dst, kind)
        )
    """)

def load_all_embeddings(con: sqlite3.Connection) -> tuple[np.ndarray, np.ndarray]:
    cur = con.cursor()
    cur.execute("SELECT a_id, embedding_json FROM embeddings ORDER BY a_id ASC")
    rows = cur.fetchall()
    if not rows:
        raise RuntimeError("Keine Embeddings in der DB gefunden.")

    ids, vecs = [], []
    for a_id, emb_js in rows:
        if emb_js is None:
            continue
        arr = np.array(json.loads(emb_js), dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"Embedding für a_id={a_id} hat unerwartete Form: {arr.shape}")
        ids.append(int(a_id))
        vecs.append(arr)
    if not ids:
        raise RuntimeError("Embeddings geladen, aber alle leer/None.")

    ids_all  = np.array(ids, dtype=np.int64)
    vecs_all = np.stack(vecs, axis=0).astype(np.float32)
    vecs_all = _l2_normalize(vecs_all)
    return ids_all, vecs_all

# ─────────────────────────────────────────────────────────────────────
# HNSW
# ─────────────────────────────────────────────────────────────────────
def build_index(vecs_all: np.ndarray, ids_all: np.ndarray) -> hnswlib.Index:
    dim = vecs_all.shape[1]
    N = vecs_all.shape[0]
    max_elements = int(N * HEADROOM_FACTOR) + HEADROOM_CONST

    idx = hnswlib.Index(space='cosine', dim=dim)
    idx.init_index(max_elements=max_elements, ef_construction=EF_CONSTRUCTION, M=M)
    idx.add_items(vecs_all, ids_all)
    idx.set_ef(EF_SEARCH)
    idx.save_index(INDEX_PATH.as_posix())

    SIG_PATH.write_text(_vecs_signature(vecs_all, ids_all))
    return idx

# ─────────────────────────────────────────────────────────────────────
# Edge-Schreiben
# ─────────────────────────────────────────────────────────────────────
def rebuild_edges(con: sqlite3.Connection,
                  index: hnswlib.Index,
                  ids_all: np.ndarray,
                  vecs_all: np.ndarray,
                  top_k: int,
                  sim_thr: float,
                  pad_self: bool):
    cur = con.cursor()
    ensure_edges_table(cur)

    cur.execute("DELETE FROM edges WHERE kind = 'semantic' OR kind LIKE 'self_pad%';")
    con.commit()

    now = _now_ts()
    to_insert = []

    n = len(ids_all)
    k_query = min(max(top_k + 1, 2), n)

    for i, src_id in enumerate(ids_all.tolist()):
        vec = vecs_all[i].reshape(1, -1)
        labels, dists = index.knn_query(vec, k=k_query)
        labels = labels[0].tolist()
        dists  = dists[0].tolist()

        candidates = []
        for lbl, dist in zip(labels, dists):
            if lbl == src_id:
                continue
            sim = 1.0 - float(dist)
            candidates.append((int(lbl), sim))

        cnt = 0
        for lbl, sim in candidates:
            if sim >= sim_thr:
                to_insert.append((src_id, lbl, float(sim), "semantic", now))
                cnt += 1
                if cnt >= top_k:
                    break

        if cnt == 0 and len(candidates) > 0:
            best_lbl, best_sim = candidates[0]
            to_insert.append((src_id, best_lbl, float(best_sim), "semantic", now))
            cnt = 1

        if pad_self and cnt < top_k:
            need = top_k - cnt
            for j in range(need):
                to_insert.append((src_id, src_id, float(_rand_nonzero_weight()), f"self_pad_{j+1}", now))

    cur.executemany(
        "INSERT OR REPLACE INTO edges (src, dst, w, kind, ts) VALUES (?, ?, ?, ?, ?)",
        to_insert
    )
    con.commit()
    return len(to_insert)

# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Full-Rebuild des HNSW-Index + Edges.")
    ap.add_argument("--top-k", dest="top_k", type=int, default=TOP_K)
    ap.add_argument("--sim-threshold", dest="sim_thr", type=float, default=SIM_THRESHOLD)
    ap.add_argument("--pad-self-edges", action="store_true", help="mit self_pad_* bis TOP_K auffüllen")
    args = ap.parse_args()

    out = {
        "ok": False,
        "rebuilt_index": False,
        "edges_written": 0,
        "k": int(args.top_k),
        "threshold": float(args.sim_thr),
        "pad_self": bool(args.pad_self_edges),
        "note": ""
    }

    try:
        con = sqlite3.connect(DB_PATH)
        ids_all, vecs_all = load_all_embeddings(con)
        index = build_index(vecs_all, ids_all)
        out["rebuilt_index"] = True

        edges_cnt = rebuild_edges(
            con=con,
            index=index,
            ids_all=ids_all,
            vecs_all=vecs_all,
            top_k=int(args.top_k),
            sim_thr=float(args.sim_thr),
            pad_self=bool(args.pad_self_edges),
        )
        out["edges_written"] = int(edges_cnt)
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["note"] = f"{type(e).__name__}: {e}"

    _json_out(out)


if __name__ == "__main__":
    main()
