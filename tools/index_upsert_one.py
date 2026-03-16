# tools/index_upsert_one.py
# -------------------------------------------------------------------
# Inkrementelles Upsert:
#  - garantiert mindestens 1 "semantic"-Edge (bester Nachbar), auch < threshold
#  - füllt bis TOP_K mit 'self_pad_*' (Gewicht ∈ (-1,1) \ {0})
#  - robust gegen Index-Drift (Signatur) & Index-Fehler (Rebuild)
#  - JSON-Status auf stdout
# -------------------------------------------------------------------
from pathlib import Path
import sqlite3, json, time, argparse, hashlib, random, sys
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

def load_single_embedding(con: sqlite3.Connection, a_id: int) -> np.ndarray:
    cur = con.cursor()
    cur.execute("SELECT embedding_json FROM embeddings WHERE a_id = ?", (a_id,))
    row = cur.fetchone()
    if not row or row[0] is None:
        raise RuntimeError(f"Kein Embedding für a_id={a_id} gefunden.")
    v = np.array(json.loads(row[0]), dtype=np.float32)
    if v.ndim != 1:
        raise ValueError(f"Embedding-Form für a_id={a_id} unerwartet: {v.shape}")
    v = _l2_normalize(v)
    return v

# ─────────────────────────────────────────────────────────────────────
# HNSW
# ─────────────────────────────────────────────────────────────────────
def build_index(vecs_all: np.ndarray, ids_all: np.ndarray, max_elements: int | None = None) -> hnswlib.Index:
    dim = vecs_all.shape[1]
    N = vecs_all.shape[0]
    if max_elements is None:
        max_elements = int(N * HEADROOM_FACTOR) + HEADROOM_CONST

    idx = hnswlib.Index(space='cosine', dim=dim)
    idx.init_index(max_elements=max_elements, ef_construction=EF_CONSTRUCTION, M=M)
    idx.add_items(vecs_all, ids_all)
    idx.set_ef(EF_SEARCH)
    idx.save_index(INDEX_PATH.as_posix())

    SIG_PATH.write_text(_vecs_signature(vecs_all, ids_all))
    return idx

def load_or_build_index(vecs_all: np.ndarray, ids_all: np.ndarray) -> tuple[hnswlib.Index, bool]:
    cur_sig = _vecs_signature(vecs_all, ids_all)
    if INDEX_PATH.exists() and SIG_PATH.exists():
        try:
            idx = hnswlib.Index(space='cosine', dim=vecs_all.shape[1])
            idx.load_index(INDEX_PATH.as_posix())
            idx.set_ef(EF_SEARCH)
            if SIG_PATH.read_text().strip() == cur_sig:
                return idx, False
        except Exception:
            pass
    return build_index(vecs_all, ids_all), True

def ensure_in_index(index: hnswlib.Index,
                    a_id: int,
                    vec_new: np.ndarray,
                    ids_all: np.ndarray,
                    vecs_all: np.ndarray) -> tuple[hnswlib.Index, bool]:
    present = set(index.get_ids_list())
    if a_id in present:
        return index, False
    try:
        if vec_new.shape[0] != index.dim:
            raise RuntimeError(f"Dim mismatch: index.dim={index.dim} vs vec={vec_new.shape[0]}")
        index.add_items(vec_new.reshape(1, -1), np.array([a_id], dtype=np.int64))
        index.save_index(INDEX_PATH.as_posix())
        return index, False
    except Exception:
        new_max = int(max(len(ids_all), index.get_current_count() + 1) * HEADROOM_FACTOR) + HEADROOM_CONST
        index = build_index(vecs_all, ids_all, max_elements=new_max)
        return index, True

# ─────────────────────────────────────────────────────────────────────
# Edges
# ─────────────────────────────────────────────────────────────────────
def write_edges_for_src(con: sqlite3.Connection,
                        src_id: int,
                        semantic_pairs: list[tuple[int, int, float, str, int]],
                        pad_pairs: list[tuple[int, int, float, str, int]]):
    cur = con.cursor()
    ensure_edges_table(cur)
    cur.execute(
        "DELETE FROM edges WHERE src = ? AND (kind = 'semantic' OR kind LIKE 'self_pad%')",
        (src_id,)
    )
    cur.executemany(
        "INSERT OR REPLACE INTO edges (src, dst, w, kind, ts) VALUES (?, ?, ?, ?, ?)",
        semantic_pairs + pad_pairs
    )
    con.commit()

# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Upsert eines einzelnen Artifacts in den HNSW-Index und Edges.")
    parser.add_argument("--id", "--a_id", dest="a_id", type=int, required=True, help="Artifact-ID (a_id)")
    parser.add_argument("--top-k", dest="top_k", type=int, default=TOP_K)
    parser.add_argument("--sim-threshold", dest="sim_thr", type=float, default=SIM_THRESHOLD)
    args = parser.parse_args()

    a_id = int(args.a_id)
    top_k = int(args.top_k)
    sim_thr = float(args.sim_thr)

    out = {
        "ok": False,
        "id": a_id,
        "rebuilt": False,
        "wrote_edges": 0,
        "semantic_count": 0,
        "pad_count": 0,
        "k": top_k,
        "threshold": sim_thr,
        "note": ""
    }

    try:
        con = sqlite3.connect(DB_PATH)
        cur = con.cursor()
        ensure_edges_table(cur)
        con.commit()

        ids_all, vecs_all = load_all_embeddings(con)
        vec_new = load_single_embedding(con, a_id)

        index, rebuilt = load_or_build_index(vecs_all, ids_all)
        out["rebuilt"] = rebuilt
        index, rebuilt2 = ensure_in_index(index, a_id, vec_new, ids_all, vecs_all)
        out["rebuilt"] = out["rebuilt"] or rebuilt2

        n = max(1, index.get_current_count())
        k_query = min(max(top_k + 1, 2), n)
        labels, dists = index.knn_query(vec_new.reshape(1, -1), k=k_query)
        labels = labels[0].tolist()
        dists  = dists[0].tolist()

        candidates = []
        for lbl, dist in zip(labels, dists):
            if lbl == a_id:
                continue
            sim = 1.0 - float(dist)
            candidates.append((int(lbl), sim))

        pairs_semantic = []
        now = _now_ts()

        for lbl, sim in candidates:
            if sim >= sim_thr:
                pairs_semantic.append((a_id, lbl, float(sim), "semantic", now))
                if len(pairs_semantic) >= top_k:
                    break

        if len(pairs_semantic) == 0 and len(candidates) > 0:
            best_lbl, best_sim = candidates[0]
            pairs_semantic.append((a_id, best_lbl, float(best_sim), "semantic", now))

        out["semantic_count"] = len(pairs_semantic)

        need = max(0, top_k - len(pairs_semantic))
        pairs_pad = []
        for i in range(need):
            pairs_pad.append((a_id, a_id, float(_rand_nonzero_weight()), f"self_pad_{i+1}", now))
        out["pad_count"] = len(pairs_pad)

        write_edges_for_src(con, a_id, pairs_semantic, pairs_pad)
        out["wrote_edges"] = len(pairs_semantic) + len(pairs_pad)
        out["ok"] = True

    except Exception as e:
        out["ok"] = False
        out["note"] = f"{type(e).__name__}: {e}"

    _json_out(out)


if __name__ == "__main__":
    main()
