# tools/embeddings_build.py
# --------------------------
# Baut/aktualisiert Embeddings für Artefakte in der DB (aus emb_text).
# --------------------------
from pathlib import Path
import sqlite3, json, time, sys, argparse
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# Pfade
# ─────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR        = Path(__file__).resolve().parent   # .../tools
IDEENBATTERIE_DIR = SCRIPT_DIR.parent                 # Projekt-Root

DB_PATH    = IDEENBATTERIE_DIR / "sql/db/ideenbatterie.db"
MODEL_DIR  = IDEENBATTERIE_DIR / "models/gte-multilingual-base-local"

# ─────────────────────────────────────────────────────────────────────────────
# Parameter
# ─────────────────────────────────────────────────────────────────────────────
BATCH_SIZE   = 16
MAX_LENGTH   = 512    # visitor inputs are short; 8192 triggers RoPE cache issues
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────────────────────────────────────
# Hilfsfunktionen
# ─────────────────────────────────────────────────────────────────────────────
def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

def embed_texts(texts, tokenizer, model, max_len):
    all_vecs = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        enc = tokenizer(
            batch,
            max_length=max_len,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        for k in enc:
            enc[k] = enc[k].to(DEVICE)
        with torch.no_grad():
            batch_size, seq_len = enc["input_ids"].shape
            position_ids = (
                torch.arange(seq_len, dtype=torch.long, device=DEVICE)
                .unsqueeze(0)
                .expand(batch_size, -1)
                .contiguous()
            )
            out = model(**enc, position_ids=position_ids)
        pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
        vecs = F.normalize(pooled, p=2, dim=1).cpu().tolist()
        all_vecs.extend(vecs)
    return all_vecs

def ensure_embeddings_table(cur: sqlite3.Cursor):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            a_id           INTEGER PRIMARY KEY,
            embedding_json TEXT NOT NULL,
            ts             INTEGER NOT NULL,
            FOREIGN KEY(a_id) REFERENCES artifacts(id) ON DELETE CASCADE
        )
    """)
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=NORMAL;")
    cur.execute("PRAGMA temp_store=MEMORY;")

def table_exists(cur: sqlite3.Cursor, name: str) -> bool:
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", (name,))
    return cur.fetchone() is not None

# ─────────────────────────────────────────────────────────────────────────────
# Hauptlogik
# ─────────────────────────────────────────────────────────────────────────────
def build_embeddings(force: bool = False, purge: bool = False):
    print(f"Lade Modell aus: {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True).to(DEVICE).eval()
    # Transformers 5.x lazy-loading overwrites persistent=False buffers (inv_freq, cos_cached, sin_cached)
    # with garbage/zeros. Re-initialize RoPE from config to restore correct values.
    if hasattr(model, "embeddings") and hasattr(model.embeddings, "_init_rope"):
        model.embeddings._init_rope(model.config)

    tkn_max = getattr(tokenizer, "model_max_length", None)
    if tkn_max is None or tkn_max > 10**6:
        tkn_max = MAX_LENGTH
    max_len = min(int(tkn_max), int(MAX_LENGTH))
    print(f"Device: {DEVICE} | Max Length: {max_len} | Batch Size: {BATCH_SIZE}")

    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()

    ensure_embeddings_table(cur)
    con.commit()

    if purge:
        print("PURGE: Leere Tabelle 'embeddings'…")
        cur.execute("DELETE FROM embeddings;")
        con.commit()

    if not table_exists(cur, "emb_text"):
        print("Tabelle 'emb_text' nicht gefunden. Bitte zuerst app.py starten (ensure_schema).")
        con.close()
        sys.exit(1)

    rows = cur.execute("""
        SELECT a_id, src
        FROM emb_text
        WHERE src IS NOT NULL AND TRIM(src) <> ''
    """).fetchall()

    if not rows:
        print("Keine Texte in 'emb_text' gefunden.")
        con.close()
        return

    if force:
        todo = rows
        print(f"FORCE: Ignoriere vorhandene Embeddings – berechne {len(todo)} Einträge neu.")
    else:
        done = set(r[0] for r in cur.execute("SELECT a_id FROM embeddings").fetchall())
        todo = [(i, t) for (i, t) in rows if i not in done]
        print(f"Insgesamt: {len(rows)} | Neu zu embedden: {len(todo)} | Bereits vorhanden: {len(done)}")

    if not todo:
        print("Nichts zu tun. (Alles auf Stand.)")
        con.close()
        return

    BATCH_DB = 50
    buf = []
    ids, texts = [], []
    start_ts = time.time()

    for idx, (a_id, text) in enumerate(todo, 1):
        ids.append(a_id)
        texts.append(text)

        if len(texts) == BATCH_SIZE or idx == len(todo):
            vecs = embed_texts(texts, tokenizer, model, max_len)
            now = int(time.time())
            for _id, v in zip(ids, vecs):
                buf.append((_id, json.dumps(v), now))
            ids.clear(); texts.clear()

        if len(buf) >= BATCH_DB or idx == len(todo):
            cur.executemany(
                "INSERT OR REPLACE INTO embeddings (a_id, embedding_json, ts) VALUES (?, ?, ?)",
                buf
            )
            con.commit()
            print(f"gespeichert (kumuliert): {idx}/{len(todo)} | letzter Flush: {len(buf)}")
            buf.clear()

    dur = time.time() - start_ts
    print(f"Embeddings-Build abgeschlossen in {dur:.1f}s für {len(todo)} Items.")
    con.close()

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build embeddings for artifacts (from emb_text).")
    parser.add_argument("--force", action="store_true",
                        help="Alle Embeddings neu berechnen (überschreibt bestehende via INSERT OR REPLACE).")
    parser.add_argument("--purge", action="store_true",
                        help="Embeddings-Tabelle vorab leeren (DELETE), dann neu berechnen.")
    args = parser.parse_args()

    try:
        build_embeddings(force=args.force, purge=args.purge)
    except KeyboardInterrupt:
        print("\n Abgebrochen.")
        sys.exit(130)
