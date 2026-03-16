# Ideenbatterie

A semantic knowledge graph that collects **ideas, questions, and answers** via a keyboard kiosk, builds real-time semantic embeddings, and visualises the resulting knowledge graph as a live 3D force-directed network.

Originally built as a multi-screen exhibition installation. This version runs on a single machine — one browser tab for the graph, another for the kiosk input.

```
You type something  →  Flask saves to SQLite  →  job added to index queue
                                               →  single worker thread embeds text
                                                  (GTE-multilingual, serialised)
                                               →  HNSW index finds nearest neighbours
                                               →  Semantic edges written to DB
                    3D graph polls every 2 s  →  live-updates
```

Nodes are colour-coded by type (green = idea, blue = question, red = answer). Edge thickness encodes cosine similarity between submissions.

---

## Quick start

### macOS

```bash
chmod +x START.command
open START.command
```

Or just double-click `START.command` in Finder.

### Windows

Double-click `START.bat`.

### What happens on first run

1. Creates a Python virtual environment (`.venv/`)
2. Installs dependencies: `flask`, `flask-cors`, `hnswlib`, `torch`, `transformers`, `sentencepiece`
3. Downloads the GTE-multilingual embedding model (~1.2 GB, resumable)
4. Starts the Flask server on `http://127.0.0.1:5001`
5. Opens the kiosk input in Chrome/Edge (kiosk mode)

Subsequent runs skip straight to step 4. **First run takes several minutes** due to PyTorch and model downloads.

---

## Manual start (without launcher)

```bash
# From the repo root — install deps once if needed:
.venv/bin/pip install flask flask-cors hnswlib torch transformers sentencepiece

.venv/bin/python app.py
# → http://127.0.0.1:5001
```

Then open:
- `http://127.0.0.1:5001` — 3D live graph
- `http://127.0.0.1:5001/mode/idea` — Idea input
- `http://127.0.0.1:5001/mode/question` — Question input
- `http://127.0.0.1:5001/mode/answer` — Answer input

---

## Configuration

Open `START.command` (macOS) or `START.bat` (Windows) and adjust the variables at the top:

| Variable | Description |
|----------|-------------|
| `START_MODE` | Which input screen opens: `idea` \| `question` \| `answer` |
| `SCREEN_X` | Horizontal pixel offset of the kiosk window (0 = primary screen) |
| `SCREEN_Y` | Vertical pixel offset (usually 0) |

---

## Keyboard shortcuts

All input screens are **keyboard-only**.

| Shortcut | Action |
|----------|--------|
| `↑` / `↓` | Switch between Idea / Question / Answer mode |
| `←` / `→` | Previous / next word prompt *(Idea)* or question *(Answer)* |
| `Enter` | Submit |
| `Shift+Enter` | Line break in textarea |
| `Escape` | Return focus to textarea |
| `Ctrl+Shift+S` | Save a timestamped DB backup |

**Idle reset:** if no key is pressed for 2 minutes, the form clears and resets automatically.

---

## Question moderation

Questions are **never** shown in Answer mode without review. `POST /api/add` always writes `status='pending'` for questions, server-side — the client cannot override this.

Press `Ctrl+Shift+A` on the Question input screen to open the admin overlay:

- Stats bar: counts of ideas, questions (N pending), answers
- `↑`/`↓` navigate between cards; `A` or `Enter` = approve; `D` or `Delete` = disapprove; `Escape` closes
- Disapproved questions remain in the graph (visual continuity) but all text is stripped

| Status | In graph | In Answer mode | In admin queue |
|--------|----------|----------------|----------------|
| `pending` | Yes | No | Yes |
| `approved` | Yes | Yes | No |
| `disapproved` | Yes (no text) | No | No |

---

## Vocabulary words (Idea mode)

The Idea input screen shows clickable word chips to inspire submissions. These come from the `words` table in the database. The table is empty by default — populate it with your own vocabulary:

```sql
INSERT INTO words (category, word) VALUES ('topic', 'Energie');
INSERT INTO words (category, word) VALUES ('topic', 'Nachhaltigkeit');
-- etc.
```

Or via the API:
```bash
# The words table has no POST endpoint by default.
# Use a SQLite client (e.g. DB Browser for SQLite) or write a small script.
```

---

## Manual data pipeline

These run automatically after each submission. Run manually only to rebuild from scratch:

```bash
# From the repo root (with venv activated):
python tools/embeddings_build.py          # rebuild missing embeddings
python tools/index_build_hnsw.py          # rebuild full HNSW index
python tools/index_upsert_one.py --id N   # incremental update for artifact N
```

---

## Tests

```bash
# Install pytest once:
.venv/bin/pip install pytest

# Run from repo root:
.venv/bin/python -m pytest -v
```

Tests run in ~2–3 seconds — no ML model, no network, no running server.

---

## API reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | 3D live graph |
| `GET` | `/mode/idea` \| `/mode/question` \| `/mode/answer` | Input screens |
| `GET` | `/health` | Health check |
| `GET` | `/api/data` | Graph nodes + links (JSON) |
| `POST` | `/api/add` | Submit artifact |
| `GET` | `/api/words` | Vocabulary words (`?category=&limit=&random=1`) |
| `GET` | `/api/questions` | Approved questions for Answer mode |
| `GET` | `/api/questions/pending` | Pending questions (admin overlay) |
| `POST` | `/api/questions/<id>/approve` | Approve a question |
| `POST` | `/api/questions/<id>/disapprove` | Disapprove (anonymise node) |
| `GET` | `/api/stats` | `{ideas, questions, questions_pending, answers}` |
| `GET` | `/api/db/download` | Download `ideenbatterie.db` |
| `POST` | `/api/backup` | Write timestamped DB backup |
| `POST` | `/api/rebuild/embeddings` | Force full embedding rebuild |
| `POST` | `/api/rebuild/index` | Force full HNSW index rebuild |

---

## Project structure

```
app.py                   Flask backend + all API endpoints
START.command            Self-healing launcher (macOS → Chrome kiosk)
START.bat                Self-healing launcher (Windows → Edge kiosk)
static/
├── kiosk.css            Shared kiosk styles
├── kiosk.js             Shared kiosk utilities
└── 3d-force-graph.min.js  Bundled graph library (no build step)
templates/
├── index.html           3D live graph (polls /api/data every 2 s)
├── mode_idea.html       Idea input
├── mode_question.html   Question input + admin overlay
└── mode_answer.html     Answer input
models/
└── gte-multilingual-base-local/   Embedding model config
    └── model.safetensors          Downloaded on first run (~1.2 GB, git-ignored)
tools/
├── embeddings_build.py
├── index_build_hnsw.py
└── index_upsert_one.py
sql/
├── db/ideenbatterie.db  SQLite database (created on first run)
└── hnsw/                HNSW index (created after first submission)
tests/
├── conftest.py
├── test_api.py
└── test_utils.py
```

---

## Tech stack

- **Backend** — Python 3.9+, Flask, Flask-CORS, SQLite (WAL), hnswlib
- **ML** — HuggingFace Transformers, PyTorch, [GTE-multilingual-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) (768-dim, local)
- **Frontend** — Vanilla JS, [3D Force Graph](https://github.com/vasturiano/3d-force-graph) (Three.js), no build step
- **Testing** — pytest, Flask test client, in-memory SQLite

---

## Origin

Originally built for **[PowerPlan](https://www.tjg-dresden.de)** — an interactive exhibition installation at [tjg theater junge generation](https://www.tjg-dresden.de), Dresden, as part of [Wissenschaftsjahr 2025 – Zukunftsenergie](https://www.wissenschaftsjahr.de).

Visitors typed ideas, questions, and answers at a keyboard kiosk. The submissions were embedded in real time and appeared as nodes in a live 3D semantic graph across multiple screens in the exhibition space.

---

## Credits

| Dependency | Author | License |
|------------|--------|---------|
| [3D Force Graph](https://github.com/vasturiano/3d-force-graph) | Vasco Asturiano | MIT |
| [Three.js](https://github.com/mrdoob/three.js) (bundled via 3D Force Graph) | Mr.doob | MIT |
| [GTE-multilingual-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) | Alibaba NLP | Apache 2.0 |
| [hnswlib](https://github.com/nmslib/hnswlib) | nmslib | Apache 2.0 |
| [Flask](https://github.com/pallets/flask) | Pallets | BSD-3-Clause |

`static/3d-force-graph.min.js` is the bundled UMD build of 3D Force Graph (v1.79.0) and is included here for zero-dependency offline use. Full source and license: https://github.com/vasturiano/3d-force-graph

---

## Notes

**Port 5001** is used instead of 5000 because macOS Monterey and later bind port 5000 for AirPlay Receiver.

**No build step** — all frontend assets are plain files. Open them in any editor and change something without needing Node.js or a build tool.

**MPS (Apple Silicon GPU) is not used** — the GTE model produces NaN output on MPS. CPU is used on macOS, CUDA on Windows/Linux if available.
