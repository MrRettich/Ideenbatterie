#!/bin/zsh
# =========================================
#   Ideenbatterie – STARTER (macOS)
#   Doppelklick zum Starten.
#   Installiert fehlende Abhängigkeiten automatisch.
#
#   Einmalig ausführbar machen:
#     chmod +x START.command
# =========================================

# ====== ANPASSEN (nur bei Bedarf) ======
START_MODE="question"   # idea | question | answer
SCREEN_X=0          # x-Offset des Kiosk-Monitors (0 = Hauptmonitor)
SCREEN_Y=0
# ========================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
REQUIREMENTS=(flask flask-cors hnswlib torch transformers sentencepiece)

# Farben
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'
info()    { echo "${CYAN}▶ $*${NC}"; }
ok()      { echo "${GREEN}✓ $*${NC}"; }
warn()    { echo "${YELLOW}⚠ $*${NC}"; }
error()   { echo "${RED}✗ $*${NC}"; }
die()     { error "$*"; echo ""; read "?Drücke Enter zum Schließen..."; exit 1; }

echo ""
echo "╔══════════════════════════════════════╗"
echo "║      Ideenbatterie – Setup & Start   ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ─── pyenv initialisieren ──────────────────────────────────────────────────
export PYENV_ROOT="$HOME/.pyenv"
[[ -d "$PYENV_ROOT/bin" ]] && export PATH="$PYENV_ROOT/bin:$PATH"
command -v pyenv &>/dev/null && eval "$(pyenv init -)"

# ─── Basis-Python finden (kein Paket-Check nötig, nur lauffähig) ───────────
BASE_PYTHON=""
for candidate in \
    "$(pyenv which python3 2>/dev/null)" \
    "$(pyenv which python 2>/dev/null)" \
    "$(which python3 2>/dev/null)" \
    "$(which python 2>/dev/null)"; do
  if [[ -x "$candidate" ]] && "$candidate" -c "import sys; assert sys.version_info >= (3,9)" &>/dev/null; then
    BASE_PYTHON="$candidate"
    break
  fi
done
[[ -z "$BASE_PYTHON" ]] && die "Python 3.9+ nicht gefunden. Bitte von https://www.python.org installieren."
ok "Basis-Python: $BASE_PYTHON ($(\"$BASE_PYTHON\" --version 2>&1 | awk '{print $2}'))"

# ─── Virtuelle Umgebung erstellen falls nicht vorhanden ────────────────────
if [[ ! -f "$VENV_DIR/bin/python3" ]]; then
  info "Erstelle virtuelle Umgebung in .venv ..."
  "$BASE_PYTHON" -m venv "$VENV_DIR" || die "venv konnte nicht erstellt werden."
  ok "Virtuelle Umgebung erstellt."
else
  ok "Virtuelle Umgebung vorhanden."
fi

PYTHON="$VENV_DIR/bin/python3"
PIP="$VENV_DIR/bin/pip"

# ─── pip aktualisieren ─────────────────────────────────────────────────────
info "Prüfe pip ..."
"$PYTHON" -m pip install --upgrade pip --quiet 2>/dev/null
ok "pip aktuell."

# ─── Fehlende Pakete erkennen und installieren ─────────────────────────────
info "Prüfe Python-Pakete ..."
MISSING=()
for pkg in "${REQUIREMENTS[@]}"; do
  import_name="${pkg//-/_}"
  if ! "$PYTHON" -c "import ${import_name}" &>/dev/null; then
    MISSING+=("$pkg")
  fi
done

if [[ ${#MISSING[@]} -gt 0 ]]; then
  warn "Fehlende Pakete: ${MISSING[*]}"
  echo ""

  MISSING_NO_TORCH=("${MISSING[@]:#torch}")
  NEEDS_TORCH=false
  [[ " ${MISSING[*]} " == *" torch "* ]] && NEEDS_TORCH=true

  if [[ ${#MISSING_NO_TORCH[@]} -gt 0 ]]; then
    info "Installiere: ${MISSING_NO_TORCH[*]} ..."
    "$PIP" install "${MISSING_NO_TORCH[@]}" --quiet || die "Installation fehlgeschlagen. Prüfe deine Internetverbindung."
    ok "Pakete installiert."
  fi

  if $NEEDS_TORCH; then
    info "Installiere PyTorch (kann einige Minuten dauern – ca. 200–700 MB) ..."
    "$PIP" install torch --quiet || die "PyTorch-Installation fehlgeschlagen. Prüfe deine Internetverbindung."
    ok "PyTorch installiert."
  fi

  STILL_MISSING=()
  for pkg in "${REQUIREMENTS[@]}"; do
    import_name="${pkg//-/_}"
    "$PYTHON" -c "import ${import_name}" &>/dev/null || STILL_MISSING+=("$pkg")
  done
  [[ ${#STILL_MISSING[@]} -gt 0 ]] && die "Diese Pakete konnten nicht installiert werden: ${STILL_MISSING[*]}"
else
  ok "Alle Pakete vorhanden."
fi

# ─── Modell-Gewichte prüfen & herunterladen ────────────────────────────────
MODEL_WEIGHTS="$SCRIPT_DIR/models/gte-multilingual-base-local/model.safetensors"
if [[ ! -f "$MODEL_WEIGHTS" ]]; then
  warn "Modell-Gewichte nicht gefunden (model.safetensors, ca. 1.2 GB)."
  info "Lade herunter von HuggingFace – das kann einige Minuten dauern ..."
  mkdir -p "$(dirname "$MODEL_WEIGHTS")"
  curl -L -C - --progress-bar \
    "https://huggingface.co/Alibaba-NLP/gte-multilingual-base/resolve/main/model.safetensors" \
    -o "$MODEL_WEIGHTS" \
    || die "Download fehlgeschlagen. Prüfe deine Internetverbindung und starte erneut."
  ok "Modell-Gewichte heruntergeladen."
else
  ok "Modell-Gewichte vorhanden."
fi

# ─── Chrome finden ─────────────────────────────────────────────────────────
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [[ ! -f "$CHROME" ]]; then
  die "Google Chrome nicht gefunden.\nBitte installieren: https://www.google.com/chrome/"
fi
ok "Chrome gefunden."

# ─── Alten Flask-Prozess auf Port 5001 beenden ─────────────────────────────
OLD_PID=$(lsof -ti tcp:5001 2>/dev/null)
if [[ -n "$OLD_PID" ]]; then
  warn "Beende alten Prozess auf Port 5001 (PID $OLD_PID) ..."
  kill "$OLD_PID" 2>/dev/null
  sleep 1
fi

# ─── Flask starten ─────────────────────────────────────────────────────────
echo ""
info "Starte Ideenbatterie-Server ..."
"$PYTHON" "$SCRIPT_DIR/app.py" &
FLASK_PID=$!

# ─── Warten bis Flask antwortet ────────────────────────────────────────────
tries=0
printf "${CYAN}▶ Warte auf Server${NC}"
until curl -sf http://127.0.0.1:5001/health > /dev/null 2>&1; do
  if ! kill -0 $FLASK_PID 2>/dev/null; then
    echo ""
    error "Server abgestürzt. Starte manuell für Details:"
    echo "  cd '$SCRIPT_DIR' && '$PYTHON' app.py"
    read "?Drücke Enter zum Schließen..."
    exit 1
  fi
  sleep 1
  printf "."
  tries=$((tries + 1))
  if [[ $tries -ge 60 ]]; then
    echo ""
    die "Server hat nach 60 Sekunden nicht geantwortet."
  fi
done
echo ""
ok "Server bereit (http://127.0.0.1:5001)"

# ─── Graph-Fenster öffnen ──────────────────────────────────────────────────
echo ""
info "Öffne Live-Graph ..."
"$CHROME" \
  --new-window \
  --user-data-dir="/tmp/Ideenbatterie_chrome_profile" \
  --no-first-run \
  --disable-features=Translate \
  "http://localhost:5001/" &
sleep 1
ok "Graph-Fenster gestartet."

# ─── Kiosk-Fenster öffnen ──────────────────────────────────────────────────
info "Öffne Eingabestation ..."
"$CHROME" \
  --new-window \
  --user-data-dir="/tmp/Ideenbatterie_chrome_profile" \
  --no-first-run \
  --disable-features=Translate \
  "http://localhost:5001/mode/$START_MODE" &

ok "Eingabestation gestartet."

# ─── Zusammenfassung ───────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════╗"
echo "║          Alles läuft  ✓              ║"
echo "║                                      ║"
echo "║  Dieses Fenster offen lassen!        ║"
echo "║  Schließen beendet den Server.       ║"
echo "║                                      ║"
echo "║  Strg+C zum sauberen Beenden         ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ─── Server überwachen bis er beendet wird ─────────────────────────────────
while kill -0 $FLASK_PID 2>/dev/null; do
  sleep 15
  if ! curl -sf http://127.0.0.1:5001/health > /dev/null 2>&1; then
    warn "Server nicht mehr erreichbar (PID $FLASK_PID) – prüfe ob der Prozess noch läuft."
  fi
done

echo ""
error "Server-Prozess wurde beendet."
read "?Drücke Enter zum Schließen..."
