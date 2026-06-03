#!/usr/bin/env bash
# ============================================================
# run.sh — Arrancar la API y el dashboard Streamlit
# Uso:
#   ./run.sh          → API (8000) + Streamlit (8501)
#   ./run.sh --api    → solo API
#   ./run.sh --ui     → solo Streamlit
# ============================================================

set -euo pipefail

VENV_DIR=".venv"
PYTHON="$VENV_DIR/bin/python"
API_PORT=8000
UI_PORT=8501

GREEN='\033[0;32m'; BLUE='\033[0;34m'; NC='\033[0m'
log() { echo -e "${BLUE}[run]${NC} $*"; }
ok()  { echo -e "${GREEN}[ok]${NC}  $*"; }

# ── Verificar venv ───────────────────────────────────────────
if [[ ! -f "$PYTHON" ]]; then
    echo "Venv no encontrado. Ejecuta ./setup.sh primero." >&2
    exit 1
fi

# ── Argumentos ───────────────────────────────────────────────
RUN_API=true
RUN_UI=true

for arg in "$@"; do
    case "$arg" in
        --api) RUN_UI=false ;;
        --ui)  RUN_API=false ;;
    esac
done

# ── Limpiar procesos al salir ────────────────────────────────
cleanup() {
    log "Deteniendo servicios…"
    kill "$API_PID" 2>/dev/null || true
    kill "$UI_PID"  2>/dev/null || true
}
API_PID=""; UI_PID=""
trap cleanup EXIT INT TERM

# ── API ──────────────────────────────────────────────────────
if [[ "$RUN_API" == true ]]; then
    log "Iniciando API en http://localhost:$API_PORT …"
    "$VENV_DIR/bin/uvicorn" api.main:app \
        --host 0.0.0.0 \
        --port "$API_PORT" \
        --log-level info &
    API_PID=$!
    ok "API PID=$API_PID  →  http://localhost:$API_PORT/docs"
fi

# ── Streamlit ────────────────────────────────────────────────
if [[ "$RUN_UI" == true ]]; then
    log "Iniciando dashboard en http://localhost:$UI_PORT …"
    "$VENV_DIR/bin/streamlit" run app/streamlit_app.py \
        --server.port "$UI_PORT" \
        --server.headless true &
    UI_PID=$!
    ok "UI  PID=$UI_PID   →  http://localhost:$UI_PORT"
fi

log "Pulsa Ctrl+C para detener ambos servicios."
wait
