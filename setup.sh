#!/usr/bin/env bash
# ============================================================
# setup.sh — Entorno de desarrollo: Análisis de Sentimiento ES
# Modelo base: pysentimiento/robertuito-sentiment-analysis
# Python requerido: 3.10+
# Uso:
#   ./setup.sh              → instala con soporte CPU
#   ./setup.sh --cuda 11.8  → instala con soporte CUDA 11.8
#   ./setup.sh --cuda 12.1  → instala con soporte CUDA 12.1
# ============================================================

set -euo pipefail

# ── Colores ──────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log()  { echo -e "${BLUE}[INFO]${NC}  $*"; }
ok()   { echo -e "${GREEN}[OK]${NC}    $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()  { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# ── Argumentos ───────────────────────────────────────────────
CUDA_VERSION=""
VENV_DIR=".venv"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda)
            CUDA_VERSION="$2"
            shift 2
            ;;
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        *)
            err "Argumento desconocido: $1. Uso: ./setup.sh [--cuda 11.8|12.1] [--venv DIR]"
            ;;
    esac
done

# ── 1. Verificar Python 3.10 ──────────────────────────────────
log "Verificando Python 3.10..."

PYTHON_BIN=""
for bin in python3.10 python3.11 python3.12 python3.13 python3.14 python3 python; do
    if command -v "$bin" &>/dev/null; then
        major=$("$bin" --version 2>&1 | grep -oP '\d+' | head -1)
        minor=$("$bin" --version 2>&1 | grep -oP '\d+' | sed -n '2p')
        if [[ "$major" -eq 3 && "$minor" -ge 10 ]]; then
            PYTHON_BIN="$bin"
            break
        fi
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    err "Python 3.10+ no encontrado. Instálalo con:\n  sudo apt install python3 python3-venv python3-dev"
fi
ok "Python encontrado: $(command -v "$PYTHON_BIN") → $("$PYTHON_BIN" --version)"

# ── 2. Crear virtualenv ───────────────────────────────────────
if [[ -d "$VENV_DIR" ]]; then
    warn "El directorio '$VENV_DIR' ya existe. Se omite la creación."
else
    log "Creando entorno virtual en '$VENV_DIR'..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    ok "Entorno virtual creado."
fi

# Activar
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
ok "Entorno virtual activado: $(python --version)"

# ── 3. Actualizar pip / setuptools / wheel ────────────────────
log "Actualizando pip, setuptools y wheel..."
pip install --quiet --upgrade pip setuptools wheel
ok "pip $(pip --version | grep -oP '\d+\.\d+') listo."

# ── 4. Instalar PyTorch ───────────────────────────────────────
log "Instalando PyTorch..."

if [[ -z "$CUDA_VERSION" ]]; then
    log "Modo: CPU"
    pip install --quiet torch torchvision torchaudio
else
    # Mapear versión de CUDA al índice de PyTorch
    case "$CUDA_VERSION" in
        "11.8") TORCH_INDEX="https://download.pytorch.org/whl/cu118" ;;
        "12.1") TORCH_INDEX="https://download.pytorch.org/whl/cu121" ;;
        "12.4") TORCH_INDEX="https://download.pytorch.org/whl/cu124" ;;
        "12.6") TORCH_INDEX="https://download.pytorch.org/whl/cu126" ;;
        "12.8") TORCH_INDEX="https://download.pytorch.org/whl/cu128" ;;
        *) err "Versión de CUDA no soportada: $CUDA_VERSION. Usa 11.8, 12.1, 12.4, 12.6 o 12.8" ;;
    esac
    log "Modo: CUDA $CUDA_VERSION"
    pip install --quiet torch torchvision torchaudio --index-url "$TORCH_INDEX"
fi
ok "PyTorch instalado: $(python -c 'import torch; print(torch.__version__)')"

# ── 5. Instalar el resto de dependencias ──────────────────────
log "Instalando dependencias desde requirements.txt..."
pip install --quiet -r requirements.txt
ok "Todas las dependencias instaladas."


# ── 6. Registrar kernel de Jupyter ───────────────────────────
log "Registrando kernel de Jupyter..."
PY_VER=$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
python -m ipykernel install --user --name=sentimientos-es --display-name "Python ${PY_VER} (sentimientos-es)"
ok "Kernel Jupyter registrado como 'sentimientos-es' (Python ${PY_VER})."

# ── 7. Configurar pre-commit hooks ───────────────────────────
if [[ -f ".pre-commit-config.yaml" ]]; then
    log "Instalando pre-commit hooks..."
    pre-commit install
    ok "pre-commit instalado."
else
    warn "No se encontró .pre-commit-config.yaml. Se omite pre-commit."
fi

# ── 8. Crear archivo .env si no existe ───────────────────────
if [[ ! -f ".env" ]]; then
    log "Creando .env desde .env.example..."
    cp .env.example .env 2>/dev/null || cat > .env <<'EOF'
# ── Modelo ────────────────────────────────────────────────
MODEL_NAME=pysentimiento/robertuito-sentiment-analysis

# ── HuggingFace ────────────────────────────────────────────
# HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
HF_HOME=.cache/huggingface

# ── API ────────────────────────────────────────────────────
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=1

# ── Inferencia ─────────────────────────────────────────────
DEVICE=cpu
BATCH_SIZE=32
EOF
    ok ".env creado (desde .env.example)."
fi

# ── 9. Validación de instalación ─────────────────────────────
echo ""
log "═══════════════════════════════════════════════"
log " Validando instalación..."
log "═══════════════════════════════════════════════"

VALIDATION_FAILED=0

validate_import() {
    local package="$1"
    local import_name="${2:-$1}"
    if python -c "import $import_name" 2>/dev/null; then
        ok "$package"
    else
        err_msg="${RED}[FAIL]${NC} $package"
        echo -e "$err_msg"
        VALIDATION_FAILED=1
    fi
}

validate_import "torch"
validate_import "transformers"
validate_import "datasets"
validate_import "accelerate"
validate_import "evaluate"
validate_import "scikit-learn" "sklearn"
validate_import "pandas"
validate_import "numpy"
validate_import "pysentimiento"
validate_import "fastapi"
validate_import "uvicorn"
validate_import "streamlit"

# Validar CUDA si corresponde
if [[ -n "$CUDA_VERSION" ]]; then
    if python -c "import torch; assert torch.cuda.is_available(), 'CUDA no disponible'" 2>/dev/null; then
        ok "CUDA disponible: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
    else
        warn "CUDA no disponible en tiempo de validación (puede ser normal en CI/máquina sin GPU)."
    fi
fi

# Validar robertuito con pysentimiento
log "Validando pysentimiento + robertuito-sentiment-analysis..."
if python -c "
from pysentimiento import create_analyzer
a = create_analyzer(task='sentiment', lang='es')
result = a.predict('todo listo')
print('Predicción OK —', result)
" 2>/dev/null; then
    ok "pysentimiento/robertuito listo y funcional."
else
    warn "No se pudo validar robertuito (verifica conexión a internet o la instalación de pysentimiento)."
fi

echo ""
if [[ $VALIDATION_FAILED -eq 0 ]]; then
    echo -e "${GREEN}╔══════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║  ✓ Entorno configurado correctamente         ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════╝${NC}"
    echo ""
    echo -e "  Activar entorno:   ${YELLOW}source $VENV_DIR/bin/activate${NC}"
    echo -e "  Lanzar API:        ${YELLOW}uvicorn api.main:app --reload${NC}"
    echo -e "  Lanzar Streamlit:  ${YELLOW}streamlit run app/streamlit_app.py${NC}"
    echo -e "  Iniciar Jupyter:   ${YELLOW}jupyter lab${NC}"
    echo ""
else
    echo -e "${RED}Algunos paquetes fallaron en la validación. Revisa los errores anteriores.${NC}"
    exit 1
fi
