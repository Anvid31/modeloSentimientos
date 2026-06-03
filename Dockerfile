# ============================================================
# Dockerfile — Análisis de Sentimiento ES
# Imagen única para API (FastAPI) y Dashboard (Streamlit).
# El servicio a arrancar se controla desde docker-compose.yml
# mediante la clave `command`.
#
# Build:
#   docker build -t sentimientos-es .
# Run API:
#   docker run -p 8000:8000 sentimientos-es
# Run Streamlit:
#   docker run -p 8501:8501 sentimientos-es \
#     streamlit run app/streamlit_app.py --server.port=8501 --server.address=0.0.0.0
# ============================================================

FROM python:3.12-slim

# ── Usuario sin privilegios (seguridad) ───────────────────────────────────────
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# ── Dependencias del sistema ──────────────────────────────────────────────────
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ── PyTorch CPU ───────────────────────────────────────────────────────────────
# Se instala primero y desde el índice oficial de wheels CPU para evitar
# descargar la variante CUDA (~2 GB) que PyPI puede resolver automáticamente.
# Esta capa se cachea independientemente del resto de requirements.
RUN pip install --no-cache-dir \
    "torch>=2.0" \
    --index-url https://download.pytorch.org/whl/cpu

# ── Resto de dependencias ─────────────────────────────────────────────────────
# pip detecta que torch ya está instalado y satisface torch>=2.0 → lo omite.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Código fuente ─────────────────────────────────────────────────────────────
COPY api/   api/
COPY app/   app/
COPY src/   src/

# ── Permisos ──────────────────────────────────────────────────────────────────
RUN chown -R appuser:appuser /app
USER appuser

# ── Variables de entorno ──────────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface \
    DEVICE=cpu

# ── Puertos ───────────────────────────────────────────────────────────────────
EXPOSE 8000 8501

# ── Healthcheck (API) ─────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Comando por defecto: FastAPI ──────────────────────────────────────────────
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
