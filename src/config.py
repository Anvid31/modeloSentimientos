"""
Configuración central del proyecto.
Las variables se leen del archivo .env (o del entorno del sistema).
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ── Modelo ────────────────────────────────────────────────────
MODEL_NAME: str = os.getenv(
    "MODEL_NAME",
    "pysentimiento/robertuito-sentiment-analysis",
)

# ── Inferencia ────────────────────────────────────────────────
BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "32"))
DEVICE: str = os.getenv("DEVICE", "cpu")

# ── API ───────────────────────────────────────────────────────
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
API_WORKERS: int = int(os.getenv("API_WORKERS", "1"))

# ── HuggingFace ───────────────────────────────────────────────
HF_HOME: str = os.getenv("HF_HOME", ".cache/huggingface")
os.environ.setdefault("HF_HOME", HF_HOME)
