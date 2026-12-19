import logging
import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

ML_SERVICE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ML_SERVICE_DIR.parent

# Automatically load backend/.env without overwriting explicit OS/test env vars
load_dotenv(dotenv_path=ML_SERVICE_DIR / ".env", override=False)

CBC_DATASET_FILENAME = "diagnosed_cbc_data_v4.csv"
DATASETS_DIR = Path(os.getenv("DATASETS_DIR", str(ML_SERVICE_DIR / "data" / "datasets")))
CBC_DATASET_PATH = DATASETS_DIR / CBC_DATASET_FILENAME
TARGET_COLUMN = "Diagnosis"

UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", str(ML_SERVICE_DIR / "uploads")))
KNOWLEDGE_FILES_DIR = Path(os.getenv("KNOWLEDGE_FILES_DIR", str(ML_SERVICE_DIR / "knowledge_files")))

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017/nidaan_speaks")
CLIENT_ORIGIN = (
    os.getenv("CORS_ORIGINS", "").strip()
    or os.getenv(
        "CLIENT_ORIGIN",
        "http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174",
    )
)

# JWT Authentication settings (never hardcode a static secret or log its value)
_env_jwt_secret = os.getenv("JWT_SECRET_KEY", "").strip()
if _env_jwt_secret:
    JWT_SECRET_KEY = _env_jwt_secret
else:
    JWT_SECRET_KEY = secrets.token_urlsafe(32)
    logger.warning(
        "JWT_SECRET_KEY is not set in environment; using a process-ephemeral random secret. "
        "Set JWT_SECRET_KEY in backend/.env for persistent sessions across restarts."
    )
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256").strip() or "HS256"
JWT_ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

ARTIFACTS_DIR = ML_SERVICE_DIR / "artifacts"
RESULTS_DIR = ML_SERVICE_DIR / "results"

RAG_INDEX_DIR = Path(os.getenv("RAG_INDEX_DIR", str(ARTIFACTS_DIR / "rag_index")))
KNOWLEDGE_CORPUS_DIR = ML_SERVICE_DIR / "knowledge_corpus"
RAG_RESULTS_DIR = RESULTS_DIR / "stage6_rag"
DEFAULT_EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RAG_RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL_MODE", "").strip().lower()
DEFAULT_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "550"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "90"))
MAX_RAG_TOP_K = 20

RANDOM_SEED = 42
TEST_SIZE = 0.20
DEFAULT_CV_FOLDS = 5

IDENTIFIER_LIKE_COLUMNS = {"patientid", "patient_id", "id", "record_id"}
