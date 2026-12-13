import os


APP_ENV = os.getenv("APP_ENV", "production")
TABLE_NAME = os.getenv("TABLE_NAME", "afterplay-feedback")
GAMES_TABLE_NAME = os.getenv("GAMES_TABLE_NAME", "afterplay-games")
GAME_ID_PATTERN = r"^game_[0-9a-f]{16}$"
GAME_KEY_HEADER = "x-game-key"
PROJECT_ID = os.getenv("PROJECT_ID", "AFTERPLAY")
INDEX_NAME = "ProjectCreatedAtIndex"

# E5 model files are downloaded at image build time (download_model.py) into E5_MODEL_DIR.
E5_MODEL_DIR = os.getenv("E5_MODEL_DIR", "/opt/models/e5")
E5_MODEL_FILE = os.getenv("E5_MODEL_FILE", "model_int8.onnx")

MAX_INPUT_LENGTH = int(os.getenv("MAX_INPUT_LENGTH", "2000"))
MAX_KEYWORDS = int(os.getenv("MAX_KEYWORDS", "3"))

ORT_INTRA_OP_THREADS = int(os.getenv("ORT_INTRA_OP_THREADS", "1"))
ORT_INTER_OP_THREADS = int(os.getenv("ORT_INTER_OP_THREADS", "1"))

# Similar-report search uses E5 embeddings stored with each record (embedding_b64).
ENABLE_SIMILARITY_SEARCH = (
    os.getenv("ENABLE_SIMILARITY_SEARCH", "true").lower() == "true"
)
SIMILARITY_MAX_CANDIDATES = 100

MODEL_VERSION = os.getenv("MODEL_VERSION", "afterplay-e5base-ft-v1.0.0")
PIPELINE_VERSION = "3.1.0"
EMBEDDING_MODEL = "multilingual-e5-small-int8"          # keywords / summary / similar reports
CLASSIFIER_MODEL = "multilingual-e5-base-finetuned-fp32"   # category (falls back to a numpy hybrid if the model file is missing)

CATEGORIES = (
    "bug_report",
    "feature_request",
    "praise",
    "other",
)

ADMIN_GROUP = os.getenv("ADMIN_GROUP", "admin")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
CORS_ORIGIN = os.getenv("CORS_ORIGIN", "")
