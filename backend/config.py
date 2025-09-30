import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
# also allow project root .env
if (Path.cwd() / ".env").exists():
    ENV_PATH = Path.cwd() / ".env"

load_dotenv(dotenv_path=ENV_PATH)

# Normalize token names used across the project
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HUGGINGFACE_TOKEN") or ""
HF_SUMMARIZER_LOCAL_PATH = os.getenv("HF_SUMMARIZER_LOCAL_PATH") or os.getenv(
    "HF_SUMMARIZER_LOCAL_PATH",
    r"C:\Users\haris\.cache\huggingface\hub\models--sshleifer--distilbart-cnn-12-6"
)
ALLOW_EMAIL_TEST = bool(os.getenv("ALLOW_EMAIL_TEST", ""))