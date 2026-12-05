"""Project corpus configuration and derived paths."""

from pathlib import Path


# Relative to data/raw.
CORPUS = "zh-cn/games"

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_ROOT = (DATA_DIR / "raw").resolve()
CHUNKS_DIR = DATA_DIR / "chunks"
INDEXES_DIR = DATA_DIR / "indexes"
AGENT_DB_PATH = DATA_DIR / "agent" / "conversations.sqlite3"

if not CORPUS.strip():
    raise ValueError("Set CORPUS in config.py, for example 'zh-cn/games'")

CORPUS_PATH = (RAW_ROOT / CORPUS.strip()).resolve()
CORPUS_NAME = "-".join(CORPUS_PATH.relative_to(RAW_ROOT).parts) or RAW_ROOT.name
JSONL_PATH = CHUNKS_DIR / f"{CORPUS_NAME}.chunks.jsonl"
SQLITE_PATH = INDEXES_DIR / f"{CORPUS_NAME}.fts5.sqlite3"
QDRANT_PATH = INDEXES_DIR / f"{CORPUS_NAME}.qdrant"
