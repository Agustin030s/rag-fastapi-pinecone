"""Configuración central: todo se lee del `.env`, con un valor por defecto.

Así ningún módulo tiene valores "mágicos" repartidos. Las API keys NO se
guardan aquí: cada SDK las lee directamente del entorno (PINECONE_API_KEY,
OPENAI_API_KEY, VOYAGE_API_KEY, ANTHROPIC_API_KEY).
"""

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Cargamos el .env al importar: cualquier script que use config ve lo mismo.
load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "fastapi_docs"
ARTIFACTS_DIR = ROOT / "artifacts"
CORPUS_PATH = ARTIFACTS_DIR / "corpus.jsonl"
FAILED_BATCHES_PATH = ARTIFACTS_DIR / "failed_batches.json"
GOLDEN_SET_PATH = ROOT / "eval" / "golden_set.json"
RESULTS_PATH = ROOT / "eval" / "results.json"

DOCS_BASE_URL = "https://fastapi.tiangolo.com/"


def _int(nombre: str, defecto: int) -> int:
    valor = os.getenv(nombre, "").strip()
    try:
        return int(valor) if valor else defecto
    except ValueError as e:
        raise ValueError(f"La variable {nombre} debe ser un entero (valor actual: {valor!r}).") from e


def _float(nombre: str, defecto: float) -> float:
    valor = os.getenv(nombre, "").strip()
    try:
        return float(valor) if valor else defecto
    except ValueError as e:
        raise ValueError(f"La variable {nombre} debe ser un número (valor actual: {valor!r}).") from e


def _str(nombre: str, defecto: str) -> str:
    return (os.getenv(nombre) or defecto).strip()


@dataclass(frozen=True)
class Settings:
    index_name: str = _str("INDEX_NAME", "rag-fastapi")
    embedding_provider: str = _str("EMBEDDING_PROVIDER", "openai").lower()
    llm_provider: str = _str("LLM_PROVIDER", "anthropic").lower()

    # Modelos (verifica los nombres vigentes en la documentación oficial).
    openai_embedding_model: str = _str("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    voyage_embedding_model: str = _str("VOYAGE_EMBEDDING_MODEL", "voyage-4")
    anthropic_model: str = _str("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    judge_model: str = _str("JUDGE_MODEL", "claude-haiku-5-5")
    openai_model: str = _str("OPENAI_MODEL", "gpt-4o-mini")
    openai_judge_model: str = _str("OPENAI_JUDGE_MODEL", "gpt-4o-mini")
    llm_max_tokens: int = _int("LLM_MAX_TOKENS", 16000)

    # Recuperación y chunking.
    top_k: int = _int("TOP_K", 5)
    chunk_size: int = _int("CHUNK_SIZE", 600)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 80)
    min_chunk_tokens: int = _int("MIN_CHUNK_TOKENS", 50)
    # Peso de BM25 en el ensemble híbrido; el vectorial recibe 1 - BM25_WEIGHT.
    # Elegido con `python evaluate.py --sweep-weights` (ver README).
    bm25_weight: float = _float("BM25_WEIGHT", 0.3)
    # Candidatos que aporta cada recuperador al ensemble (0 = igual a TOP_K).
    fetch_k: int = _int("FETCH_K", 0)

    # Pinecone Serverless.
    pinecone_cloud: str = _str("PINECONE_CLOUD", "aws")
    pinecone_region: str = _str("PINECONE_REGION", "us-east-1")

    @property
    def hybrid_weights(self) -> tuple[float, float]:
        """(peso BM25, peso vectorial), en el orden de los retrievers del ensemble."""
        if not 0.0 <= self.bm25_weight <= 1.0:
            raise ValueError(f"BM25_WEIGHT debe estar entre 0 y 1 (valor actual: {self.bm25_weight}).")
        return (self.bm25_weight, round(1.0 - self.bm25_weight, 4))

    @property
    def namespace(self) -> str:
        # Un namespace por proveedor de embeddings: ver ingest.py.
        return f"fastapi-docs-{self.embedding_provider}"


settings = Settings()


def setup_logging(level: int = logging.INFO) -> None:
    """Formato común de logs para los scripts (los módulos solo usan getLogger)."""
    # En algunas consolas de Windows la salida no es UTF-8 y los acentos se rompen.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # Los clientes HTTP registran cada request en INFO: demasiado ruido.
    for ruidoso in ("httpx", "httpx2", "urllib3", "openai", "anthropic", "pinecone"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
