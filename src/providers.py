"""Fábricas de embeddings y de LLM: diccionarios `proveedor -> constructor`.

Agregar un proveedor es sumar una función y una entrada al diccionario, sin
tocar una cadena de if/elif. Los imports de cada SDK están DENTRO de su
constructor: así solo hace falta la key (y el paquete) del proveedor que se usa.

Nota: Anthropic NO ofrece un modelo de embeddings propio (su documentación
recomienda Voyage AI). Por eso el LLM puede ser Claude, pero los embeddings
salen de OpenAI o de Voyage.
"""

import logging
import os
from collections.abc import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import settings

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Configuración inválida: proveedor desconocido o falta una API key."""


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
# La dimensión depende del modelo y el índice de Pinecone se crea con ella.
# Verificadas en la doc oficial: text-embedding-3-small = 1536;
# voyage-4 = 1024 por defecto (admite 256, 512, 1024 y 2048).
EMBEDDING_DIMENSIONS: dict[str, int] = {"openai": 1536, "voyage": 1024}

_API_KEYS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "voyage": "VOYAGE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def _exigir_key(proveedor: str) -> None:
    variable = _API_KEYS[proveedor]
    if not os.getenv(variable):
        raise ConfigError(f"Falta {variable} en el .env (necesaria para el proveedor '{proveedor}').")


def _openai_embeddings() -> Embeddings:
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings.openai_embedding_model, dimensions=EMBEDDING_DIMENSIONS["openai"])


def _voyage_embeddings() -> Embeddings:
    from langchain_voyageai import VoyageAIEmbeddings

    # Voyage distingue consultas de documentos (input_type="query"/"document");
    # LangChain lo hace solo: embed_query usa "query" y embed_documents "document".
    return VoyageAIEmbeddings(
        model=settings.voyage_embedding_model,
        output_dimension=EMBEDDING_DIMENSIONS["voyage"],
        batch_size=100,
    )


_EMBEDDINGS: dict[str, Callable[[], Embeddings]] = {
    "openai": _openai_embeddings,
    "voyage": _voyage_embeddings,
}


def _validar(proveedor: str, opciones: dict) -> None:
    if proveedor not in opciones:
        raise ConfigError(f"Proveedor '{proveedor}' no soportado. Opciones: {', '.join(opciones)}.")


def get_embedding_dimension(provider: str | None = None) -> int:
    proveedor = provider or settings.embedding_provider
    _validar(proveedor, _EMBEDDINGS)
    return EMBEDDING_DIMENSIONS[proveedor]


def get_embeddings(provider: str | None = None) -> Embeddings:
    proveedor = provider or settings.embedding_provider
    _validar(proveedor, _EMBEDDINGS)
    _exigir_key(proveedor)
    logger.info("Embeddings: proveedor=%s, dimensión=%d", proveedor, EMBEDDING_DIMENSIONS[proveedor])
    return _EMBEDDINGS[proveedor]()


# ---------------------------------------------------------------------------
# LLM (role="answer" responde preguntas; role="judge" evalúa chunks)
# ---------------------------------------------------------------------------
def _anthropic_llm(role: str) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    modelo = settings.judge_model if role == "judge" else settings.anthropic_model
    # SIN temperature: los modelos actuales de Anthropic la rechazan (error 400).
    # El juez solo devuelve {"util", "motivo"}: no necesita 16000 tokens.
    return ChatAnthropic(
        model=modelo,
        max_tokens=2048 if role == "judge" else settings.llm_max_tokens,
        max_retries=3,
    )


def _openai_llm(role: str) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    modelo = settings.openai_judge_model if role == "judge" else settings.openai_model
    # temperature=0: respuestas lo más deterministas posible (RAG y evaluación).
    return ChatOpenAI(model=modelo, temperature=0, max_retries=3)


_LLMS: dict[str, Callable[[str], BaseChatModel]] = {
    "anthropic": _anthropic_llm,
    "openai": _openai_llm,
}


def get_llm(role: str = "answer", provider: str | None = None) -> BaseChatModel:
    proveedor = provider or settings.llm_provider
    _validar(proveedor, _LLMS)
    _exigir_key(proveedor)
    llm = _LLMS[proveedor](role)
    logger.info("LLM (%s): proveedor=%s, modelo=%s", role, proveedor, getattr(llm, "model", None) or getattr(llm, "model_name", "?"))
    return llm
