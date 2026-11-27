"""Crea el índice de Pinecone Serverless, o verifica que el existente sirva.

Uso:  python -m src.setup_index

Usa el SDK `pinecone` v10 directamente (paquete `pinecone`, NO el viejo
`pinecone-client`). Las llamadas del SDK son bloqueantes, por eso dentro de
las funciones async se ejecutan con `asyncio.to_thread`: el event loop queda
libre mientras esperamos la red.
"""

import asyncio
import logging
import os
import sys
from typing import Any

from pinecone import Pinecone, PineconeError, ServerlessSpec, UnauthorizedError

from src.config import settings, setup_logging
from src.providers import ConfigError, get_embedding_dimension

logger = logging.getLogger(__name__)

ESPERA_SEGUNDOS = 2
MAX_ESPERA_SEGUNDOS = 180


class IndexDimensionMismatchError(Exception):
    """El índice existe pero con otra dimensión que la del proveedor activo."""


def get_pinecone() -> Pinecone:
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise ConfigError("Falta PINECONE_API_KEY en el .env.")
    return Pinecone(api_key=api_key)


def is_ready(status: Any) -> bool:
    """Lee `ready` tanto si el SDK devuelve un objeto (status.ready) como un dict
    (status["ready"]): cambió entre versiones del SDK."""
    if status is None:
        return False
    if isinstance(status, dict):
        return bool(status.get("ready"))
    return bool(getattr(status, "ready", False))


async def ensure_index(pc: Pinecone | None = None) -> None:
    """Deja el índice listo para usar. Lanza un error claro si no es compatible."""
    pc = pc or get_pinecone()
    nombre = settings.index_name
    dimension = get_embedding_dimension()

    try:
        existe = await asyncio.to_thread(pc.has_index, nombre)
    except UnauthorizedError as e:
        raise ConfigError("Pinecone rechazó la API key (401). Revisa PINECONE_API_KEY en el .env.") from e

    if existe:
        descripcion = await asyncio.to_thread(pc.describe_index, nombre)
        if descripcion.dimension != dimension:
            # Protección contra el error más común al cambiar de proveedor: los
            # vectores de 1536 dimensiones no entran en un índice de 1024 (ni al
            # revés), y Pinecone lo rechazaría recién en el primer upsert.
            raise IndexDimensionMismatchError(
                f"El índice '{nombre}' tiene dimensión {descripcion.dimension}, pero el proveedor de "
                f"embeddings activo ('{settings.embedding_provider}') genera vectores de {dimension}. "
                "Solución: usa otro INDEX_NAME en el .env (ej. rag-fastapi-"
                f"{settings.embedding_provider}) o vuelve al EMBEDDING_PROVIDER con el que se creó el índice."
            )
        logger.info("El índice '%s' ya existe (dimensión %d, métrica %s).", nombre, dimension, descripcion.metric)
    else:
        logger.info("Creando el índice '%s' (Serverless %s/%s, dimensión %d)...",
                    nombre, settings.pinecone_cloud, settings.pinecone_region, dimension)
        # Métrica coseno: compara la DIRECCIÓN de los vectores y no su largo, que
        # es lo que importa en similitud semántica. Es la métrica recomendada por
        # OpenAI y Voyage para sus embeddings (que además vienen normalizados).
        # timeout=-1: no bloquea; esperamos nosotros sin trabar el event loop.
        await asyncio.to_thread(
            pc.create_index,
            name=nombre,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            timeout=-1,
        )

    await _esperar_listo(pc, nombre)


async def _esperar_listo(pc: Pinecone, nombre: str) -> None:
    esperado = 0
    while True:
        descripcion = await asyncio.to_thread(pc.describe_index, nombre)
        if is_ready(descripcion.status):
            logger.info("Índice '%s' listo. Host: %s", nombre, descripcion.host)
            return
        if esperado >= MAX_ESPERA_SEGUNDOS:
            raise TimeoutError(f"El índice '{nombre}' no estuvo listo tras {MAX_ESPERA_SEGUNDOS} s.")
        logger.info("Esperando a que el índice esté listo...")
        await asyncio.sleep(ESPERA_SEGUNDOS)
        esperado += ESPERA_SEGUNDOS


def main() -> int:
    setup_logging()
    try:
        asyncio.run(ensure_index())
    except (ConfigError, IndexDimensionMismatchError, TimeoutError) as e:
        logger.error("%s", e)
        return 1
    except PineconeError as e:
        logger.error("Error de Pinecone (%s): %s", type(e).__name__, e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
