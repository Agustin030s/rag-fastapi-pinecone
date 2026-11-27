"""Pipeline de ingesta: .md -> limpieza -> chunks -> embeddings -> Pinecone.

Uso:
    python -m src.ingest            # sube los vectores (omite si el namespace ya tiene)
    python -m src.ingest --reindex  # borra el namespace y vuelve a subir todo
    python -m src.ingest --dry-run  # solo limpia, divide y escribe corpus.jsonl (sin APIs)

Siempre escribe `artifacts/corpus.jsonl`: BM25 necesita el corpus completo en
memoria y no puede pedírselo a Pinecone.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

import tiktoken
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pydantic import ValidationError

from src.config import ARTIFACTS_DIR, CORPUS_PATH, DOCS_BASE_URL, DOCS_DIR, FAILED_BATCHES_PATH, settings, setup_logging
from src.schemas import Chunk, ChunkMetadata

logger = logging.getLogger(__name__)

BATCH_SIZE = 100
MAX_INTENTOS = 4
T = TypeVar("T")

# cl100k_base es el tokenizador de los modelos de OpenAI. Para Voyage o Claude
# el conteo es aproximado, pero alcanza para dimensionar chunks.
_ENCODING = tiktoken.get_encoding("cl100k_base")


def contar_tokens(texto: str) -> int:
    return len(_ENCODING.encode(texto))


# ---------------------------------------------------------------------------
# 1. Limpieza de la sintaxis propia de la doc de FastAPI
# ---------------------------------------------------------------------------
# {* ../../docs_src/x.py hl[3] *} y {!../../docs_src/x.py!} incluyen código de
# archivos externos que no descargamos: en el .md solo queda la ruta, que no
# aporta texto y ensucia BM25 con tokens como "docs_src" o "tutorial001".
_RE_INCLUDE = re.compile(r"\{\*.*?\*\}|\{!.*?!\}", re.DOTALL)
_RE_COMENTARIO_HTML = re.compile(r"<!--.*?-->", re.DOTALL)
# "/// tip | Título" abre un bloque, "///" lo cierra; "//// tab | Python 3.10+"
# abre una pestaña. Quitamos las marcas y conservamos el texto de adentro.
_RE_BLOQUE = re.compile(r"^[ \t]*/{3,4}[ \t]*([A-Za-z]+)?[ \t]*(?:\|[ \t]*(.*?))?[ \t]*$", re.MULTILINE)
# Los headers traen un ancla: "# First Steps { #first-steps }".
_RE_ANCLA = re.compile(r"[ \t]*\{[ \t]*#[\w-]+[ \t]*\}[ \t]*$", re.MULTILINE)
# Líneas que son solo una etiqueta HTML de maquetado (<img>, <div class="termy">).
_RE_HTML_SUELTO = re.compile(r"^[ \t]*</?(?:img|div|br)\b[^>]*>[ \t]*$", re.MULTILINE)
_RE_LINEAS_VACIAS = re.compile(r"\n{3,}")


def _reemplazar_bloque(m: re.Match) -> str:
    tipo, titulo = m.group(1), m.group(2)
    # El título de un tip o una nota puede aportar ("Authorize button!"); el de
    # una pestaña ("Python 3.10+") no.
    return titulo if titulo and (tipo or "").lower() != "tab" else ""


def limpiar_markdown(texto: str) -> str:
    texto = _RE_INCLUDE.sub("", texto)
    texto = _RE_COMENTARIO_HTML.sub("", texto)
    texto = _RE_BLOQUE.sub(_reemplazar_bloque, texto)
    texto = _RE_ANCLA.sub("", texto)
    texto = _RE_HTML_SUELTO.sub("", texto)
    texto = _RE_LINEAS_VACIAS.sub("\n\n", texto)
    return texto.strip()


# ---------------------------------------------------------------------------
# 2. Chunking en dos pasos
# ---------------------------------------------------------------------------
_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def _crear_splitters() -> tuple[MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter]:
    # Paso 1: por headers, para que cada chunk sepa a qué sección pertenece.
    por_headers = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADERS)
    # Paso 2: las secciones largas se dividen midiendo en TOKENS, no en caracteres
    # (los límites y el costo de los modelos se cuentan en tokens). 600 tokens
    # está dentro del rango de 500 a 800 que equilibra contexto (el chunk se
    # entiende solo) y precisión (no mezcla varios temas en un mismo vector).
    # El solapamiento de 80 evita cortar una idea justo en el borde.
    por_tokens = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=contar_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return por_headers, por_tokens


def _url_publica(source: str) -> str:
    # tutorial/security/first-steps.md -> https://fastapi.tiangolo.com/tutorial/security/first-steps/
    # tutorial/security/index.md       -> https://fastapi.tiangolo.com/tutorial/security/
    ruta = source.removesuffix(".md").removesuffix("index")
    return DOCS_BASE_URL + ruta.rstrip("/") + "/"


def _slug(texto: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", texto.lower()).strip("-")


def _tags(source: str, headers: list[str]) -> list[str]:
    partes = Path(source).with_suffix("").parts  # ('tutorial', 'security', 'first-steps')
    tags = [p for p in partes if p != "index"] + [_slug(h) for h in headers]
    return [t for t in dict.fromkeys(tags) if t]  # sin vacíos ni duplicados, en orden


def chunk_id(source: str, chunk_index: int) -> str:
    # ID estable: el mismo chunk siempre tiene el mismo ID, así reingestar
    # sobrescribe (upsert) en lugar de duplicar.
    return hashlib.sha256(f"{source}#{chunk_index}".encode()).hexdigest()


def crear_chunks(docs_dir: Path = DOCS_DIR) -> tuple[list[Chunk], int]:
    """Devuelve (chunks válidos, cantidad de archivos procesados)."""
    por_headers, por_tokens = _crear_splitters()
    ahora = datetime.now(timezone.utc)
    archivos = sorted(docs_dir.rglob("*.md"))
    chunks: list[Chunk] = []
    descartados = 0

    for archivo in archivos:
        source = archivo.relative_to(docs_dir).as_posix()
        texto = limpiar_markdown(archivo.read_text(encoding="utf-8"))
        chunk_index = 0
        for seccion in por_headers.split_text(texto):
            # MarkdownHeaderTextSplitter une las líneas con "  \n" (salto de
            # línea de Markdown); lo volvemos a un "\n" normal.
            seccion.page_content = seccion.page_content.replace("  \n", "\n")
            # Sin ** ni `: "**FastAPI**'s `OAuth2PasswordBearer`" -> "FastAPI's OAuth2PasswordBearer".
            headers = [re.sub(r"[*`]", "", seccion.metadata[k]) for _, k in _HEADERS if k in seccion.metadata]
            section = " > ".join(headers) or Path(source).stem
            for parte in por_tokens.split_text(seccion.page_content):
                # Anteponemos la sección: un chunk del medio de la página no
                # repite el título, y sin él "OAuth2 first steps" no se parecería
                # a sus fragmentos (ni para BM25 ni para los embeddings).
                contenido = f"{section}\n\n{parte.strip()}"
                tokens = contar_tokens(contenido)
                if tokens < settings.min_chunk_tokens:  # ruido: títulos sueltos, restos
                    descartados += 1
                    continue
                try:
                    chunks.append(Chunk(
                        id=chunk_id(source, chunk_index),
                        text=contenido,
                        metadata=ChunkMetadata(
                            # El texto va en los metadatos: Pinecone lo devuelve en
                            # cada match y no hace falta otra base de datos.
                            text=contenido,
                            source=source,
                            url=_url_publica(source),
                            # "página" aplica a PDFs; en Markdown su equivalente
                            # es la sección + chunk_index.
                            section=section,
                            category=Path(source).parts[0],
                            tags=_tags(source, headers),
                            chunk_index=chunk_index,
                            token_count=tokens,
                            ingested_at=ahora.isoformat(timespec="seconds"),
                            ingested_ts=ahora.timestamp(),
                        ),
                    ))
                    chunk_index += 1
                except ValidationError as e:
                    descartados += 1
                    logger.warning("Chunk inválido en %s (se omite): %s", source, e.errors()[0]["msg"])

    logger.info("%d chunks creados de %d archivos (%d descartados por < %d tokens o inválidos).",
                len(chunks), len(archivos), descartados, settings.min_chunk_tokens)
    return chunks, len(archivos)


def guardar_corpus(chunks: list[Chunk], path: Path = CORPUS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            # El texto ya va en "text": no lo repetimos dentro de metadata.
            meta = c.metadata.model_dump(exclude={"text"})
            f.write(json.dumps({"id": c.id, "text": c.text, "metadata": meta}, ensure_ascii=False) + "\n")
    logger.info("Corpus para BM25 guardado en %s", path.relative_to(path.parent.parent))


# ---------------------------------------------------------------------------
# 3. Subida a Pinecone, por lotes y con reintentos
# ---------------------------------------------------------------------------
def _es_reintentable(exc: Exception) -> bool:
    """Rate limit (429), errores del servidor (5xx) y de red se reintentan.
    Una key inválida (401) o un request mal formado (400) no: fallarían igual."""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    nombre = type(exc).__name__
    return isinstance(exc, (ConnectionError, TimeoutError)) or any(
        palabra in nombre for palabra in ("Connection", "Timeout", "RateLimit")
    )


def con_reintentos(fn: Callable[[], T], descripcion: str) -> T:
    for intento in range(1, MAX_INTENTOS + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - se filtra con _es_reintentable
            if intento == MAX_INTENTOS or not _es_reintentable(e):
                raise
            espera = 2 ** (intento - 1)  # backoff exponencial: 1 s, 2 s, 4 s
            logger.warning("%s falló (%s). Reintento %d/%d en %d s...",
                           descripcion, type(e).__name__, intento, MAX_INTENTOS - 1, espera)
            time.sleep(espera)
    raise RuntimeError("inalcanzable")


def _vectores_en_namespace(index: Any, namespace: str) -> int:
    stats = con_reintentos(index.describe_index_stats, "describe_index_stats")
    resumen = (stats.namespaces or {}).get(namespace)
    return resumen.vector_count if resumen else 0


def subir_chunks(index: Any, chunks: list[Chunk], embeddings: Any, namespace: str) -> int:
    subidos = 0
    fallidos: list[dict] = []
    for inicio in range(0, len(chunks), BATCH_SIZE):
        lote = chunks[inicio:inicio + BATCH_SIZE]
        nro = inicio // BATCH_SIZE + 1
        try:
            vectores_emb = con_reintentos(lambda: embeddings.embed_documents([c.text for c in lote]), f"Embeddings lote {nro}")
            vectores = [
                {"id": c.id, "values": v, "metadata": c.metadata.model_dump()}
                for c, v in zip(lote, vectores_emb, strict=True)
            ]
            con_reintentos(lambda: index.upsert(vectors=vectores, namespace=namespace), f"Upsert lote {nro}")
            subidos += len(lote)
            logger.info("Lote %d: %d vectores subidos (%d/%d).", nro, len(lote), subidos, len(chunks))
        except Exception as e:  # noqa: BLE001 - un lote fallido no frena a los demás
            logger.error("Lote %d falló definitivamente (%s: %s).", nro, type(e).__name__, e)
            fallidos.append({"lote": nro, "error": f"{type(e).__name__}: {e}", "ids": [c.id for c in lote]})

    if fallidos:
        FAILED_BATCHES_PATH.write_text(json.dumps(fallidos, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.error("%d lotes fallaron; detalle en %s", len(fallidos), FAILED_BATCHES_PATH.name)
    else:
        # Si una corrida anterior había fallado, su archivo ya no describe el estado actual.
        FAILED_BATCHES_PATH.unlink(missing_ok=True)
    return subidos


def _esperar_stats(index: Any, namespace: str, esperados: int) -> int:
    # Las estadísticas de Pinecone son "eventualmente consistentes": justo
    # después del upsert pueden mostrar menos vectores. Consultamos varias veces.
    cantidad = 0
    for _ in range(10):
        cantidad = _vectores_en_namespace(index, namespace)
        if cantidad >= esperados:
            break
        time.sleep(3)
    return cantidad


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def run(dry_run: bool = False, reindex: bool = False) -> int:
    chunks, archivos = crear_chunks()
    if not chunks:
        logger.error("No hay chunks. ¿Ejecutaste python scripts/download_docs.py?")
        return 1
    guardar_corpus(chunks)
    promedio = sum(c.metadata.token_count for c in chunks) / len(chunks)
    subidos = 0

    if dry_run:
        logger.info("--dry-run: no se llama a ninguna API.")
    else:
        # Imports diferidos: --dry-run funciona sin keys ni conexión.
        from src.providers import get_embeddings
        from src.setup_index import ensure_index, get_pinecone

        pc = get_pinecone()
        asyncio.run(ensure_index(pc))
        index = pc.index(name=settings.index_name)
        # Un namespace por proveedor: vectores de modelos distintos viven en
        # espacios distintos y no se pueden comparar; mezclarlos daría
        # resultados sin sentido. Además los namespaces aíslan los datos: se
        # puede borrar o reindexar uno sin tocar el otro.
        namespace = settings.namespace
        existentes = _vectores_en_namespace(index, namespace)

        if existentes and not reindex:
            logger.info("El namespace '%s' ya tiene %d vectores: se omite la subida (usa --reindex).", namespace, existentes)
        else:
            if existentes:
                # Borramos primero: si el nuevo chunking genera menos chunks, los
                # IDs sobrantes quedarían huérfanos.
                logger.info("--reindex: borrando %d vectores del namespace '%s'.", existentes, namespace)
                con_reintentos(lambda: index.delete(delete_all=True, namespace=namespace), "delete")
            subidos = subir_chunks(index, chunks, get_embeddings(), namespace)
            total = _esperar_stats(index, namespace, subidos)
            logger.info("describe_index_stats: el namespace '%s' tiene %d vectores.", namespace, total)

    logger.info("=" * 60)
    logger.info("Archivos procesados: %d", archivos)
    logger.info("Chunks creados:      %d", len(chunks))
    logger.info("Tokens promedio:     %.1f", promedio)
    logger.info("Vectores subidos:    %d", subidos)
    return 0


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Ingesta de la doc de FastAPI en Pinecone.")
    parser.add_argument("--dry-run", action="store_true", help="limpia y divide sin llamar a ninguna API")
    parser.add_argument("--reindex", action="store_true", help="reingesta aunque el namespace ya tenga vectores")
    args = parser.parse_args()
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    try:
        return run(dry_run=args.dry_run, reindex=args.reindex)
    except Exception as e:  # noqa: BLE001 - error controlado y código de salida 1
        logger.error("La ingesta falló (%s): %s", type(e).__name__, e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
