"""RAGSystem: recuperación híbrida (BM25 + vectorial en Pinecone) y respuesta con fuentes.

    pregunta -> BM25 (corpus.jsonl) ─┐
                                     ├─ EnsembleRetriever (RRF) -> top-k -> LLM -> RAGAnswer
    pregunta -> embeddings -> Pinecone ┘
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

from langchain_classic.retrievers import EnsembleRetriever  # en LangChain 1.x se movió a langchain-classic
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from src.config import CORPUS_PATH, settings
from src.schemas import Fuente, RAGAnswer

logger = logging.getLogger(__name__)

Mode = Literal["hybrid", "vector", "bm25"]
NO_LO_SE = "No lo sé"


class RetrievalError(Exception):
    """No se pudo recuperar contexto (ej. Pinecone caído en modo vector)."""


# ---------------------------------------------------------------------------
# Recuperador vectorial sobre el SDK pinecone v10
# ---------------------------------------------------------------------------
class PineconeRetriever(BaseRetriever):
    """Retriever de LangChain sobre el SDK `pinecone` v10.

    Por qué no `PineconeVectorStore` (langchain-pinecone): su última versión
    (0.2.13) exige `pinecone<8` y no importa con el SDK v10 que pide la
    consigna. Este retriever hace lo mismo que su `.as_retriever(k=...)`:
    embebe la consulta, busca en el namespace y devuelve Documents con el
    texto guardado en los metadatos. Al heredar de BaseRetriever, funciona
    con `invoke`/`ainvoke` y dentro de un EnsembleRetriever.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: Any
    embeddings: Embeddings
    namespace: str
    k: int = 5

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        vector = self.embeddings.embed_query(query)
        respuesta = self.index.query(vector=vector, top_k=self.k, namespace=self.namespace, include_metadata=True)
        documentos = []
        for match in respuesta.matches:
            metadata = dict(match.metadata or {})
            texto = metadata.pop("text", "")
            documentos.append(Document(id=match.id, page_content=texto, metadata={**metadata, "score": match.score}))
        return documentos
    # Sin _aget_relevant_documents: BaseRetriever ejecuta la versión sync en un
    # hilo aparte cuando se llama con ainvoke, así no bloquea el event loop.


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
_RE_PALABRA = re.compile(r"\w+")
# Palabras vacías del inglés: en "How do I declare a dependency?" casi todo es
# relleno, y sin filtrarlas BM25 premia chunks que solo repiten "how", "do", "a".
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it of on or so "
    "that the this to use using we what when where which with you your".split()
)


def preprocesar_bm25(texto: str) -> list[str]:
    """Minúsculas + separación en palabras. `\\w` incluye dígitos y "_", así
    `OAuth2PasswordBearer` queda como un único token (`oauth2passwordbearer`) y
    `response_model` no se parte en dos: los identificadores exactos de la API
    son justamente donde BM25 le gana a la búsqueda vectorial."""
    return [t for t in _RE_PALABRA.findall(texto.lower()) if t not in _STOPWORDS]


def cargar_corpus(path: Path = CORPUS_PATH) -> list[Document]:
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero: python -m src.ingest (o --dry-run).")
    with path.open(encoding="utf-8") as f:
        filas = [json.loads(linea) for linea in f if linea.strip()]
    return [Document(id=r["id"], page_content=r["text"], metadata=r["metadata"]) for r in filas]


# ---------------------------------------------------------------------------
# RAGSystem
# ---------------------------------------------------------------------------
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Eres un asistente para un equipo de backend que responde preguntas sobre la "
     "documentación oficial de FastAPI.\n"
     "Reglas:\n"
     "- Responde SOLO con la información del contexto. No uses conocimiento propio.\n"
     "- Si el contexto no contiene la respuesta, responde exactamente \"No lo sé\" con encontrado=false y sin fuentes.\n"
     "- No inventes parámetros, clases ni código que no aparezcan en el contexto.\n"
     "- En fuentes, cita solo documentos del contexto, copiando su source, url y section.\n"
     "- Responde en el idioma de la pregunta."),
    ("human", "Contexto:\n\n{contexto}\n\nPregunta: {pregunta}"),
])


def _formatear_contexto(docs: list[Document]) -> str:
    bloques = []
    for i, d in enumerate(docs, start=1):
        m = d.metadata
        bloques.append(f"[Documento {i}] source: {m.get('source')} | url: {m.get('url')} | section: {m.get('section')}\n{d.page_content}")
    return "\n\n---\n\n".join(bloques)


class RAGSystem:
    def __init__(
        self,
        namespace: str | None = None,
        k: int = 5,
        weights: tuple[float, float] | None = None,
        docs: list[Document] | None = None,
        vector: BaseRetriever | None = None,
        fetch_k: int | None = None,
    ):
        """`weights` = (peso BM25, peso vectorial); por defecto, BM25_WEIGHT del .env.
        `docs` y `vector` permiten inyectar el corpus y el recuperador vectorial
        (los tests los usan para no depender de archivos ni de Pinecone).
        `fetch_k`: candidatos que aporta CADA recuperador antes de fusionar (por
        defecto FETCH_K del .env; si es 0, igual a k). El resultado final siempre
        se corta en k."""
        self.k = k
        self.fetch_k = max(fetch_k or settings.fetch_k or k, k)
        self.weights = list(weights or settings.hybrid_weights)
        # Por defecto, el namespace del proveedor de embeddings ACTIVO: consultar
        # con un modelo distinto al de la ingesta compararía vectores de
        # espacios diferentes y los resultados no tendrían sentido.
        self.namespace = namespace or settings.namespace

        self.bm25 = BM25Retriever.from_documents(docs or cargar_corpus(), k=self.fetch_k, preprocess_func=preprocesar_bm25)
        logger.info("BM25 listo con %d chunks.", len(self.bm25.docs))

        # El recuperador vectorial y el LLM se crean recién cuando se usan: así
        # el modo "bm25" funciona sin API keys ni conexión a Pinecone.
        self._vector: BaseRetriever | None = vector
        self._ensemble: EnsembleRetriever | None = None
        self._llm = None
        # True si alguna consulta "hybrid" tuvo que seguir solo con BM25.
        self.degradado = False

    # -- componentes perezosos ------------------------------------------------
    def _get_vector(self) -> BaseRetriever:
        if self._vector is None:
            from src.providers import get_embeddings
            from src.setup_index import get_pinecone

            pc = get_pinecone()
            self._vector = PineconeRetriever(
                index=pc.index(name=settings.index_name), embeddings=get_embeddings(), namespace=self.namespace,
                k=self.fetch_k,
            )
        return self._vector

    def _get_ensemble(self) -> EnsembleRetriever:
        if self._ensemble is None:
            # EnsembleRetriever combina los dos rankings con Reciprocal Rank
            # Fusion: cada documento suma peso / (60 + posición) en cada lista.
            # Usa posiciones y no scores, porque el score de BM25 y el coseno
            # de Pinecone están en escalas distintas y no se pueden sumar.
            self._ensemble = EnsembleRetriever(retrievers=[self.bm25, self._get_vector()], weights=self.weights)
        return self._ensemble

    def _get_llm(self):
        if self._llm is None:
            from src.providers import get_llm

            # json_schema: salida estructurada nativa. Los modelos actuales de
            # Anthropic no admiten el método por defecto (tool calling forzado).
            self._llm = get_llm("answer").with_structured_output(RAGAnswer, method="json_schema", include_raw=True)
        return self._llm

    # -- recuperación -------------------------------------------------------
    async def retrieve(self, query: str, mode: Mode = "hybrid") -> list[Document]:
        """Top-k chunks sin duplicados para la consulta, según el modo."""
        if mode == "bm25":
            docs = await self.bm25.ainvoke(query)
        elif mode == "vector":
            try:
                docs = await self._get_vector().ainvoke(query)
            except Exception as e:  # noqa: BLE001
                logger.error("Falló la búsqueda vectorial (%s: %s).", type(e).__name__, e)
                raise RetrievalError(f"Pinecone no disponible: {type(e).__name__}: {e}") from e
        elif mode == "hybrid":
            try:
                docs = await self._get_ensemble().ainvoke(query)
            except Exception as e:  # noqa: BLE001
                # Degradación controlada: mejor una respuesta solo léxica que ninguna.
                logger.warning("Falló Pinecone (%s: %s): se continúa SOLO con BM25.", type(e).__name__, e)
                self.degradado = True
                docs = await self.bm25.ainvoke(query)
        else:
            raise ValueError(f"Modo desconocido: {mode!r}. Usa hybrid, vector o bm25.")
        return self._top_k_unicos(docs)

    async def recuperar_listas(self, query: str) -> tuple[list[Document], list[Document]]:
        """Las dos listas de candidatos (fetch_k cada una) SIN fusionar.
        Lanza RetrievalError si Pinecone falla."""
        bm25_docs = await self.bm25.ainvoke(query)
        try:
            vector_docs = await self._get_vector().ainvoke(query)
        except Exception as e:  # noqa: BLE001
            raise RetrievalError(f"Pinecone no disponible: {type(e).__name__}: {e}") from e
        return bm25_docs, vector_docs

    def fusionar(self, bm25_docs: list[Document], vector_docs: list[Document],
                 weights: tuple[float, float]) -> list[Document]:
        """Fusiona dos rankings ya recuperados con la MISMA RRF del EnsembleRetriever.

        Sirve para comparar pesos sin repetir búsquedas: evaluate.py recupera
        una vez por modo y prueba todos los pesos sobre esas listas (sin gastar
        más llamadas de embeddings). Equivale a `retrieve(query, "hybrid")`
        con esos pesos.
        """
        ensemble = EnsembleRetriever(retrievers=[self.bm25, self.bm25], weights=list(weights))
        return self._top_k_unicos(ensemble.weighted_reciprocal_rank([bm25_docs, vector_docs]))

    def _top_k_unicos(self, docs: list[Document]) -> list[Document]:
        vistos, unicos = set(), []
        for d in docs:
            clave = d.id or d.page_content
            if clave not in vistos:
                vistos.add(clave)
                unicos.append(d)
        return unicos[: self.k]

    # -- respuesta ----------------------------------------------------------
    async def answer(self, query: str, mode: Mode = "hybrid") -> RAGAnswer:
        try:
            docs = await self.retrieve(query, mode)
            if not docs:
                return RAGAnswer(respuesta=NO_LO_SE, encontrado=False)

            salida = await (PROMPT | self._get_llm()).ainvoke({"contexto": _formatear_contexto(docs), "pregunta": query})
            motivo = salida["raw"].response_metadata.get("stop_reason") or salida["raw"].response_metadata.get("finish_reason")
            if motivo in ("max_tokens", "length", "refusal"):
                logger.warning("El modelo cortó la respuesta (motivo: %s).", motivo)
                return RAGAnswer(respuesta=f"{NO_LO_SE} (el modelo no completó la respuesta: {motivo}).", encontrado=False)
            if salida["parsed"] is None:
                raise ValueError(f"La respuesta no cumple el esquema: {salida['parsing_error']}")
            return self._validar_fuentes(salida["parsed"], docs)
        except Exception as e:  # noqa: BLE001 - ask.py no debe romperse por un error de API
            logger.error("No se pudo responder (%s: %s).", type(e).__name__, e)
            return RAGAnswer(respuesta=f"No se pudo responder por un error técnico ({type(e).__name__}: {e})", encontrado=False)

    def _validar_fuentes(self, respuesta: RAGAnswer, docs: list[Document]) -> RAGAnswer:
        """Descarta fuentes que no estén entre los documentos recuperados (el LLM
        podría "recordar" una página de su entrenamiento). Los datos de cada
        fuente se toman de nuestros metadatos, no del texto del LLM."""
        if not respuesta.encontrado:
            return RAGAnswer(respuesta=NO_LO_SE, encontrado=False)

        recuperados = {d.metadata["source"]: d.metadata for d in reversed(docs)}  # gana el mejor rankeado
        fuentes: dict[str, Fuente] = {}
        for f in respuesta.fuentes:
            if f.source in recuperados:
                m = recuperados[f.source]
                fuentes[f.source] = Fuente(source=f.source, url=m["url"], section=m["section"])
            else:
                logger.warning("Fuente descartada (no estaba en el contexto): %s", f.source)

        if not fuentes:
            # Una respuesta sin ninguna fuente real no se puede verificar.
            logger.warning("Ninguna fuente citada es válida: se responde 'No lo sé'.")
            return RAGAnswer(respuesta=NO_LO_SE, encontrado=False)
        return RAGAnswer(respuesta=respuesta.respuesta, encontrado=True, fuentes=list(fuentes.values()))
