"""Tests del recuperador (sin API keys ni red): python -m unittest

El corpus de BM25 y el recuperador vectorial se inyectan en RAGSystem, así
no se lee artifacts/corpus.jsonl ni se llama a Pinecone.
"""

import asyncio
import unittest
from types import SimpleNamespace

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from src.rag_system import NO_LO_SE, PineconeRetriever, RAGSystem, RetrievalError, preprocesar_bm25
from src.schemas import Fuente, RAGAnswer


def _doc(source: str, texto: str) -> Document:
    return Document(id=source, page_content=texto, metadata={
        "source": source, "section": source.split("/")[-1], "url": f"https://fastapi.tiangolo.com/{source}/",
    })


CORPUS = [
    _doc("tutorial/security/first-steps.md", "OAuth2PasswordBearer receives the tokenUrl parameter"),
    _doc("tutorial/background-tasks.md", "BackgroundTasks run after returning a response"),
    _doc("tutorial/cors.md", "CORSMiddleware allows origins from a frontend in another domain"),
    _doc("tutorial/testing.md", "TestClient lets you test your application with pytest"),
    _doc("advanced/events.md", "lifespan events run code at startup and shutdown"),
    _doc("tutorial/body.md", "request body declared with Pydantic models"),
]


class FakeVector(BaseRetriever):
    """Recuperador vectorial de mentira: devuelve una lista fija o falla."""

    docs: list[Document] = []
    falla: bool = False

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        if self.falla:
            raise ConnectionError("Pinecone caído")
        return self.docs


def _rag(vector_docs=None, falla=False, weights=(0.5, 0.5), k=3) -> RAGSystem:
    return RAGSystem(namespace="test", k=k, weights=weights, docs=CORPUS,
                     vector=FakeVector(docs=vector_docs or [], falla=falla))


def _sources(docs: list[Document]) -> list[str]:
    return [d.metadata["source"] for d in docs]


class TestPreprocesarBM25(unittest.TestCase):
    def test_minusculas_sin_stopwords_e_identificadores_enteros(self):
        tokens = preprocesar_bm25("How do I use the OAuth2PasswordBearer and response_model?")
        self.assertEqual(tokens, ["oauth2passwordbearer", "response_model"])


class TestPineconeRetriever(unittest.TestCase):
    def test_convierte_matches_en_documents(self):
        consultas = []

        class FakeIndex:
            def query(self, **kwargs):
                consultas.append(kwargs)
                return SimpleNamespace(matches=[SimpleNamespace(
                    id="abc", score=0.91, metadata={"text": "contenido", "source": "tutorial/body.md"})])

        class FakeEmb(Embeddings):
            def embed_documents(self, texts):
                return [[0.0] for _ in texts]

            def embed_query(self, text):
                return [0.1, 0.2]

        r = PineconeRetriever(index=FakeIndex(), embeddings=FakeEmb(), namespace="ns", k=7)
        [doc] = r.invoke("pregunta")
        self.assertEqual((doc.id, doc.page_content), ("abc", "contenido"))
        self.assertEqual(doc.metadata, {"source": "tutorial/body.md", "score": 0.91})  # "text" no se duplica
        self.assertEqual((consultas[0]["namespace"], consultas[0]["top_k"]), ("ns", 7))
        self.assertTrue(consultas[0]["include_metadata"])


class TestRetrieve(unittest.TestCase):
    def test_bm25_encuentra_el_termino_exacto(self):
        docs = asyncio.run(_rag().retrieve("What is OAuth2PasswordBearer?", "bm25"))
        self.assertEqual(_sources(docs)[0], "tutorial/security/first-steps.md")

    def test_vector_usa_el_recuperador_inyectado(self):
        docs = asyncio.run(_rag(vector_docs=[CORPUS[4]]).retrieve("server boots", "vector"))
        self.assertEqual(_sources(docs), ["advanced/events.md"])

    def test_vector_falla_con_retrieval_error(self):
        with self.assertRaises(RetrievalError):
            asyncio.run(_rag(falla=True).retrieve("x", "vector"))

    def test_hybrid_degrada_a_bm25_si_pinecone_falla(self):
        rag = _rag(falla=True)
        docs = asyncio.run(rag.retrieve("OAuth2PasswordBearer tokenUrl", "hybrid"))
        self.assertTrue(rag.degradado)
        self.assertEqual(_sources(docs)[0], "tutorial/security/first-steps.md")

    def test_hybrid_combina_sin_duplicados_y_corta_en_k(self):
        rag = _rag(vector_docs=[CORPUS[0], CORPUS[4], CORPUS[5]], k=3)
        docs = asyncio.run(rag.retrieve("OAuth2PasswordBearer tokenUrl", "hybrid"))
        self.assertEqual(len(docs), 3)
        self.assertEqual(len(set(_sources(docs))), 3)
        # Está primero en las dos listas: la RRF lo pone arriba.
        self.assertEqual(_sources(docs)[0], "tutorial/security/first-steps.md")
        self.assertFalse(rag.degradado)

    def test_modo_desconocido(self):
        with self.assertRaises(ValueError):
            asyncio.run(_rag().retrieve("x", "otro"))


class TestFusion(unittest.TestCase):
    BM25 = [CORPUS[0], CORPUS[1], CORPUS[2]]
    VECTOR = [CORPUS[3], CORPUS[4], CORPUS[1]]

    def test_peso_extremo_respeta_cada_ranking(self):
        rag = _rag(k=3)
        self.assertEqual(_sources(rag.fusionar(self.BM25, self.VECTOR, (1.0, 0.0)))[0], "tutorial/security/first-steps.md")
        self.assertEqual(_sources(rag.fusionar(self.BM25, self.VECTOR, (0.0, 1.0)))[0], "tutorial/testing.md")

    def test_documento_en_ambas_listas_sube_con_pesos_parejos(self):
        # background-tasks es 2.º en BM25 y 3.º en vector: suma de las dos listas.
        fusion = _rag(k=3).fusionar(self.BM25, self.VECTOR, (0.5, 0.5))
        self.assertEqual(_sources(fusion)[0], "tutorial/background-tasks.md")

    def test_fusionar_equivale_al_ensemble(self):
        # fusionar (usado por el barrido de pesos) y retrieve("hybrid") dan lo mismo.
        for pesos in ((0.3, 0.7), (0.5, 0.5), (0.8, 0.2)):
            rag = _rag(vector_docs=self.VECTOR, weights=pesos, k=3)
            hybrid = asyncio.run(rag.retrieve("OAuth2PasswordBearer tokenUrl BackgroundTasks", "hybrid"))
            bm25_docs, vector_docs = asyncio.run(rag.recuperar_listas("OAuth2PasswordBearer tokenUrl BackgroundTasks"))
            self.assertEqual(_sources(rag.fusionar(bm25_docs, vector_docs, pesos)), _sources(hybrid), pesos)


class TestValidarFuentes(unittest.TestCase):
    def setUp(self):
        self.rag = _rag()
        self.recuperados = [CORPUS[0], CORPUS[2]]

    def test_descarta_fuentes_no_recuperadas_y_completa_url(self):
        respuesta = RAGAnswer(respuesta="Usa tokenUrl.", encontrado=True, fuentes=[
            Fuente(source="tutorial/security/first-steps.md", url="inventada", section="x"),
            Fuente(source="tutorial/inventado.md", url="y", section="z"),
        ])
        validada = self.rag._validar_fuentes(respuesta, self.recuperados)
        self.assertEqual([f.source for f in validada.fuentes], ["tutorial/security/first-steps.md"])
        self.assertEqual(validada.fuentes[0].url, CORPUS[0].metadata["url"])  # de nuestros metadatos

    def test_sin_fuentes_validas_responde_no_lo_se(self):
        respuesta = RAGAnswer(respuesta="Algo", encontrado=True,
                              fuentes=[Fuente(source="tutorial/inventado.md", url="y", section="z")])
        self.assertEqual(self.rag._validar_fuentes(respuesta, self.recuperados).respuesta, NO_LO_SE)


class TestAnswer(unittest.TestCase):
    def test_error_del_llm_no_rompe(self):
        rag = _rag()

        def falla(_):
            raise RuntimeError("API caída")

        rag._llm = RunnableLambda(falla)
        respuesta = asyncio.run(rag.answer("OAuth2PasswordBearer", "bm25"))
        self.assertFalse(respuesta.encontrado)
        self.assertIn("error técnico", respuesta.respuesta)


if __name__ == "__main__":
    unittest.main()
