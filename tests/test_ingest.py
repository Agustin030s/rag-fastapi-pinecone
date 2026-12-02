"""Tests de la ingesta (sin API keys ni red): python -m unittest

Pinecone y las embeddings se reemplazan por dobles en memoria (FakeIndex,
FakeEmbeddings) que imitan solo la parte del SDK que usa src/ingest.py.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import ingest
from src.ingest import (
    chunk_id,
    con_reintentos,
    crear_chunks,
    hash_contenido,
    limpiar_markdown,
    planificar_sync,
    sincronizar,
    subir_chunks,
)

# Texto suficiente para superar MIN_CHUNK_TOKENS (50) en cada sección.
PARRAFO = ("FastAPI declares dependencies with Depends and resolves them for every request, "
           "caching the result inside the same request so sub-dependencies run once. ") * 4

DOC_DEPENDENCIAS = f"""# Dependencies {{ #dependencies }}

{PARRAFO}

{{* ../../docs_src/dependencies/tutorial001.py hl[3] *}}

## Classes as dependencies

/// tip | Use classes when you need state

{PARRAFO}

///
"""

DOC_CORS = f"""# CORS

<!-- comentario interno -->
<img src="/img/cors.png">

{PARRAFO.replace("dependencies", "origins")}
"""


def _escribir_docs(base: Path, archivos: dict[str, str]) -> None:
    for ruta, texto in archivos.items():
        destino = base / ruta
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="utf-8")


# ---------------------------------------------------------------------------
# Dobles de prueba
# ---------------------------------------------------------------------------
class FakeEmbeddings:
    def __init__(self):
        self.textos_embebidos: list[str] = []

    def embed_documents(self, textos: list[str]) -> list[list[float]]:
        self.textos_embebidos.extend(textos)
        return [[float(len(t)), 1.0] for t in textos]


class FakeIndex:
    """Namespace en memoria con la API de pinecone v10 que usa la ingesta."""

    def __init__(self, page_size: int = 2):
        self.vectores: dict[str, dict] = {}  # id -> {"values", "metadata"}
        self.page_size = page_size
        self.upserts = 0
        self.fallar_upsert = 0  # cantidad de upserts que fallan antes de funcionar

    def upsert(self, vectors, namespace):
        self.upserts += 1
        if self.fallar_upsert:
            self.fallar_upsert -= 1
            raise ValueError("400 bad request")  # no reintentable
        for v in vectors:
            self.vectores[v["id"]] = {"values": v["values"], "metadata": v["metadata"]}

    def list(self, namespace):
        # Paginado, como el SDK: un iterador de páginas con .vectors[].id
        ids = sorted(self.vectores)
        for i in range(0, len(ids), self.page_size):
            yield SimpleNamespace(vectors=[SimpleNamespace(id=x) for x in ids[i:i + self.page_size]])

    def fetch(self, ids, namespace):
        return SimpleNamespace(vectors={
            i: SimpleNamespace(id=i, values=self.vectores[i]["values"], metadata=self.vectores[i]["metadata"])
            for i in ids if i in self.vectores
        })

    def delete(self, ids, namespace):
        for i in ids:
            self.vectores.pop(i, None)


class ErrorHTTP(Exception):
    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


# ---------------------------------------------------------------------------
# Limpieza y chunking
# ---------------------------------------------------------------------------
class TestLimpieza(unittest.TestCase):
    def test_quita_includes_anclas_comentarios_y_html(self):
        limpio = limpiar_markdown(DOC_DEPENDENCIAS + DOC_CORS)
        for resto in ("{*", "docs_src", "{ #dependencies }", "<!--", "<img"):
            self.assertNotIn(resto, limpio)

    def test_conserva_titulo_de_admonition_y_quita_marcas(self):
        limpio = limpiar_markdown("/// tip | Use classes\n\nTexto\n\n///")
        self.assertIn("Use classes", limpio)
        self.assertNotIn("///", limpio)

    def test_descarta_titulo_de_pestana(self):
        limpio = limpiar_markdown("//// tab | Python 3.10+\n\ncodigo\n\n////")
        self.assertNotIn("Python 3.10+", limpio)
        self.assertIn("codigo", limpio)


class TestCrearChunks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self.tmp.name)
        _escribir_docs(self.docs, {"tutorial/dependencies/index.md": DOC_DEPENDENCIAS, "tutorial/cors.md": DOC_CORS})

    def tearDown(self):
        self.tmp.cleanup()

    def test_metadatos_url_y_seccion(self):
        chunks, archivos = crear_chunks(self.docs)
        self.assertEqual(archivos, 2)
        por_source = {c.metadata.source: c for c in chunks}
        dep = por_source["tutorial/dependencies/index.md"]
        self.assertEqual(dep.metadata.url, "https://fastapi.tiangolo.com/tutorial/dependencies/")
        self.assertTrue(dep.text.startswith(dep.metadata.section))  # la sección va como prefijo
        self.assertEqual(dep.id, chunk_id(dep.metadata.source, dep.metadata.chunk_index))
        self.assertTrue(all(c.metadata.token_count >= 50 for c in chunks))

    def test_ids_y_hash_estables_entre_corridas(self):
        # La fecha de ingesta cambia en cada corrida; el ID y el hash no.
        primera, _ = crear_chunks(self.docs)
        segunda, _ = crear_chunks(self.docs)
        self.assertEqual([c.id for c in primera], [c.id for c in segunda])
        self.assertEqual([c.metadata.content_hash for c in primera], [c.metadata.content_hash for c in segunda])

    def test_hash_cambia_si_cambia_el_texto(self):
        chunks, _ = crear_chunks(self.docs)
        meta = chunks[0].metadata.model_copy(update={"text": chunks[0].text + " extra"})
        self.assertNotEqual(hash_contenido(meta), chunks[0].metadata.content_hash)

    def test_hash_ignora_la_fecha(self):
        chunks, _ = crear_chunks(self.docs)
        meta = chunks[0].metadata.model_copy(update={"ingested_at": "2000-01-01T00:00:00+00:00", "ingested_ts": 0.0})
        self.assertEqual(hash_contenido(meta), chunks[0].metadata.content_hash)


# ---------------------------------------------------------------------------
# Reintentos y subida por lotes
# ---------------------------------------------------------------------------
@mock.patch("src.ingest.time.sleep", lambda _s: None)  # sin esperas reales del backoff
class TestReintentos(unittest.TestCase):
    def test_reintenta_429_y_luego_funciona(self):
        llamadas = []

        def fn():
            llamadas.append(1)
            if len(llamadas) < 3:
                raise ErrorHTTP(429)
            return "ok"

        self.assertEqual(con_reintentos(fn, "prueba"), "ok")
        self.assertEqual(len(llamadas), 3)

    def test_no_reintenta_401(self):
        llamadas = []

        def fn():
            llamadas.append(1)
            raise ErrorHTTP(401)

        with self.assertRaises(ErrorHTTP):
            con_reintentos(fn, "prueba")
        self.assertEqual(len(llamadas), 1)


class _ConDocsTemporales(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self.tmp.name) / "docs"
        _escribir_docs(self.docs, {"tutorial/dependencies/index.md": DOC_DEPENDENCIAS, "tutorial/cors.md": DOC_CORS})
        # failed_batches.json va a la carpeta temporal, no a artifacts/.
        self.fallidos_path = Path(self.tmp.name) / "failed_batches.json"
        parche = mock.patch.object(ingest, "FAILED_BATCHES_PATH", self.fallidos_path)
        parche.start()
        self.addCleanup(parche.stop)

    def tearDown(self):
        self.tmp.cleanup()


class TestSubirChunks(_ConDocsTemporales):
    def test_sube_por_lotes(self):
        chunks, _ = crear_chunks(self.docs)
        index, emb = FakeIndex(), FakeEmbeddings()
        with mock.patch.object(ingest, "BATCH_SIZE", 1):
            subidos, fallidos = subir_chunks(index, chunks, emb, "ns")
        self.assertEqual((subidos, fallidos), (len(chunks), []))
        self.assertEqual(index.upserts, len(chunks))
        self.assertFalse(self.fallidos_path.exists())

    def test_lote_fallido_no_frena_a_los_demas_y_queda_registrado(self):
        chunks, _ = crear_chunks(self.docs)
        index, emb = FakeIndex(), FakeEmbeddings()
        index.fallar_upsert = 1
        with mock.patch.object(ingest, "BATCH_SIZE", 1):
            subidos, fallidos = subir_chunks(index, chunks, emb, "ns")
        self.assertEqual(subidos, len(chunks) - 1)
        self.assertEqual(fallidos, [chunks[0].id])
        self.assertTrue(self.fallidos_path.exists())

    def test_reutiliza_vectores_previos_sin_embeber(self):
        chunks, _ = crear_chunks(self.docs)
        index, emb = FakeIndex(), FakeEmbeddings()
        previos = {c.id: [9.0, 9.0] for c in chunks}
        subir_chunks(index, chunks, emb, "ns", previos)
        self.assertEqual(emb.textos_embebidos, [])
        self.assertEqual(index.vectores[chunks[0].id]["values"], [9.0, 9.0])


# ---------------------------------------------------------------------------
# Sincronización incremental
# ---------------------------------------------------------------------------
class TestPlanificarSync(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        docs = Path(tmp.name)
        _escribir_docs(docs, {"tutorial/dependencies/index.md": DOC_DEPENDENCIAS, "tutorial/cors.md": DOC_CORS})
        self.chunks, _ = crear_chunks(docs)

    def _guardados(self):
        return {c.id: c.metadata.model_dump() for c in self.chunks}

    def test_todo_nuevo_con_namespace_vacio(self):
        plan = planificar_sync(self.chunks, {})
        self.assertEqual(len(plan.nuevos), len(self.chunks))
        self.assertEqual(plan.a_borrar, [])

    def test_sin_cambios(self):
        plan = planificar_sync(self.chunks, self._guardados())
        self.assertEqual(len(plan.sin_cambios), len(self.chunks))
        self.assertEqual(plan.a_subir, [])

    def test_texto_modificado_se_reembebe(self):
        guardados = self._guardados()
        primero = self.chunks[0].id
        guardados[primero] = {**guardados[primero], "text": "version vieja", "content_hash": "viejo"}
        plan = planificar_sync(self.chunks, guardados)
        self.assertEqual([c.id for c in plan.modificados], [primero])

    def test_mismo_texto_sin_hash_reutiliza_el_vector(self):
        # Vectores subidos antes de que existiera content_hash: no se re-embeben.
        guardados = {i: {k: v for k, v in m.items() if k != "content_hash"} for i, m in self._guardados().items()}
        plan = planificar_sync(self.chunks, guardados)
        self.assertEqual(len(plan.solo_metadatos), len(self.chunks))
        self.assertEqual(plan.nuevos + plan.modificados, [])

    def test_ids_huerfanos_se_borran(self):
        guardados = {**self._guardados(), "id-viejo": {"text": "x", "content_hash": "y"}}
        plan = planificar_sync(self.chunks, guardados)
        self.assertEqual(plan.a_borrar, ["id-viejo"])


class TestSincronizar(_ConDocsTemporales):
    def _sync(self, index, emb):
        chunks, _ = crear_chunks(self.docs)
        return chunks, sincronizar(index, chunks, "ns", lambda: emb)

    def test_segunda_corrida_no_embebe_nada(self):
        index = FakeIndex()
        chunks, r1 = self._sync(index, FakeEmbeddings())
        self.assertEqual(r1.embebidos, len(chunks))

        emb = FakeEmbeddings()
        _, r2 = self._sync(index, emb)
        self.assertEqual(len(r2.plan.sin_cambios), len(chunks))
        self.assertEqual((r2.embebidos, r2.borrados, emb.textos_embebidos), (0, 0, []))

    def test_sin_cambios_de_texto_no_crea_embeddings(self):
        # Ni siquiera se instancia el cliente: no hace falta la key del proveedor.
        index = FakeIndex()
        self._sync(index, FakeEmbeddings())

        def no_deberia_llamarse():
            raise AssertionError("no debería crear embeddings")

        chunks, _ = crear_chunks(self.docs)
        sincronizar(index, chunks, "ns", no_deberia_llamarse)

    def test_archivo_modificado_y_archivo_borrado(self):
        index = FakeIndex()
        self._sync(index, FakeEmbeddings())
        cors_ids = {i for i, v in index.vectores.items() if v["metadata"]["source"] == "tutorial/cors.md"}

        (self.docs / "tutorial/cors.md").unlink()
        destino = self.docs / "tutorial/dependencies/index.md"
        destino.write_text(destino.read_text(encoding="utf-8").replace("Depends", "Depends()"), encoding="utf-8")

        emb = FakeEmbeddings()
        chunks, r = self._sync(index, emb)
        self.assertEqual(set(r.plan.a_borrar), cors_ids)
        self.assertGreater(len(r.plan.modificados), 0)
        self.assertEqual(len(emb.textos_embebidos), len(r.plan.modificados))  # solo lo que cambió
        self.assertEqual(set(index.vectores), {c.id for c in chunks})  # el namespace refleja el corpus
        self.assertTrue(all("Depends()" in v["metadata"]["text"] for v in index.vectores.values()
                            if "Depends" in v["metadata"]["text"]))


if __name__ == "__main__":
    unittest.main()
