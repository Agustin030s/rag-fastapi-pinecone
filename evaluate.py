"""Evalúa la recuperación con el golden set: modos vector, bm25 e hybrid.

Uso:
    python evaluate.py                # los 3 modos (requiere Pinecone + embeddings)
    python evaluate.py --mode bm25    # sin API keys (después de: python -m src.ingest --dry-run)
    python evaluate.py --judge        # además, Precision@k según un juez LLM (Claude Haiku)

Métricas a nivel documento (ver src/metrics.py): Recall@k (hit), Recall@k
clásico, Precision@k y MRR. Todo se guarda en eval/results.json.
"""

import argparse
import asyncio
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime, timezone

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.config import GOLDEN_SET_PATH, RESULTS_PATH, settings, setup_logging
from src.metrics import mrr, precision_at_k, precision_from_flags, recall_at_k, recall_at_k_clasico
from src.rag_system import RAGSystem, RetrievalError
from src.schemas import GoldenItem, JudgeVerdict

logger = logging.getLogger("evaluate")

MODOS = ("vector", "bm25", "hybrid")
METRICAS = ("recall", "recall_clasico", "precision_golden", "precision_juez", "mrr")

JUDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Evalúas un sistema de búsqueda sobre la documentación de FastAPI. Decide si el "
     "fragmento contiene información que ayuda a responder la pregunta (aunque no la "
     "responda completa). Sé estricto: mencionar el mismo tema no alcanza."),
    ("human", "Pregunta: {pregunta}\n\nFragmento ({source} | {section}):\n{texto}"),
])


class Juez:
    """Juez LLM opcional. Detecta chunks útiles de páginas que no estaban en el
    golden set (la Precision "golden" los cuenta como errores)."""

    def __init__(self, concurrencia: int = 5):
        from src.providers import get_llm

        self.cadena = JUDGE_PROMPT | get_llm("judge").with_structured_output(JudgeVerdict, method="json_schema")
        self.semaforo = asyncio.Semaphore(concurrencia)  # no saturar el rate limit
        self.cache: dict[tuple[str, str], JudgeVerdict] = {}  # el mismo chunk aparece en varios modos

    async def evaluar(self, item: GoldenItem, doc: Document) -> JudgeVerdict:
        clave = (item.id, doc.id or doc.page_content)
        if clave not in self.cache:
            async with self.semaforo:
                try:
                    self.cache[clave] = await self.cadena.ainvoke({
                        "pregunta": item.pregunta, "source": doc.metadata["source"],
                        "section": doc.metadata["section"], "texto": doc.page_content,
                    })
                except Exception as e:  # noqa: BLE001 - un fallo del juez no frena la evaluación
                    logger.error("El juez falló en %s (%s: %s).", item.id, type(e).__name__, e)
                    return JudgeVerdict(util=False, motivo=f"error del juez: {type(e).__name__}")
        return self.cache[clave]


async def evaluar_modo(rag: RAGSystem, golden: list[GoldenItem], modo: str, k: int, juez: Juez | None) -> list[dict]:
    filas = []
    for item in golden:
        docs = await rag.retrieve(item.pregunta, modo)  # RetrievalError se maneja afuera
        sources = [d.metadata["source"] for d in docs]
        fila = {
            "id": item.id, "tipo": item.tipo, "pregunta": item.pregunta,
            "documentos_relevantes": item.documentos_relevantes,
            "top_k": [{"source": d.metadata["source"], "section": d.metadata["section"]} for d in docs],
            "recall": recall_at_k(sources, item.documentos_relevantes, k),
            "recall_clasico": recall_at_k_clasico(sources, item.documentos_relevantes, k),
            "precision_golden": precision_at_k(sources, item.documentos_relevantes, k),
            "mrr": mrr(sources, item.documentos_relevantes, k),
        }
        if juez:
            veredictos = await asyncio.gather(*(juez.evaluar(item, d) for d in docs))
            fila["precision_juez"] = precision_from_flags([v.util for v in veredictos], k)
            fila["juez"] = [v.model_dump() for v in veredictos]
        filas.append(fila)
    return filas


def _promedio(filas: list[dict], metrica: str) -> float | None:
    valores = [f[metrica] for f in filas if metrica in f]
    return sum(valores) / len(valores) if valores else None


def _fmt(valor: float | None) -> str:
    return f"{valor:.2f}" if valor is not None else "  - "


def imprimir_reporte(resultados: dict[str, list[dict]], k: int) -> None:
    print(f"\n{'=' * 78}\nCOMPARACIÓN DE MODOS (k={k}, promedio de {len(next(iter(resultados.values())))} preguntas)\n{'=' * 78}")
    encabezados = ("Modo", f"Recall@{k}", f"Recall@{k} clás.", f"P@{k} golden", f"P@{k} juez", "MRR")
    print(f"{encabezados[0]:<8}" + "".join(f"{h:>16}" for h in encabezados[1:]))
    for modo, filas in resultados.items():
        print(f"{modo:<8}" + "".join(f"{_fmt(_promedio(filas, m)):>16}" for m in METRICAS))

    tipos = sorted({f["tipo"] for filas in resultados.values() for f in filas})
    print(f"\nDESGLOSE POR TIPO DE PREGUNTA (Recall@{k} / MRR)")
    print(f"{'Tipo':<16}" + "".join(f"{m:>16}" for m in resultados))
    for tipo in tipos:
        celdas = []
        for filas in resultados.values():
            del_tipo = [f for f in filas if f["tipo"] == tipo]
            celdas.append(f"{_fmt(_promedio(del_tipo, 'recall'))} / {_fmt(_promedio(del_tipo, 'mrr'))}")
        print(f"{tipo:<16}" + "".join(f"{c:>16}" for c in celdas))

    print(f"\nPREGUNTAS FALLIDAS (ningún documento relevante en el top-{k})")
    hubo = False
    for modo, filas in resultados.items():
        for f in filas:
            if f["recall"] == 0:
                hubo = True
                print(f"- [{modo}] {f['id']} ({f['tipo']}): {f['pregunta']}")
                print(f"    esperado: {', '.join(f['documentos_relevantes'])}")
                for i, t in enumerate(f["top_k"], start=1):
                    print(f"    {i}. {t['source']} | {t['section']}")
    if not hubo:
        print("Ninguna.")


async def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluación de la recuperación con el golden set.")
    parser.add_argument("--mode", choices=["all", *MODOS], default="all")
    parser.add_argument("--judge", action="store_true", help="Precision@k adicional con un juez LLM")
    parser.add_argument("-k", type=int, default=settings.top_k)
    args = parser.parse_args()

    golden = [GoldenItem(**x) for x in json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))]
    try:
        rag = RAGSystem(k=args.k)
        juez = Juez() if args.judge else None
    except Exception as e:  # noqa: BLE001 - ej. falta corpus.jsonl o la key del juez
        logger.error("%s: %s", type(e).__name__, e)
        return 1

    modos = MODOS if args.mode == "all" else (args.mode,)
    resultados: dict[str, list[dict]] = {}
    errores: dict[str, str] = {}
    for modo in modos:
        logger.info("Evaluando modo '%s'...", modo)
        try:
            resultados[modo] = await evaluar_modo(rag, golden, modo, args.k, juez)
        except RetrievalError as e:
            logger.error("Se omite el modo '%s': %s", modo, e)
            errores[modo] = str(e)
    if rag.degradado:
        logger.warning("ATENCIÓN: el modo hybrid se degradó a solo BM25 en alguna consulta (Pinecone falló).")
    if not resultados:
        logger.error("Ningún modo pudo evaluarse. Prueba con --mode bm25 (no necesita API keys).")
        return 1

    imprimir_reporte(resultados, args.k)

    salida = {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "k": args.k, "index_name": settings.index_name, "namespace": settings.namespace,
            "embedding_provider": settings.embedding_provider, "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap, "weights_bm25_vector": rag.weights,
            "juez": settings.judge_model if args.judge and settings.llm_provider == "anthropic"
            else (settings.openai_judge_model if args.judge else None),
            "hybrid_degradado_a_bm25": rag.degradado,
        },
        "resumen": {modo: {m: _promedio(filas, m) for m in METRICAS} for modo, filas in resultados.items()},
        "resumen_por_tipo": {
            modo: {t: {m: _promedio([f for f in filas if f["tipo"] == t], m) for m in METRICAS}
                   for t in sorted({f["tipo"] for f in filas})}
            for modo, filas in resultados.items()
        },
        "errores": errores,
        "preguntas": resultados,
    }
    RESULTS_PATH.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Resultados guardados en eval/%s", RESULTS_PATH.name)
    return 0


if __name__ == "__main__":
    setup_logging()
    sys.exit(asyncio.run(main()))
