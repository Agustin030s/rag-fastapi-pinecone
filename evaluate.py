"""Evalúa la recuperación con el golden set: modos vector, bm25 e hybrid.

Uso:
    python evaluate.py                # los 3 modos (requiere Pinecone + embeddings)
    python evaluate.py --mode bm25    # sin API keys (después de: python -m src.ingest --dry-run)
    python evaluate.py --judge        # además, Precision@k según un juez LLM (Claude Haiku)
    python evaluate.py --bm25-weight 0.3   # hybrid con pesos 0.3 BM25 / 0.7 vectorial
    python evaluate.py --sweep-weights     # compara pesos del ensemble -> eval/weights_sweep_fetch<N>.json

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

from src.config import GOLDEN_SET_PATH, RESULTS_PATH, ROOT, settings, setup_logging
from src.metrics import mrr, precision_at_k, precision_from_flags, recall_at_k, recall_at_k_clasico
from src.rag_system import RAGSystem, RetrievalError
from src.schemas import GoldenItem, JudgeVerdict

logger = logging.getLogger("evaluate")

MODOS = ("vector", "bm25", "hybrid")
METRICAS = ("recall", "recall_clasico", "precision_golden", "precision_juez", "mrr")
METRICAS_SWEEP = ("recall", "recall_clasico", "precision_golden", "mrr")
SWEEP_DIR = ROOT / "eval"
# Peso de BM25 en el barrido; el vectorial es 1 - peso. 0.0 = solo el ranking
# vectorial, 1.0 = solo el de BM25.
PESOS_SWEEP = tuple(round(x / 10, 1) for x in range(11))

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


def calcular_fila(item: GoldenItem, docs: list[Document], k: int) -> dict:
    sources = [d.metadata["source"] for d in docs]
    return {
        "id": item.id, "tipo": item.tipo, "pregunta": item.pregunta,
        "documentos_relevantes": item.documentos_relevantes,
        "top_k": [{"source": d.metadata["source"], "section": d.metadata["section"]} for d in docs],
        "recall": recall_at_k(sources, item.documentos_relevantes, k),
        "recall_clasico": recall_at_k_clasico(sources, item.documentos_relevantes, k),
        "precision_golden": precision_at_k(sources, item.documentos_relevantes, k),
        "mrr": mrr(sources, item.documentos_relevantes, k),
    }


async def evaluar_modo(rag: RAGSystem, golden: list[GoldenItem], modo: str, k: int, juez: Juez | None) -> list[dict]:
    filas = []
    for item in golden:
        docs = await rag.retrieve(item.pregunta, modo)  # RetrievalError se maneja afuera
        fila = calcular_fila(item, docs, k)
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


# ---------------------------------------------------------------------------
# Barrido de pesos del ensemble
# ---------------------------------------------------------------------------
async def barrer_pesos(rag: RAGSystem, golden: list[GoldenItem], k: int) -> dict[float, list[dict]]:
    """Recupera UNA vez por pregunta con BM25 y con Pinecone, y fusiona esas
    mismas listas con cada peso (la misma RRF del EnsembleRetriever). Así
    todos los pesos compiten sobre los mismos candidatos y el barrido cuesta
    10 embeddings de consulta, no 10 x 11. Cada lista trae rag.fetch_k
    candidatos; la lista fusionada se corta en k."""
    listas = []
    for item in golden:
        listas.append((item, *await rag.recuperar_listas(item.pregunta)))
    return {
        w: [calcular_fila(item, rag.fusionar(b, v, (w, round(1 - w, 4))), k) for item, b, v in listas]
        for w in PESOS_SWEEP
    }


def _por_tipo(filas: list[dict], tipo: str, metrica: str) -> float | None:
    return _promedio([f for f in filas if f["tipo"] == tipo], metrica)


def imprimir_barrido(barrido: dict[float, list[dict]], k: int, fetch_k: int) -> None:
    tipos = sorted({f["tipo"] for filas in barrido.values() for f in filas})
    print(f"\n{'=' * 104}\nBARRIDO DE PESOS DEL ENSEMBLE (k={k}, fetch_k={fetch_k}; BM25/vec = peso de cada ranking en la RRF)\n{'=' * 104}")
    encabezados = (f"Recall@{k}", "Recall clás.", f"P@{k} golden", "MRR")
    print(f"{'BM25/vec':<10}" + "".join(f"{h:>13}" for h in encabezados) + "".join(f"{t + ' R/MRR':>22}" for t in tipos))
    for w, filas in barrido.items():
        metricas = "".join(f"{_fmt(_promedio(filas, m)):>13}" for m in METRICAS_SWEEP)
        por_tipo = "".join(
            f"{_fmt(_por_tipo(filas, t, 'recall')) + ' / ' + _fmt(_por_tipo(filas, t, 'mrr')):>22}" for t in tipos
        )
        print(f"{f'{w:.1f}/{1 - w:.1f}':<10}{metricas}{por_tipo}")


async def main_barrido(rag: RAGSystem, golden: list[GoldenItem], k: int) -> int:
    try:
        barrido = await barrer_pesos(rag, golden, k)
    except RetrievalError as e:
        logger.error("El barrido necesita Pinecone: %s", e)
        return 1
    imprimir_barrido(barrido, k, rag.fetch_k)
    tipos = sorted({f["tipo"] for f in next(iter(barrido.values()))})
    salida = {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "k": k, "fetch_k": rag.fetch_k, "index_name": settings.index_name, "namespace": rag.namespace,
            "embedding_provider": settings.embedding_provider,
            "nota": "Clave = peso de BM25; el vectorial es 1 - peso. Misma RRF (c=60) que EnsembleRetriever.",
        },
        "resumen": {f"{w:.1f}": {m: _promedio(filas, m) for m in METRICAS_SWEEP} for w, filas in barrido.items()},
        "resumen_por_tipo": {
            f"{w:.1f}": {t: {m: _por_tipo(filas, t, m) for m in ("recall", "mrr")} for t in tipos}
            for w, filas in barrido.items()
        },
        "preguntas": {f"{w:.1f}": filas for w, filas in barrido.items()},
    }
    ruta = SWEEP_DIR / f"weights_sweep_fetch{rag.fetch_k}.json"
    ruta.write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Barrido guardado en eval/%s", ruta.name)
    return 0


async def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluación de la recuperación con el golden set.")
    parser.add_argument("--mode", choices=["all", *MODOS], default="all")
    parser.add_argument("--judge", action="store_true", help="Precision@k adicional con un juez LLM")
    parser.add_argument("-k", type=int, default=settings.top_k)
    parser.add_argument("--bm25-weight", type=float, default=None,
                        help="peso de BM25 en hybrid, de 0 a 1 (el vectorial es 1 - peso); por defecto BM25_WEIGHT")
    parser.add_argument("--fetch-k", type=int, default=None,
                        help="candidatos por recuperador antes de fusionar (por defecto FETCH_K o k)")
    parser.add_argument("--sweep-weights", action="store_true",
                        help="compara pesos de 0.0 a 1.0 y guarda eval/weights_sweep_fetch<N>.json (no toca results.json)")
    args = parser.parse_args()
    if args.bm25_weight is not None and not 0 <= args.bm25_weight <= 1:
        parser.error("--bm25-weight debe estar entre 0 y 1")
    pesos = (args.bm25_weight, round(1 - args.bm25_weight, 4)) if args.bm25_weight is not None else None

    golden = [GoldenItem(**x) for x in json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))]
    try:
        rag = RAGSystem(k=args.k, weights=pesos, fetch_k=args.fetch_k)
        juez = Juez() if args.judge and not args.sweep_weights else None
    except Exception as e:  # noqa: BLE001 - ej. falta corpus.jsonl o la key del juez
        logger.error("%s: %s", type(e).__name__, e)
        return 1

    if args.sweep_weights:
        return await main_barrido(rag, golden, args.k)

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
            "k": args.k, "fetch_k": rag.fetch_k, "index_name": settings.index_name, "namespace": settings.namespace,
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
