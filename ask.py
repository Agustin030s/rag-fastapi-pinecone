"""CLI para consultar la documentación de FastAPI.

Uso:
    python ask.py "How do I declare a dependency?"
    python ask.py "What is OAuth2PasswordBearer?" --mode bm25 --show-chunks
"""

import argparse
import asyncio
import sys

from src.config import settings, setup_logging
from src.rag_system import RAGSystem


async def main() -> int:
    parser = argparse.ArgumentParser(description="Pregunta sobre la doc oficial de FastAPI.")
    parser.add_argument("pregunta")
    parser.add_argument("--mode", choices=["hybrid", "vector", "bm25"], default="hybrid")
    parser.add_argument("--show-chunks", action="store_true", help="muestra los chunks recuperados")
    args = parser.parse_args()

    try:
        rag = RAGSystem(k=settings.top_k)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1

    if args.show_chunks:
        docs = await rag.retrieve(args.pregunta, args.mode)
        print(f"\n=== {len(docs)} chunks recuperados (modo {args.mode}) ===")
        for i, d in enumerate(docs, start=1):
            print(f"\n[{i}] {d.metadata['source']} | {d.metadata['section']}")
            print("    " + d.page_content[:300].replace("\n", " ") + ("..." if len(d.page_content) > 300 else ""))

    respuesta = await rag.answer(args.pregunta, args.mode)
    print("\n=== Respuesta ===")
    print(respuesta.respuesta)
    if respuesta.fuentes:
        print("\n=== Fuentes ===")
        for f in respuesta.fuentes:
            print(f"- {f.section} ({f.source})\n  {f.url}")
    return 0


if __name__ == "__main__":
    setup_logging()
    sys.exit(asyncio.run(main()))
