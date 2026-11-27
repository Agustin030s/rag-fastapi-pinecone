"""Descarga la documentación oficial de FastAPI (solo tutorial/ y advanced/).

Uso:
    python scripts/download_docs.py          # descarga si data/fastapi_docs/ está vacía
    python scripts/download_docs.py --force  # borra lo descargado y vuelve a bajar

Por qué git y no scraping: el repositorio tiene los .md fuente, y un tag de
release fija exactamente qué versión de la doc usamos (reproducible).
"""

import argparse
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("download_docs")

REPO_URL = "https://github.com/fastapi/fastapi"
DOCS_PATH = "docs/en/docs"
CARPETAS = ("tutorial", "advanced")

RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "data" / "fastapi_docs"
SOURCE_MD = RAIZ / "data" / "SOURCE.md"


def _git(*args: str, cwd: Path | None = None) -> str:
    resultado = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return resultado.stdout.strip()


def ultimo_tag_estable() -> str:
    """Devuelve el tag X.Y.Z más alto (sin rc, beta, etc.)."""
    salida = _git("ls-remote", "--tags", REPO_URL)
    tags = set()
    for linea in salida.splitlines():
        ref = linea.split("refs/tags/")[-1].removesuffix("^{}")
        if re.fullmatch(r"\d+\.\d+\.\d+", ref):
            tags.add(ref)
    if not tags:
        raise RuntimeError("No se encontraron tags de release estables en el repositorio.")
    # Ordenamos numéricamente: como texto, "0.99.0" quedaría después de "0.165.0".
    return max(tags, key=lambda t: tuple(int(p) for p in t.split(".")))


def _borrar_solo_lectura(func, path, _exc):
    # En Windows, los archivos de .git son de solo lectura y rmtree falla sin esto.
    os.chmod(path, stat.S_IWRITE)
    func(path)


def descargar(force: bool = False) -> None:
    if DESTINO.exists() and any(DESTINO.rglob("*.md")):
        if not force:
            total = len(list(DESTINO.rglob("*.md")))
            logger.info("data/fastapi_docs/ ya tiene %d archivos .md; no se descarga (usa --force).", total)
            return
        logger.info("--force: borrando %s", DESTINO)
        shutil.rmtree(DESTINO)

    tag = ultimo_tag_estable()
    logger.info("Último release estable: %s", tag)

    tmp = Path(tempfile.mkdtemp(prefix="fastapi_clone_"))
    try:
        # --depth 1: solo el último commit. --filter=blob:none + --sparse: no baja
        # los archivos hasta que el sparse-checkout dice cuáles queremos.
        _git("clone", "--depth", "1", "--branch", tag, "--filter=blob:none", "--sparse", REPO_URL, str(tmp))
        _git("sparse-checkout", "set", DOCS_PATH, cwd=tmp)
        commit = _git("rev-parse", "HEAD", cwd=tmp)
        logger.info("Commit: %s", commit)
        # El sparse-checkout siempre incluye los archivos de la raíz: copiamos la
        # licencia tal cual, en lugar de escribirla a mano.
        licencia = (tmp / "LICENSE").read_text(encoding="utf-8").strip()

        for carpeta in CARPETAS:
            origen = tmp / DOCS_PATH / carpeta
            shutil.copytree(origen, DESTINO / carpeta, ignore=shutil.ignore_patterns("*.png", "*.svg", "*.jpg"))
    finally:
        shutil.rmtree(tmp, onexc=_borrar_solo_lectura)

    total = len(list(DESTINO.rglob("*.md")))
    escribir_source(tag, commit, total, licencia)
    logger.info("Descargados %d archivos .md en %s", total, DESTINO.relative_to(RAIZ))


def escribir_source(tag: str, commit: str, total: int, licencia: str) -> None:
    fecha = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    SOURCE_MD.write_text(
        f"""# Origen del dataset

| Campo | Valor |
|---|---|
| Repositorio | {REPO_URL} |
| Ruta | `{DOCS_PATH}/` (solo `tutorial/` y `advanced/`) |
| Tag de release | `{tag}` |
| Commit | `{commit}` |
| Fecha de descarga | {fecha} |
| Archivos .md | {total} |

Generado por `scripts/download_docs.py`.

## Licencia

La documentación de FastAPI © Sebastián Ramírez se distribuye bajo la licencia MIT
(copia del archivo `LICENSE` del repositorio en ese commit):

```
{licencia}
```
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Descarga la doc oficial de FastAPI.")
    parser.add_argument("--force", action="store_true", help="vuelve a descargar aunque ya existan archivos")
    descargar(force=parser.parse_args().force)
