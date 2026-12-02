# rag-fastapi-pinecone

Módulo de recuperación escalable en la nube para la **Pre-entrega 4**: un asistente que responde preguntas sobre la documentación oficial de FastAPI con **Pinecone Serverless**, un **recuperador híbrido (BM25 + vectorial)** combinado con Reciprocal Rank Fusion, respuestas con fuentes verificadas y un **script de evaluación** (Recall@5, Precision@5 y MRR).

## Escenario real

Un equipo de backend necesita un asistente interno que responda dudas sobre FastAPI. Por eso se eligió la **documentación oficial de FastAPI** (87 páginas de `tutorial/` y `advanced/`): es el material que el equipo consultaría de verdad.

Además, este dataset pone a prueba la búsqueda híbrida, porque las consultas reales mezclan dos tipos de preguntas:

- **Conceptuales** ("¿cómo valido el cuerpo de una petición?"): la búsqueda vectorial entiende el significado aunque las palabras no coincidan.
- **Términos exactos** (`OAuth2PasswordBearer`, `Depends`, `HTTPException`): un embedding puede confundir `OAuth2PasswordBearer` con `OAuth2PasswordRequestForm`, porque significan cosas parecidas. BM25 busca el token literal y no se confunde.

La documentación está en inglés, así que las preguntas del golden set también lo están, como las haría un desarrollador.

```
docs .md → limpieza → chunking (headers + 600 tokens) → embeddings → Pinecone (namespace)
                                                     └→ corpus.jsonl (BM25)
consulta → BM25 ────┐
                    ├→ EnsembleRetriever (RRF) → top-5 → Claude → respuesta con fuentes
consulta → Pinecone ┘
```

| Etapa | Dónde corre | Modelo por defecto | API key |
|---|---|---|---|
| Embeddings | API de OpenAI (o Voyage) | `text-embedding-3-small` (1536 dim) / `voyage-4` (1024 dim) | `OPENAI_API_KEY` / `VOYAGE_API_KEY` |
| Base vectorial | Pinecone Serverless (`aws`/`us-east-1`) | índice `rag-fastapi`, métrica coseno | `PINECONE_API_KEY` |
| BM25 | En memoria, desde `artifacts/corpus.jsonl` | `rank_bm25` | No |
| LLM que responde | API de Anthropic (o OpenAI) | `claude-sonnet-5-5` / `gpt-4o-mini` | `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` |
| Juez de la evaluación (opcional) | API de Anthropic (o OpenAI) | `claude-haiku-5-5` / `gpt-4o-mini` | ídem |

> **Anthropic no ofrece un modelo de embeddings** (su documentación recomienda Voyage AI). Por eso Claude genera las respuestas, pero los embeddings salen de OpenAI o de Voyage.

## Estructura

```
rag-fastapi-pinecone/
├── data/
│   ├── fastapi_docs/        # 87 .md de la doc oficial (tutorial/ y advanced/)
│   └── SOURCE.md            # origen, tag, commit, fecha y licencia MIT
├── artifacts/
│   └── corpus.jsonl         # 625 chunks para BM25 (lo genera la ingesta)
├── eval/
│   ├── golden_set.json      # 10 preguntas con sus documentos relevantes
│   ├── results.json         # lo genera evaluate.py
│   └── weights_sweep_fetch{5,10,20}.json  # barridos de pesos del ensemble
├── src/
│   ├── config.py            # settings desde el .env
│   ├── providers.py         # fábricas de embeddings y LLM (proveedor -> constructor)
│   ├── schemas.py           # modelos Pydantic
│   ├── setup_index.py       # crea o verifica el índice
│   ├── ingest.py            # limpieza, chunking, sincronización incremental, corpus.jsonl
│   ├── rag_system.py        # RAGSystem: BM25 + Pinecone + EnsembleRetriever + LLM
│   └── metrics.py           # Precision@k, Recall@k, MRR (funciones puras)
├── scripts/
│   └── download_docs.py     # descarga la doc desde GitHub (git sparse-checkout)
├── ask.py                   # CLI: python ask.py "pregunta"
├── evaluate.py              # compara los modos vector, bm25 e hybrid
├── tests/                   # 50 tests sin API keys (unittest)
│   ├── test_metrics.py      # métricas
│   ├── test_ingest.py       # limpieza, chunking, reintentos, lotes y sincronización
│   └── test_retriever.py    # BM25, PineconeRetriever, híbrido, pesos y fuentes
├── requirements.txt     # dependencias comentadas
├── .env.example
├── .gitignore
└── README.md
```

## Instalación

Requiere **Python 3.12** (también se probó con 3.13).

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Versiones verificadas: `pinecone` 10.3.0, `langchain` 1.5.2, `langchain-classic` 1.1.0, `langchain-community` 0.4.2, `langchain-anthropic` 1.7.13, `langchain-openai` 1.8.5, `langchain-voyageai` 0.4.1.

> **Sobre `langchain-pinecone`:** no se usa. Su última versión (0.2.13) exige `pinecone<8` y falla al importar con el SDK v10 (`ModuleNotFoundError: pinecone.data.features`). Por eso `rag_system.py` define `PineconeRetriever`, un retriever de LangChain de unas 20 líneas sobre el SDK v10 que hace lo mismo que `PineconeVectorStore(...).as_retriever(k=5)`.
>
> **Sobre `EnsembleRetriever`:** en LangChain 1.x ya no está en `langchain.retrievers`; se importa desde `langchain_classic.retrievers`. `BM25Retriever` sigue en `langchain_community.retrievers`.

## Variables de entorno

| Variable | Obligatoria | Descripción | Por defecto |
|---|---|---|---|
| `PINECONE_API_KEY` | Sí (salvo `--dry-run` y `--mode bm25`) | API key de Pinecone | — |
| `INDEX_NAME` | No | Nombre del índice | `rag-fastapi` |
| `EMBEDDING_PROVIDER` | No | `openai` o `voyage` | `openai` |
| `OPENAI_API_KEY` | Si usas OpenAI (embeddings o LLM) | API key de OpenAI | — |
| `VOYAGE_API_KEY` | Si `EMBEDDING_PROVIDER=voyage` | API key de Voyage AI | — |
| `LLM_PROVIDER` | No | `anthropic` u `openai` | `anthropic` |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic` | API key de Anthropic | — |
| `ANTHROPIC_MODEL` | No | Modelo que responde | `claude-sonnet-5-5` |
| `JUDGE_MODEL` | No | Modelo juez de la evaluación | `claude-haiku-5-5` |
| `OPENAI_MODEL` / `OPENAI_JUDGE_MODEL` | No | Modelos si `LLM_PROVIDER=openai` | `gpt-4o-mini` |
| `TOP_K` | No | Chunks que recibe el LLM | `5` |
| `BM25_WEIGHT` | No | Peso de BM25 en `hybrid`; el vectorial es `1 - BM25_WEIGHT` | `0.3` |
| `FETCH_K` | No | Candidatos que aporta cada recuperador antes de fusionar (`0` = `TOP_K`) | `0` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | No | Tamaño y solapamiento del chunk, en tokens | `600` / `80` |

## Cómo replicar el índice, paso a paso

1. **Crear la cuenta de Pinecone** en [app.pinecone.io](https://app.pinecone.io) (el plan gratuito alcanza) y copiar la API key desde *API Keys*.
2. **Completar el `.env`**: `PINECONE_API_KEY`, `OPENAI_API_KEY` (embeddings) y `ANTHROPIC_API_KEY` (respuestas).
3. **Descargar la documentación** (ya está incluida en el repo; este paso solo hace falta para actualizarla):
   ```bash
   python scripts/download_docs.py          # omite si data/fastapi_docs/ ya tiene archivos
   python scripts/download_docs.py --force  # vuelve a descargar el último release
   ```
   Hace un `git clone --depth 1 --sparse` del último tag estable de `fastapi/fastapi`, copia `tutorial/` y `advanced/`, borra el clon temporal y escribe `data/SOURCE.md` (tag `0.165.0`, commit `05e6df7e906c3decba377c37548019973f40bf15`).
4. **Crear el índice**:
   ```bash
   python -m src.setup_index
   ```
   Crea `rag-fastapi` en modo Serverless (`aws`, `us-east-1`, coseno) con la dimensión del proveedor activo y espera a que esté listo. Si el índice ya existe con otra dimensión, se detiene con un error que explica la causa y la solución.
5. **Ingestar**:
   ```bash
   python -m src.ingest            # sincroniza: la primera vez sube los 625 vectores
   python -m src.ingest --dry-run  # solo limpia, divide y escribe corpus.jsonl (sin APIs)
   python -m src.ingest --reindex  # borra el namespace y vuelve a embeber todo
   ```
   Sin flags, la ingesta es **incremental**: compara los chunks actuales con lo que hay en Pinecone y solo embebe lo nuevo o modificado, y borra los chunks que ya no existen (ver [Ingesta incremental](#ingesta-incremental)). Volver a correrla sin cambios no gasta embeddings. `--reindex` solo hace falta al cambiar `CHUNK_SIZE` o el modelo de embeddings. Al final muestra un resumen: archivos procesados, chunks, tokens promedio, el plan (nuevos, modificados, sin cambios, borrados, embebidos) y el conteo de `describe_index_stats()`.
6. **Verificar en el panel de Pinecone**: *Database → Indexes → rag-fastapi*. En la pestaña *Namespaces* debe aparecer `fastapi-docs-openai` con 625 registros; en *Browser* se puede abrir un vector y ver sus metadatos (`text`, `source`, `url`, `section`, `tags`...).

## Uso

### Preguntar (`ask.py`)

```bash
python ask.py "How do I declare a dependency?"
python ask.py "What is OAuth2PasswordBearer?" --mode bm25 --show-chunks
```

Imprime la respuesta y sus fuentes con URL. Con `--show-chunks` muestra antes los 5 chunks recuperados con su `source` y su sección. `--mode` acepta `hybrid` (por defecto), `vector` o `bm25`.

Si la información no está en los chunks recuperados, responde **"No lo sé"**. Si Pinecone falla en modo `hybrid`, el log avisa y la consulta sigue solo con BM25.

### Evaluar (`evaluate.py`)

```bash
python evaluate.py                # los 3 modos: vector, bm25 e hybrid
python evaluate.py --judge        # además, Precision@5 según el juez LLM
python evaluate.py --mode bm25    # SIN API keys (después de: python -m src.ingest --dry-run)
python evaluate.py --bm25-weight 0.5             # hybrid con otros pesos (0.5 BM25 / 0.5 vectorial)
python evaluate.py --sweep-weights               # barrido de pesos 0.0 a 1.0
python evaluate.py --sweep-weights --fetch-k 20  # ídem, con 20 candidatos por recuperador
```

Muestra una tabla comparativa de los 3 modos, un desglose por tipo de pregunta y las preguntas fallidas con el top-5 que se recuperó. Todo queda en `eval/results.json`: configuración, promedios, promedios por tipo y el detalle de cada pregunta.

`--sweep-weights` recupera **una sola vez** por pregunta con BM25 y con Pinecone, y fusiona esas mismas listas con cada peso usando la misma RRF de `EnsembleRetriever` (un test verifica que da lo mismo que el modo `hybrid`). Así los 11 pesos compiten sobre los mismos candidatos y el barrido cuesta 10 embeddings de consulta en vez de 110. El resultado va a `eval/weights_sweep_fetch<N>.json` y no pisa `results.json`.

### Tests (sin API keys)

```bash
python -m unittest
```

50 tests, sin red ni API keys. Pinecone, las embeddings y el LLM se reemplazan por dobles en memoria.

| Archivo | Qué cubre |
|---|---|
| `test_metrics.py` (16) | `recall_at_k`, `recall_at_k_clasico`, `precision_at_k` y `mrr`, con casos borde: sin relevantes, k mayor que la lista, duplicados y k inválido |
| `test_ingest.py` (20) | Limpieza de la sintaxis de FastAPI; chunking (URL, sección, mínimo de tokens); IDs y `content_hash` estables entre corridas; reintentos (429 sí, 401 no); lotes fallidos que no frenan a los demás; el plan de sincronización (nuevo, modificado, solo metadatos, sin cambios, huérfano) y una sincronización completa contra un índice falso: la segunda corrida no embebe nada, y al modificar un archivo y borrar otro solo se re-embebe lo que cambió |
| `test_retriever.py` (14) | Preprocesado de BM25; `PineconeRetriever` (convierte matches en `Document`, usa namespace y `top_k`); los tres modos; degradación a BM25 si Pinecone falla; fusión sin duplicados y cortada en k; efecto de los pesos; `fusionar` equivale al `EnsembleRetriever`; validación de fuentes; un error del LLM no rompe `answer` |

## Cómo cambiar de proveedor

Solo cambian variables del `.env`. Las fábricas de `src/providers.py` eligen el constructor.

**LLM: Anthropic ↔ OpenAI** (no requiere reindexar)

```env
LLM_PROVIDER=anthropic    # claude-sonnet-5-5 responde, claude-haiku-5-5 juzga
LLM_PROVIDER=openai       # gpt-4o-mini responde y juzga (temperature=0)
```

| | Anthropic | OpenAI |
|---|---|---|
| `temperature` | **No se envía**: los modelos actuales de Anthropic la rechazan con un error 400 | `0` (respuestas deterministas) |
| Salida estructurada | `with_structured_output(method="json_schema")`, porque estos modelos no admiten el *tool calling* forzado | igual |
| Motivo de corte | `stop_reason`: `max_tokens` y `refusal` se tratan como respuesta incompleta | `finish_reason`: `length` |
| `max_tokens` | Obligatorio: 16000 para responder y 2048 para el juez | Opcional |

**Embeddings: OpenAI ↔ Voyage** (**requiere reindexar**)

```env
EMBEDDING_PROVIDER=voyage
INDEX_NAME=rag-fastapi-voyage   # voyage-4 genera 1024 dimensiones; el índice de OpenAI tiene 1536
```

```bash
python -m src.setup_index && python -m src.ingest
```

Los vectores de modelos distintos no se pueden comparar, así que cambiar de proveedor de embeddings exige reindexar. El proyecto lo hace explícito de dos formas: el namespace incluye el proveedor (`fastapi-docs-voyage`) y `setup_index` se niega a usar un índice con otra dimensión.

## Resultados de la evaluación

<!-- RESULTADOS -->

Corrida real del 02/12/2026 con `python evaluate.py --judge`. Configuración: embeddings `voyage-4` (1024 dimensiones, namespace `fastapi-docs-voyage`, 625 vectores), juez `claude-haiku-5-5`, `k=5`, chunks de 600/80 tokens y pesos del ensemble **(0.3 BM25, 0.7 vectorial)**, elegidos con el barrido de abajo. El modo híbrido **no** se degradó a BM25 (`hybrid_degradado_a_bm25: false` en `eval/results.json`).

| Modo | Recall@5 | Recall@5 clásico | P@5 golden | P@5 juez | MRR |
|---|---|---|---|---|---|
| vector | **1.00** | **0.90** | **0.72** | **0.68** | 0.85 |
| bm25 | 0.70 | 0.63 | 0.36 | 0.26 | 0.57 |
| hybrid (0.3 / 0.7) | **1.00** | **0.90** | **0.72** | **0.68** | **0.87** |
| *hybrid (0.5 / 0.5), corrida del 27/11* | *0.90* | *0.83* | *0.52* | *0.44* | *0.73* |

| Tipo de pregunta | vector (Recall / MRR) | bm25 (Recall / MRR) | hybrid 0.3/0.7 (Recall / MRR) |
|---|---|---|---|
| termino_exacto (4) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| conceptual (4) | 1.00 / 0.63 | 0.75 / 0.42 | 1.00 / **0.68** |
| parafraseada (2) | 1.00 / 1.00 | 0.00 / 0.00 | 1.00 / 1.00 |

Preguntas fallidas (ningún documento relevante en el top-5): solo en `bm25`.

| Modo | Pregunta | Qué recuperó |
|---|---|---|
| bm25 | q06 "How do I declare a dependency for a path operation?" | Páginas que repiten "dependency" (OAuth2 scopes, `dependencies-with-yield`, Background Tasks), pero no `dependencies/index.md` |
| bm25 | q09 "My React site hosted on another domain gets blocked…" | Nada sobre CORS: la pregunta no usa ninguna palabra de `cors.md` |
| bm25 | q10 "…run a single time when the server boots…" | Middleware, Background Tasks, Settings: ningún chunk de `events.md` (lifespan) |

> La P@5 del juez de `vector` pasó de 0.66 a 0.68 entre corridas sin que cambiara lo recuperado: el juez es un LLM y tiene algo de variación. Las métricas golden son deterministas.

### Barrido de pesos del ensemble

Con el mismo golden set se probaron 11 pesos (de 0.0 a 1.0 para BM25; el vectorial recibe el resto) y tres tamaños de candidatos por recuperador (`fetch_k`). Comando: `python evaluate.py --sweep-weights --fetch-k N`.

**`fetch_k=5`** (cada recuperador aporta 5 candidatos, como el `EnsembleRetriever` por defecto):

| BM25 / vec | Recall@5 | Recall clásico | P@5 golden | MRR | Conceptual (R / MRR) | Parafraseada (R / MRR) |
|---|---|---|---|---|---|---|
| 0.0 / 1.0 | 1.00 | 0.90 | 0.72 | 0.85 | 1.00 / 0.63 | 1.00 / 1.00 |
| **0.1 a 0.4** | **1.00** | **0.90** | **0.72** | **0.87** | 1.00 / 0.68 | 1.00 / 1.00 |
| 0.5 / 0.5 | 0.90 | 0.83 | 0.52 | 0.73 | 0.75 / 0.58 | 1.00 / 0.50 |
| 0.6 a 0.9 | 0.70 | 0.63 | 0.36 | 0.65 | 0.75 / 0.62 | 0.00 / 0.00 |
| 1.0 / 0.0 | 0.70 | 0.63 | 0.36 | 0.57 | 0.75 / 0.42 | 0.00 / 0.00 |

**`fetch_k=20`** (20 candidatos por recuperador, la lista fusionada se corta en 5):

| BM25 / vec | Recall@5 | Recall clásico | P@5 golden | MRR |
|---|---|---|---|---|
| 0.0 / 1.0 | 1.00 | 0.90 | 0.72 | 0.85 |
| 0.1 / 0.9 | 1.00 | 0.87 | 0.70 | **0.90** |
| 0.3 / 0.7 | 1.00 | 0.87 | 0.68 | 0.88 |
| 0.5 / 0.5 | 1.00 | 0.87 | 0.66 | 0.80 |
| 0.7 / 0.3 | 1.00 | 0.87 | 0.66 | 0.82 |
| 0.9 / 0.1 | 0.90 | 0.83 | 0.54 | 0.75 |

Las tablas completas (incluida `fetch_k=10` y el top-5 de cada pregunta para cada peso) están en `eval/weights_sweep_fetch{5,10,20}.json`. Los términos exactos dan 1.00 / 1.00 con cualquier peso menor que 1.0, así que se omiten.

### Análisis

- **Con `fetch_k=5`, los pesos funcionan como un interruptor en 0.5.** Cada lista aporta 5 candidatos y en RRF los puntajes van de `peso/61` (puesto 1) a `peso/65` (puesto 5): son muy parecidos. Con BM25 por debajo de 0.5, cualquier documento del vectorial le gana a cualquiera que solo trajo BM25, así que el top-5 es el **mismo conjunto** que el vectorial y BM25 solo **reordena**: sube los documentos en los que coinciden ambos. Por eso 0.1, 0.2, 0.3 y 0.4 dan exactamente lo mismo, y por encima de 0.5 pasa lo contrario (domina BM25 y se pierden las parafraseadas).
- **Ese reordenamiento sí aporta**: el MRR sube de 0.85 a 0.87 sin perder nada en Recall ni Precision. Viene de las preguntas conceptuales (MRR 0.63 → 0.68): cuando BM25 también encuentra la página correcta, la empuja hacia arriba.
- **Con más candidatos (`fetch_k=20`) los pesos se vuelven graduales** y aparece el mejor MRR del barrido (0.90 con 0.1/0.9), pero a cambio baja el Recall clásico (0.90 → 0.87) y la Precision (0.72 → 0.70): BM25 mete en el top-5 chunks de páginas que no están en el golden set.
- **Decisión: `BM25_WEIGHT=0.3` con `fetch_k=5`.** Iguala o supera al vectorial en todas las métricas, y está en el medio de una meseta (0.1 a 0.4 dan lo mismo): no depende de un valor exacto ajustado a 10 preguntas. La opción `fetch_k=20` con 0.1 tiene mejor MRR, pero es un punto aislado y empeora otras dos métricas; con un golden set tan chico, una diferencia de 0.03 de MRR equivale a que **una** pregunta cambie de puesto.
- **Lo que este golden set no muestra**: con 0.3/0.7 y `fetch_k=5`, BM25 no puede meter en el top-5 un documento que el vectorial no trajo. Si una pregunta con un identificador raro hiciera fallar a los embeddings, este híbrido fallaría igual. En este dataset no pasa (`voyage-4` acierta todos los términos exactos), pero es el primer caso que habría que sumar al golden set antes de volver a ajustar.
- **BM25 solo sigue fallando las parafraseadas** (Recall 0.00): "server boots" no comparte palabras con "lifespan" ni "startup".
- **La Precision del juez es menor que la golden** en términos exactos: el juez es más estricto, y un chunk de la página correcta no siempre ayuda a responder *esa* pregunta (por ejemplo, la introducción de la página). En las conceptuales pasa lo contrario: reconoce como útiles chunks de páginas que no estaban en el golden set.
- El golden set no se modificó después de ver los resultados.

### Métricas

- **Recall@5** (definición de la consigna): 1 si al menos un documento relevante aparece en el top-5, 0 si no.
- **Recall@5 clásico**: documentos relevantes recuperados dividido por el total de relevantes.
- **Precision@5 golden**: chunks del top-5 cuyo `source` está en `documentos_relevantes`, dividido por 5.
- **Precision@5 juez**: chunks que Claude Haiku considera útiles para la pregunta, dividido por 5 (`--judge`).
- **MRR**: 1 / posición del primer resultado relevante (métrica extra).

La comparación se hace a nivel **documento** (`source`), no chunk: los IDs de chunk cambian si cambia el chunking, mientras que "qué página responde la pregunta" no cambia.

El golden set tiene 10 preguntas (4 de término exacto, 4 conceptuales y 2 parafraseadas). Cada `documento_id_esperado` se verificó buscando en el archivo los términos que responden la pregunta (por ejemplo, `tokenUrl` en `tutorial/security/first-steps.md`).

## Decisiones de diseño

- **El texto va en los metadatos (`text`).** Pinecone devuelve los metadatos en cada match, así que no hace falta una segunda base de datos para recuperar el contenido. El límite es de 40 KB por vector; el chunk más grande tiene 595 tokens (unos 3 KB) y `ChunkMetadata` valida el tamaño antes de subir.
- **Metadatos planos y filtrables.** `source`, `url`, `section`, `category`, `tags`, `chunk_index`, `token_count`, `ingested_at` (ISO, UTC) e `ingested_ts`. Este último existe porque en Pinecone `$gt` y `$lt` solo aceptan números: para filtrar "ingestado después de X" hace falta el timestamp numérico. El campo "página" de la consigna aplica a PDFs; en Markdown, su equivalente es `section` + `chunk_index`.
- **Namespaces por proveedor** (`fastapi-docs-openai`, `fastapi-docs-voyage`). Separar por proveedor evita mezclar vectores de modelos distintos, que viven en espacios distintos. Además, los namespaces aíslan los datos: se puede borrar o reindexar uno sin tocar el otro.
- **IDs estables**: `sha256(source + "#" + chunk_index)`. Reingestar el mismo chunk lo sobrescribe en vez de duplicarlo. Con `--reindex` primero se vacía el namespace.
- <a id="ingesta-incremental"></a>**Ingesta incremental.** Cada chunk lleva en sus metadatos un `content_hash`: el SHA-256 de su texto y de sus metadatos estables (sin la fecha de ingesta, que cambia en cada corrida). Al ingestar, se listan los IDs del namespace con `index.list()`, se leen sus metadatos con `index.fetch()` (de a 100) y se arma un plan:

  | Caso | Qué se hace | ¿Embebe? |
  |---|---|---|
  | El ID no está en Pinecone | upsert | Sí |
  | El hash coincide | nada | No |
  | Mismo texto, hash distinto (cambiaron solo los metadatos) | upsert reutilizando el vector guardado | No |
  | El texto cambió | upsert | Sí |
  | El ID está en Pinecone pero ya no en el corpus | delete (de a 1000) | — |

  Pinecone es la fuente de verdad, no un archivo local: si una corrida falló a mitad de camino o se ingestó desde otra máquina, la siguiente igual detecta qué falta. Los borrados van **después** de los upserts, así un fallo deja la versión vieja en lugar de un hueco. Si no hay texto nuevo, ni siquiera se crea el cliente de embeddings. Prueba real sobre el índice: una corrida sin cambios dio `625 sin cambios`; al agregar un párrafo a `cors.md` y borrar `events.md` dio `1 nuevo, 10 a borrar` y embebió **1** chunk; al restaurarlos, `10 nuevos, 1 a borrar`. La primera corrida después de agregar `content_hash` clasificó los 625 vectores como "solo metadatos" y no gastó ningún embedding.

  Una limitación: el ID depende de la posición (`chunk_index`). Si se inserta un chunk al principio de una página, los siguientes de esa página cambian de ID y se re-embeben. Afecta a una página, no al corpus.
- **Limpieza de la sintaxis de FastAPI.** Se eliminan `{* ../../docs_src/... *}` y `{!...!}`, porque apuntan a archivos de código que no se descargan y solo aportan rutas al índice. También se quitan las marcas `/// tip`, `/// note`, `/// warning` (se conserva el texto de adentro y el título del bloque), las pestañas `//// tab`, los comentarios HTML, las anclas `{ #id }` de los headers, las etiquetas `<img>`/`<div>` sueltas y las líneas en blanco repetidas.
- **Chunking en dos pasos.** `MarkdownHeaderTextSplitter` (`#`, `##`, `###`) da a cada chunk su sección; después, `RecursiveCharacterTextSplitter` mide en **tokens** con tiktoken (`chunk_size=600`, `chunk_overlap=80`). 600 tokens está dentro del rango de 500 a 800 que equilibra contexto (el chunk se entiende solo) y precisión (un vector no mezcla varios temas). Se descartan los chunks de menos de 50 tokens (títulos sueltos, restos). Como la doc de FastAPI tiene secciones cortas, el promedio real queda en 165 tokens: la mayoría de las secciones entran enteras en un chunk.
- **Sección al inicio de cada chunk.** Un chunk del medio de una página no repite su título. Anteponer `Security - First Steps > The password flow` ayuda a que BM25 y los embeddings lo asocien con su tema.
- **Métrica coseno.** Compara la dirección de los vectores y no su largo, que es lo que importa para la similitud semántica. Es la métrica recomendada por OpenAI y Voyage para sus embeddings.
- **BM25 con identificadores intactos.** El `preprocess_func` pasa el texto a minúsculas y separa con `\w+`, así `OAuth2PasswordBearer` y `response_model` quedan como un solo token. También quita unas 40 palabras vacías del inglés ("how", "do", "the"), porque sin ese filtro "How do I declare a dependency?" premiaba chunks que solo repetían esas palabras.
- **Pesos del ensemble (0.3, 0.7) y RRF.** `EnsembleRetriever` combina los rankings con *Reciprocal Rank Fusion*: cada documento suma `peso / (60 + posición)` en cada lista. Usa posiciones y no scores, porque el score de BM25 y el coseno de Pinecone están en escalas distintas. Se partió de (0.5, 0.5), el punto neutral, y el barrido con el golden set llevó a (0.3, 0.7): ver [Barrido de pesos](#barrido-de-pesos-del-ensemble). Se configuran con `BM25_WEIGHT` y `FETCH_K` en el `.env`.
- **Respuesta grounded y fuentes verificadas.** El prompt obliga a responder solo con el contexto o decir "No lo sé". Después, el código descarta toda fuente citada que no esté entre los chunks recuperados, y toma la URL y la sección de los metadatos, no del texto del LLM. Si no queda ninguna fuente válida, la respuesta pasa a ser "No lo sé".
- **Degradación controlada.** Si Pinecone falla (key inválida, red caída), el modo `hybrid` registra un warning y sigue solo con BM25. `evaluate.py` lo marca en `results.json` (`hybrid_degradado_a_bm25`) para no confundir esos números con un híbrido real.
- **Upsert resiliente.** Lotes de 100, con hasta 4 intentos y backoff exponencial (1, 2 y 4 s) solo ante rate limits (429), errores 5xx o de red. Un 401 o un 400 no se reintentan, porque fallarían igual. Los lotes que fallan definitivamente se guardan en `artifacts/failed_batches.json` y no frenan a los demás.
- **Juez LLM.** La Precision "golden" solo conoce las páginas listadas en el golden set, y un chunk útil de otra página cuenta como error. El juez (`claude-haiku-5-5`, barato y rápido) recibe la pregunta y cada chunk, y devuelve `{"util": bool, "motivo": str}` con salida estructurada. Los veredictos se cachean por pregunta y chunk, porque el mismo chunk suele aparecer en varios modos.
- **Componentes perezosos.** `RAGSystem` crea el recuperador vectorial y el LLM recién cuando los necesita. Así `--mode bm25` funciona sin API keys ni conexión.

## Limitaciones

- **BM25 vive en memoria** y se reconstruye desde `corpus.jsonl` en cada arranque. Escala bien a miles de chunks (aquí, 625 en menos de un segundo), pero no a millones. En producción, la alternativa es un **índice híbrido nativo de Pinecone** (vectores densos + sparse, por ejemplo con `pinecone-sparse-english-v0` o BM25 codificado), que hace las dos búsquedas en una sola consulta.
- `corpus.jsonl` (BM25) y Pinecone deben corresponder al mismo chunking. La ingesta incremental los mantiene alineados ante cambios en los documentos; al cambiar `CHUNK_SIZE` o el modelo de embeddings hay que correr `python -m src.ingest --reindex`.
- La sincronización lee todo el namespace (`list` + `fetch`) en cada corrida: con 625 vectores tarda unos segundos, pero con millones convendría guardar los hashes aparte o filtrar por `source`.
- El conteo de tokens usa el tokenizador de OpenAI (`cl100k_base`): para Voyage y Claude es una aproximación.
- El golden set es chico (10 preguntas) y sirve para comparar modos, no para conclusiones estadísticas. Por eso se eligió un peso en medio de una meseta y no el máximo aislado.
- `langchain-community` está en proceso de discontinuación; si `BM25Retriever` se mueve de paquete, hay que actualizar el import.

## Costo estimado

- **Indexar**: el corpus tiene ~103.000 tokens. Con `text-embedding-3-small` (USD 0,02 por millón de tokens) cuesta **menos de un centavo de dólar**.
- **Pinecone Serverless**: 625 vectores entran en el plan gratuito.
- **Evaluar con `--judge`**: como máximo 150 llamadas a `claude-haiku-5-5` (3 modos × 10 preguntas × 5 chunks, menos los repetidos que se cachean) de ~400 tokens cada una: **centavos**.
- **Cada respuesta de `ask.py`** con `claude-sonnet-5-5`: ~1.500 tokens de entrada, menos de un centavo.

## Atribución

La documentación incluida en `data/fastapi_docs/` es de **FastAPI © Sebastián Ramírez**, publicada bajo la **licencia MIT**. El texto completo de la licencia, el tag y el commit de origen están en [`data/SOURCE.md`](data/SOURCE.md).
