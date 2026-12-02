"""Modelos Pydantic: el contrato de datos de la ingesta, del RAG y del juez."""

import json

from pydantic import BaseModel, Field, field_validator, model_validator

# Pinecone admite hasta 40 KB de metadatos por vector.
MAX_METADATA_BYTES = 40 * 1024


# ---------------------------------------------------------------------------
# Ingesta
# ---------------------------------------------------------------------------
class ChunkMetadata(BaseModel):
    """Metadatos de un chunk. Son PLANOS (str, número, bool o lista de str),
    porque Pinecone no acepta objetos anidados."""

    text: str = Field(min_length=1)
    source: str = Field(pattern=r"^(tutorial|advanced)/.+\.md$")
    url: str = Field(pattern=r"^https://")
    section: str
    category: str
    tags: list[str]
    chunk_index: int = Field(ge=0)
    token_count: int = Field(gt=0)
    ingested_at: str  # ISO 8601 en UTC, legible para humanos
    # Timestamp numérico: los filtros $gt/$lt de Pinecone solo aceptan números,
    # así que para filtrar por fecha ("ingestado después de X") se usa este campo.
    ingested_ts: float
    # Huella del contenido (texto + metadatos estables, sin las fechas). La
    # ingesta incremental la compara con la guardada en Pinecone para saber
    # qué chunks cambiaron. Ver src/ingest.py: hash_contenido.
    content_hash: str = ""

    @model_validator(mode="after")
    def _limite_de_tamano(self) -> "ChunkMetadata":
        tamano = len(json.dumps(self.model_dump(), ensure_ascii=False).encode("utf-8"))
        if tamano > MAX_METADATA_BYTES:
            raise ValueError(f"Metadatos de {tamano} bytes: superan el límite de 40 KB de Pinecone.")
        return self


class Chunk(BaseModel):
    id: str = Field(min_length=1, max_length=512)
    text: str
    metadata: ChunkMetadata


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------
class Fuente(BaseModel):
    source: str = Field(description="Ruta del documento citado, copiada del contexto (ej. tutorial/body.md).")
    url: str = Field(description="URL pública del documento, copiada del contexto.")
    section: str = Field(description="Sección del documento, copiada del contexto.")


class RAGAnswer(BaseModel):
    respuesta: str = Field(description="Respuesta basada SOLO en el contexto, o 'No lo sé'.")
    encontrado: bool = Field(description="true si el contexto contiene la respuesta; false si no.")
    fuentes: list[Fuente] = Field(default_factory=list, description="Documentos del contexto que respaldan la respuesta.")


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
class JudgeVerdict(BaseModel):
    util: bool = Field(description="true si el fragmento ayuda a responder la pregunta.")
    motivo: str = Field(description="Una frase breve que justifique el veredicto.")


class GoldenItem(BaseModel):
    id: str
    pregunta: str
    documento_id_esperado: str
    documentos_relevantes: list[str] = Field(min_length=1)
    tipo: str = Field(pattern=r"^(termino_exacto|conceptual|parafraseada)$")

    @field_validator("documentos_relevantes")
    @classmethod
    def _sin_duplicados(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def _esperado_en_relevantes(self) -> "GoldenItem":
        if self.documento_id_esperado not in self.documentos_relevantes:
            raise ValueError("documento_id_esperado debe estar incluido en documentos_relevantes.")
        return self
