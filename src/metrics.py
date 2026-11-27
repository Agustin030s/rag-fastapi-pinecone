"""Métricas de recuperación: funciones puras, sin APIs ni dependencias externas.

Todas comparan a nivel DOCUMENTO (`source`, ej. `tutorial/body.md`) y no a nivel
chunk: los IDs de chunk dependen del chunking (si cambia `CHUNK_SIZE`, cambian
todos), mientras que "qué página responde la pregunta" no cambia. Así el golden
set sigue sirviendo aunque se ajuste el chunking.

`retrieved_sources` es la lista ordenada del `source` de cada chunk recuperado
(puede repetir documentos: dos chunks de la misma página).
"""


def _validar_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k debe ser mayor que 0 (recibido: {k}).")


def recall_at_k(retrieved_sources: list[str], relevant_sources: list[str], k: int) -> float:
    """Recall@k según la consigna (también llamado *hit rate* o Success@k).

    1.0 si al menos un documento relevante aparece en el top-k, 0.0 si no.
    Responde a "¿el contexto que recibe el LLM incluye la respuesta?".
    Sin documentos relevantes devuelve 0.0: no hay nada que acertar.
    """
    _validar_k(k)
    relevantes = set(relevant_sources)
    return 1.0 if any(s in relevantes for s in retrieved_sources[:k]) else 0.0


def recall_at_k_clasico(retrieved_sources: list[str], relevant_sources: list[str], k: int) -> float:
    """Recall@k clásico: documentos relevantes recuperados / total de relevantes.

    Usa conjuntos: dos chunks de la misma página cuentan como UN documento
    recuperado. Es más exigente que `recall_at_k` cuando una pregunta tiene
    varias páginas relevantes.
    """
    _validar_k(k)
    relevantes = set(relevant_sources)
    if not relevantes:
        return 0.0
    recuperados = set(retrieved_sources[:k]) & relevantes
    return len(recuperados) / len(relevantes)


def precision_at_k(retrieved_sources: list[str], relevant_sources: list[str], k: int) -> float:
    """Precision@k: chunks relevantes en el top-k dividido por k.

    Aquí SÍ se cuentan chunks (no documentos únicos): si 3 de los 5 chunks son
    de una página relevante, el LLM recibió 3 fragmentos útiles. Se divide
    siempre por k, aunque se hayan recuperado menos de k chunks: los "huecos"
    cuentan como no relevantes.
    """
    _validar_k(k)
    relevantes = set(relevant_sources)
    aciertos = sum(1 for s in retrieved_sources[:k] if s in relevantes)
    return aciertos / k


def precision_from_flags(flags: list[bool], k: int) -> float:
    """Precision@k a partir de una lista de veredictos (ej. los del juez LLM)."""
    _validar_k(k)
    return sum(1 for f in flags[:k] if f) / k


def mrr(retrieved_sources: list[str], relevant_sources: list[str], k: int) -> float:
    """Reciprocal Rank: 1 / posición del primer resultado relevante (0.0 si no hay).

    Promediado sobre todas las preguntas da el MRR. Premia que el relevante
    aparezca PRIMERO: posición 1 -> 1.0, posición 2 -> 0.5, posición 5 -> 0.2.
    """
    _validar_k(k)
    relevantes = set(relevant_sources)
    for posicion, source in enumerate(retrieved_sources[:k], start=1):
        if source in relevantes:
            return 1.0 / posicion
    return 0.0
