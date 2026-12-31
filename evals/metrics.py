"""Retrieval metrics over a ranked list of relevance flags."""


def hit_rate(relevant: list[bool]) -> float:
    return float(any(relevant))


def reciprocal_rank(relevant: list[bool]) -> float:
    return next((1 / rank for rank, hit in enumerate(relevant, start=1) if hit), 0.0)


def precision(relevant: list[bool]) -> float:
    return sum(relevant) / len(relevant) if relevant else 0.0


def evidence_list(evidence: str | list[str] | None) -> list[str]:
    """A golden case may need one passage, several, or none (unanswerable)."""
    if evidence is None:
        return []
    return [evidence] if isinstance(evidence, str) else evidence


def recall(evidence: list[str], texts: list[str]) -> float:
    """Share of the required passages that were retrieved."""
    flat = [" ".join(t.split()).lower() for t in texts]
    return sum(any(e.lower() in t for t in flat) for e in evidence) / len(evidence)


def sample[T](items: list[T], limit: int | None) -> list[T]:
    """Evenly spaced subset, so a short run still covers every kind of case."""
    if not limit or limit >= len(items):
        return items
    return [items[i * len(items) // limit] for i in range(limit)]
