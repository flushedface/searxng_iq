# searx/llm/tson.py
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _normalize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": result.get("title") or "",
        "url": result.get("url") or "",
        "snippet": result.get("content") or result.get("snippet") or "",
        "engine": result.get("engine") or "",
        "score": result.get("score"),
        "category": result.get("category") or "",
        "thumbnail": result.get("thumbnail"),
        "author": result.get("author"),
        "published_at": result.get("publishedDate") or result.get("published_at"),
    }


def _normalize_answer(answer: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": answer.get("type") or "answer",
        "body": answer.get("answer") or answer.get("content") or "",
        "engine": answer.get("engine") or "",
        "url": answer.get("url"),
    }


def to_tson(
    query: str,
    results: List[Dict[str, Any]],
    answers: Optional[List[Dict[str, Any]]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Konvertiert SearXNG-Ergebnisse in ein LLM-freundliches TSON-Format."""
    answers = answers or []
    meta = meta or {}

    return {
        "type": "search_result",
        "version": "1.0",
        "query": query,
        "meta": {
            "source": "searxng_iq",
            **meta,
        },
        "data": {
            "results": [_normalize_result(r) for r in results],
            "answers": [_normalize_answer(a) for a in answers],
        },
    }
