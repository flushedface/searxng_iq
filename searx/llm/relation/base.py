# searx/llm/relation/base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class RelationEngine(ABC):
    name: str = "base"

    @abstractmethod
    def find_relations(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Analysiert Ergebnisse und liefert Ähnlichkeiten / Zusammenhänge."""
        raise NotImplementedError


def run_all_relation_engines(
    engines: List[RelationEngine],
    items: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for engine in engines:
        out[engine.name] = engine.find_relations(items)
    return out
