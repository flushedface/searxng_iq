# searx/llm/agent.py
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx

from searx.llm.tson import to_tson
from searx.llm.relation.base import run_all_relation_engines, RelationEngine


class ToolCallingModelClient:
    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def call(
        self,
        prompt: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "mode": "tool_calling",
        }
        if tools is not None:
            payload["tools"] = tools
        if context is not None:
            payload["context"] = context

        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(f"{self._base_url}/v1/tool_call", json=payload)
            resp.raise_for_status()
            return resp.json()


def build_llm_prompt_for_search(query: str) -> str:
    return (
        "Du bist ein Suchagent. "
        "Analysiere die aktuelle Benutzeranfrage und schlage zusätzliche, präzisere "
        "Suchanfragen vor. Nutze dabei auch Relationen zwischen vorhandenen Ergebnissen. "
        f"Aktuelle Anfrage: {query!r}."
    )


def orchestrate_search_agent(
    query: str,
    results: List[Dict[str, Any]],
    answers: List[Dict[str, Any]],
    relation_engines: List[RelationEngine],
    model_client: ToolCallingModelClient,
) -> Dict[str, Any]:
    """Erzeugt TSON, ruft Relation-Engines und das Tool-Calling-Modell auf."""
    tson = to_tson(query=query, results=results, answers=answers)

    relations = run_all_relation_engines(relation_engines, results)

    tools = [
        {
            "name": "searxng_search",
            "description": "Starte eine neue SearXNG_iq-Suchanfrage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Neue, präzisere Suchanfrage.",
                    },
                    "categories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optionale Kategorien, z.B. general, images.",
                    },
                },
                "required": ["query"],
            },
        },
        {
            "name": "relation_engine",
            "description": "Frage Relation-Engines nach Ähnlichkeiten oder Zusammenhängen.",
            "parameters": {
                "type": "object",
                "properties": {
                    "engine": {
                        "type": "string",
                        "description": "Name der Relation-Engine.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximale Anzahl Relationen.",
                    },
                },
                "required": ["engine"],
            },
        },
    ]

    prompt = build_llm_prompt_for_search(query)

    response = model_client.call(
        prompt=prompt,
        tools=tools,
        context={
            "tson": tson,
            "relations": relations,
        },
    )

    return {
        "tson": tson,
        "relations": relations,
        "model_response": response,
    }
