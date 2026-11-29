"""Zero-dependency JSON-RPC 2.0 stdio MCP server exposing 3 compact tools (~1.3 KB schema)."""

from __future__ import annotations

import json
import sys
from typing import Any

from . import __version__
from .router import SkillRouter

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "skill_search",
        "description": (
            "Search all local SKILL.md skills & workflows via a 4-stage local cascade (3ms bilingual BM25 -> "
            "Ollama bge-m3 semantic gate -> local System-1 strict-enum arbiter). "
            "Plan-then-Route: think first about HOW to solve the problem, then search by target capability/method "
            "(not raw surface nouns). Pass 'query' for 1-step tasks, or 'steps' (2-5 decomposed solution steps) "
            "to assemble a multi-skill combo in one call. Returns primary matches + optional grey-zone 'suggested' (with exact file 'path')."
        ),
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Single target capability or solution-step description (required if 'steps' is omitted)",
                },
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 5,
                    "description": "Decomposed solution steps/capabilities (1-5 items) for multi-skill Plan-then-Route lookup",
                },
                "top_k": {"type": "integer", "description": "Max skills per step (1-10, default 3)", "default": 3},
                "mode": {
                    "type": "string",
                    "enum": ["auto", "hybrid", "bm25_llm", "bm25"],
                    "description": "Routing cascade mode (default 'auto')",
                    "default": "auto",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "skill_read",
        "description": "Read the full SKILL.md instructions for a specific skill slug returned by skill_search.",
        "annotations": {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Exact skill directory slug"},
                "max_chars": {
                    "type": "integer",
                    "description": "Max characters to return (default 24000)",
                    "default": 24000,
                },
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
    },
    {
        "name": "skill_index_status",
        "description": "Inspect local Skill Router index health (skill counts, vectors, synthetic queries) and optionally trigger incremental sync.",
        "annotations": {
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "sync": {
                    "type": "boolean",
                    "description": "Run incremental SQLite sync before returning status",
                    "default": False,
                },
            },
            "additionalProperties": False,
        },
    },
]


def handle_rpc_request(router: SkillRouter, req: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request dict and return a response dict (or None for notifications)."""
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "notifications/initialized" or (req_id is None and str(method).startswith("notifications/")):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": str(params.get("protocolVersion") or "2025-03-26"),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "local-skill-router", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        try:
            if name == "skill_search":
                router.maybe_refresh()
                raw_steps = args.get("steps")
                if isinstance(raw_steps, list) and raw_steps:
                    data = router.route_plan(
                        steps=[str(s) for s in raw_steps],
                        top_k=int(args.get("top_k") or 3),
                        mode=str(args.get("mode") or "auto"),
                        log_trace=True,
                    )
                else:
                    q_str = str(args.get("query") or "").strip()
                    if not q_str:
                        raise ValueError("Either 'query' or non-empty 'steps' is required")
                    data = router.route(
                        query=q_str,
                        top_k=int(args.get("top_k") or 3),
                        mode=str(args.get("mode") or "auto"),
                        log_trace=True,
                    )
            elif name == "skill_read":
                router.maybe_refresh()
                data = router.read_skill(
                    slug=str(args.get("slug") or ""),
                    max_chars=int(args.get("max_chars") or 24000),
                )
            elif name == "skill_index_status":
                if bool(args.get("sync")):
                    sync_info = router.sync_index(with_embeddings=router.config.use_ollama, embed_timeout=15.0)
                    data = {"sync": sync_info, "status": router.status()}
                else:
                    router.maybe_refresh()
                    data = router.status()
            else:
                raise ValueError(f"Unknown tool: {name}")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}]
                },
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error: {e}"}],
                },
            }

    if req_id is not None:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    return None


def serve_mcp_stdio(router: SkillRouter) -> int:
    """Run line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    # Non-blocking fast boot: sync metadata + embed any missing skills with short timeout
    try:
        router.sync_index(with_embeddings=router.config.use_ollama, embed_timeout=5.0)
    except Exception as e:
        sys.stderr.write(f"[local-skill-router] startup sync warning: {e}\n")
        sys.stderr.flush()
        router.load_memory_structures()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            sys.stdout.write(
                json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}) + "\n"
            )
            sys.stdout.flush()
            continue

        resp = handle_rpc_request(router, req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0
