"""CLI entrypoint for local-skill-router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .config import RouterConfig
from .hook import run_hook_cli
from .mcp_server import serve_mcp_stdio
from .router import SkillRouter
from .synth import build_synthetic_queries


def _apply_common_overrides(cfg: RouterConfig, args: argparse.Namespace) -> RouterConfig:
    if getattr(args, "skills_dir", None):
        cfg.skills_dirs = tuple(Path(p).expanduser().resolve() for p in args.skills_dir)
    if getattr(args, "workflows_dir", None):
        cfg.workflows_dirs = tuple(Path(p).expanduser().resolve() for p in args.workflows_dir)
    if getattr(args, "data_dir", None):
        cfg.data_dir = Path(args.data_dir).expanduser().resolve()
    if getattr(args, "packs_dir", None):
        cfg.packs_dir = Path(args.packs_dir).expanduser().resolve()
    if getattr(args, "no_ollama", False):
        cfg.use_ollama = False
    if getattr(args, "no_llm", False):
        cfg.use_llm = False
    if getattr(args, "ollama_url", None):
        cfg.ollama_url = args.ollama_url
    if getattr(args, "llm_url", None):
        cfg.llm_url = args.llm_url
    if getattr(args, "llm_model", None):
        cfg.llm_model = args.llm_model
    if getattr(args, "prompt_lang", None):
        cfg.prompt_lang = args.prompt_lang
    return cfg


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--skills-dir", action="append", help="Skill root directory (repeatable)")
    p.add_argument("--workflows-dir", action="append", help="Workflow root directory (repeatable)")
    p.add_argument("--data-dir", type=str, help="Index/cache storage directory")
    p.add_argument("--packs-dir", type=str, help="Optional packs JSON directory for core skill tiering")
    p.add_argument("--no-ollama", action="store_true", help="Disable Ollama dense vector stage (EXP-16 mode)")
    p.add_argument("--no-llm", action="store_true", help="Disable local LLM arbiter stage (pure retrieval)")
    p.add_argument("--ollama-url", type=str, help="Override Ollama base URL")
    p.add_argument("--llm-url", type=str, help="Override OpenAI-compatible local LLM base URL")
    p.add_argument("--llm-model", type=str, help="Pin local LLM model id")
    p.add_argument("--prompt-lang", choices=["zh", "en"], help="Arbiter prompt language (default: zh)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="local-skill-router",
        description="4-stage local Skill Router & stdio MCP server (BM25 + bge-m3 + System-1 strict-enum arbiter)",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Build or incrementally sync SQLite index (+ optional Ollama vectors)")
    _add_common_flags(p_sync)

    p_synth = sub.add_parser("synth", help="Build or incrementally update blind offline synthetic queries")
    _add_common_flags(p_synth)
    p_synth.add_argument("--workers", type=int, default=4, help="Concurrent LLM requests (default 4)")
    p_synth.add_argument("--force", action="store_true", help="Regenerate all skills ignoring sha256 cache")

    p_search = sub.add_parser("search", help="Route a single query or multi-step plan (--step ...)")
    _add_common_flags(p_search)
    p_search.add_argument("query", nargs="?", default="", help="Single natural language capability query")
    p_search.add_argument(
        "--step",
        action="append",
        dest="steps",
        help="Plan-then-Route decomposed step capability (repeatable, 1-5 steps)",
    )
    p_search.add_argument("--top-k", type=int, default=3, help="Max skills to return (default 3)")
    p_search.add_argument(
        "--mode",
        choices=["auto", "hybrid", "bm25_llm", "bm25"],
        default="auto",
        help="Routing mode (default: auto)",
    )

    p_read = sub.add_parser("read", help="Read full SKILL.md by slug")
    _add_common_flags(p_read)
    p_read.add_argument("slug", type=str, help="Exact skill directory slug")
    p_read.add_argument("--max-chars", type=int, default=24000, help="Max characters to print")

    p_status = sub.add_parser("status", help="Show index and engine health")
    _add_common_flags(p_status)
    p_status.add_argument("--sync", action="store_true", help="Run incremental sync before showing status")

    p_mcp = sub.add_parser("mcp", help="Run zero-dependency JSON-RPC 2.0 stdio MCP server")
    _add_common_flags(p_mcp)

    p_hook = sub.add_parser("hook", help="Run deterministic PreInvocation / UserPromptSubmit radar hook")
    _add_common_flags(p_hook)
    p_hook.add_argument(
        "--format",
        choices=["agy", "claude"],
        default="agy",
        help="Host hook output schema (default: agy)",
    )
    p_hook.add_argument("--dense-timeout", type=float, default=1.8, help="Dense embedding timeout in seconds")
    p_hook.add_argument("--llm-timeout", type=float, default=3.5, help="Local LLM arbiter timeout in seconds")

    args = ap.parse_args(argv)
    cfg = _apply_common_overrides(RouterConfig.from_env(), args)

    if args.command == "hook":
        return run_hook_cli(
            cfg,
            fmt=args.format,
            dense_timeout=args.dense_timeout,
            llm_timeout=args.llm_timeout,
        )

    router = SkillRouter(cfg)

    if args.command == "mcp":
        return serve_mcp_stdio(router)

    if args.command == "sync":
        out = router.sync_index(with_embeddings=cfg.use_ollama)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "synth":
        if not cfg.db_path.exists():
            router.sync_index(with_embeddings=False)
        out = build_synthetic_queries(cfg, workers=args.workers, force=args.force, progress=True)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "search":
        if not cfg.db_path.exists():
            router.sync_index(with_embeddings=cfg.use_ollama, embed_timeout=5.0)
        else:
            router.load_memory_structures()
        if args.steps:
            out = router.route_plan(args.steps, top_k=args.top_k, mode=args.mode, log_trace=True)
        elif args.query:
            out = router.route(args.query, top_k=args.top_k, mode=args.mode, log_trace=True)
        else:
            p_search.error("Provide a query or at least one --step")
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "read":
        if not cfg.db_path.exists():
            router.sync_index(with_embeddings=False)
        else:
            router.load_memory_structures()
        out = router.read_skill(args.slug, max_chars=args.max_chars)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "status":
        if args.sync or not cfg.db_path.exists():
            sync_out = router.sync_index(with_embeddings=cfg.use_ollama, embed_timeout=5.0)
            print(json.dumps({"sync": sync_out, "status": router.status()}, ensure_ascii=False, indent=2))
        else:
            router.load_memory_structures()
            print(json.dumps(router.status(), ensure_ascii=False, indent=2))
        return 0

    return 1
