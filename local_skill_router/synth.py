"""Blind offline incremental Synthetic Query / HyDE builder for sparse BM25 recall.

Reads ONLY local SKILL.md fields stored in index.sqlite (zero evaluation leakage).
Generates 4-5 colloquial user utterances + a <=35-char concise summary per skill,
keyed by SKILL.md sha256 so subsequent runs only process newly added or edited skills.

Why BM25-only (never stuffed into dense vectors)?
  Autoresearch (EXP-05 vs EXP-09) demonstrated that feeding synthetic queries into
  sparse BM25 lifts Hit@3 by +3.75% (protected by IDF), whereas injecting them into
  single dense embeddings causes semantic smearing and raises negative-query cosine noise.
"""

from __future__ import annotations

import concurrent.futures
import json
import sqlite3
import time
import urllib.request
from typing import Any

from .config import RouterConfig


def _resolve_model(config: RouterConfig) -> str:
    if config.llm_model:
        return config.llm_model
    req = urllib.request.Request(f"{config.llm_url.rstrip('/')}/models")
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        data = json.loads(resp.read().decode("utf-8", "ignore"))
    for m in data.get("data", []):
        mid = str(m.get("id") or "")
        if mid and "embed" not in mid.lower():
            return mid
    raise RuntimeError(f"No chat model available at {config.llm_url}/models")


def _generate_one(config: RouterConfig, model_id: str, row: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    slug, sha, name, desc, headings, snippet, anti = row
    prompt = (
        f"Skill名称: {slug} ({name})\n"
        f"简介: {desc[:450]}\n"
        f"章节: {headings[:180]}\n"
        f"摘录: {snippet[:350]}\n"
        f"限制: {anti[:120]}"
    )
    if config.prompt_lang == "en":
        sys_prompt = (
            "You are a search-index enrichment expert. Given an AI Skill specification, output:\n"
            "1. short_cn: one ultra-concise summary (<=60 chars) capturing its unique purpose & specific tools;\n"
            "2. queries: 4-5 natural everyday user requests that would trigger this skill using plain synonyms "
            "and real task phrasing rather than copying the slug verbatim."
        )
    else:
        sys_prompt = (
            "你是中文搜索索引优化专家。根据给定的 AI Skill 说明，生成：\n"
            "1. short_cn：用一句极简中文（≤35字）概括它的独特用途与专属工具/场景；\n"
            "2. queries：4~5条真实中文用户在日常对话里会随口说出的大白话需求句"
            "（尽量不直接照搬英文技能名，多用同义口语词、具体场景和痛点词，如果原Skill是英文的务必翻译成自然中文场景词）。"
        )

    payload = {
        "model": model_id,
        "temperature": 0.2,
        "max_tokens": 360,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "synth_queries",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "short_cn": {"type": "string"},
                        "queries": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 4,
                            "maxItems": 5,
                        },
                    },
                    "required": ["short_cn", "queries"],
                    "additionalProperties": False,
                },
            },
        },
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        f"{config.llm_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25.0) as resp:
        body = json.loads(resp.read().decode("utf-8", "ignore"))
    parsed = json.loads(body["choices"][0]["message"].get("content") or "{}")
    return slug, {
        "sha256": sha,
        "short_cn": str(parsed.get("short_cn") or "")[:80],
        "queries": [str(q)[:80] for q in (parsed.get("queries") or [])[:5]],
    }


def build_synthetic_queries(
    config: RouterConfig,
    workers: int = 4,
    force: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    """Incrementally enrich skills in index.sqlite with blind synthetic queries."""
    config.synth_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, Any] = {}
    if not force and config.synth_path.exists():
        try:
            cache = json.loads(config.synth_path.read_text("utf-8"))
        except Exception:
            cache = {}

    with sqlite3.connect(config.db_path) as conn:
        rows = conn.execute(
            "SELECT slug, sha256, name, description, headings, body_snippet, anti_triggers FROM skills ORDER BY slug"
        ).fetchall()

    # Prune deleted skills from cache
    live_slugs = {r[0] for r in rows}
    cache = {k: v for k, v in cache.items() if k in live_slugs}

    todo = [r for r in rows if force or cache.get(r[0], {}).get("sha256") != r[1]]
    if not todo:
        config.synth_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "total": len(rows),
            "cached": len(rows),
            "generated": 0,
            "errors": 0,
            "synth_path": str(config.synth_path),
        }

    model_id = _resolve_model(config)
    t0 = time.perf_counter()
    done = 0
    errors = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_generate_one, config, model_id, r): r[0] for r in todo}
        for fut in concurrent.futures.as_completed(futs):
            slug = futs[fut]
            try:
                k, val = fut.result()
                cache[k] = val
                done += 1
            except Exception as e:
                errors += 1
                if progress and errors <= 5:
                    print(f"[synth] ERR {slug}: {e}", flush=True)
            if (done + errors) % 25 == 0 or (done + errors) == len(todo):
                config.synth_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                if progress:
                    dt = time.perf_counter() - t0
                    rate = (done + errors) / max(dt, 0.1)
                    print(
                        f"[synth] {done}/{len(todo)} ok, {errors} err, {dt:.1f}s ({rate:.1f} skills/s)",
                        flush=True,
                    )

    config.synth_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "total": len(rows),
        "cached": len(rows) - len(todo),
        "generated": done,
        "errors": errors,
        "model": model_id,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "synth_path": str(config.synth_path),
    }
