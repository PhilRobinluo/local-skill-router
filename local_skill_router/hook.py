"""Deterministic prompt-hook bridge for Antigravity (PreInvocation) and Claude Code (UserPromptSubmit)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .config import RouterConfig
from .parser import clean_card_text
from .router import SkillRouter, is_trivial_ack

_USER_REQUEST_RE = re.compile(r"<user_request>\s*(.*?)\s*</user_request>", re.DOTALL | re.IGNORECASE)
_STRIP_BLOCKS_RE = re.compile(
    r"<(?:t3_code_instructions|runtime_info|workspace_folders|ADDITIONAL_METADATA|SYSTEM_MESSAGE|CONTEXT_SUMMARY)>"
    r".*?</(?:t3_code_instructions|runtime_info|workspace_folders|ADDITIONAL_METADATA|SYSTEM_MESSAGE|CONTEXT_SUMMARY)>",
    re.DOTALL | re.IGNORECASE,
)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_ORCA_PREAMBLE_RE = re.compile(
    r"^\s*\[(?:Orca:|Orca rules update:|Your MEMORY\.md changed|Your SOUL\.md was updated)[^\]]*\]"
    r"(?:(?:\s*\n(?:Added|Removed|Changed|Updated):?)?\s*\n<<<\n.*?\n>>>)*"
    r"\s*",
    re.DOTALL,
)
_ORCA_SECTION_BEFORE_NEXT_RE = re.compile(
    r"^\s*\[(?:Orca rules update:|Your SOUL\.md was updated)[^\n]*\].*?(?=\n\s*\[(?:Orca:|Orca rules update:|Your MEMORY\.md|Your SOUL\.md))",
    re.DOTALL,
)
_WS_RE = re.compile(r"\s+")
_MEANINGFUL_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]+")

_DEEPEN_OR_STALL_CUES: tuple[str, ...] = (
    "还是不行",
    "没解决",
    "未解决",
    "不是一回事",
    "完全不是",
    "不对",
    "越改越",
    "卡住",
    "打转",
    "展开",
    "再深入",
    "更深",
    "换个思路",
    "重新梳理",
    "彻底排查",
    "为什么还",
    "怎么又",
    "怎么还",
    "多轮",
    "根因",
    "still failing",
    "still broken",
    "doesn't work",
    "not working",
    "dig deeper",
    "deep dive",
)

_TIER_LABELS: dict[str, str] = {
    "workflow": "工作流",
    "owned-core": "核心Skill",
    "owned": "自有Skill",
    "vendor-suite": "扩展Skill",
}


def extract_user_prompt(raw_text: str) -> str:
    """Strip host instruction wrappers (e.g. T3 Code XML blocks, Orca/Memory preambles) and return clean user text."""
    text = str(raw_text or "").strip()
    if not text:
        return ""
    matches = _USER_REQUEST_RE.findall(text)
    if matches:
        text = matches[-1].strip()
    else:
        text = _STRIP_BLOCKS_RE.sub(" ", text)
    # Strip stacked leading Orca / SOUL.md / MEMORY.md system preambles (keep the real user message beneath)
    for _ in range(12):
        nxt = _ORCA_SECTION_BEFORE_NEXT_RE.sub("", text, count=1)
        if nxt != text:
            text = nxt.lstrip()
            continue
        nxt = _ORCA_PREAMBLE_RE.sub("", text, count=1)
        if nxt == text:
            break
        text = nxt
    text = _MD_IMAGE_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    if len(text) > 700:
        text = f"{text[:420].strip()} ... {text[-260:].strip()}"
    return text


_AUTOMATED_PREFIXES: tuple[str, ...] = (
    "[t3 code:",
    "[autoloop_dispatch]",
    "[autoloop_",
    "[orca: you are in your first run",
    "you are working inside orca, a multi-agent ide. you are a dispatched worker.",
    "orca restarted. resume the original unfinished user task",
    "tidy-up: tidy your memory using your chats",
    "your owner gave no goal for it yet.",
    "update on pull request #",
    "context handoff (",
    "delegated task ",
    "──── from: autoloop-bridge",
    "────",
    "[message] timestamp=",
    "[notice]",
    "[system]",
)


def is_automated_dispatch(raw_text: str, clean_prompt: str) -> bool:
    """Skip machine-generated scheduled tasks, inter-agent relays, PR watch updates, and autoloop dispatches."""
    for s in (clean_prompt, raw_text):
        low = (s or "").lstrip().lower()
        if any(low.startswith(p) for p in _AUTOMATED_PREFIXES):
            return True
        if "[autoloop_dispatch]" in low[:400] or "from: autoloop-bridge" in low[:260]:
            return True
        if "[t3 code: scheduled task" in low[:260] or "[t3 code: this message came through t3 code's tools" in low[:260]:
            return True
        if "[t3 code: the agent in t3 thread" in low[:260]:
            return True
        if "[orca: you are in your first run" in low[:300]:
            return True
    return False


def is_raw_console_paste(clean_prompt: str) -> bool:
    """Detect raw pasted backend/console form dumps (no question asked) to prevent false radar hits."""
    if not clean_prompt or "?" in clean_prompt or "？" in clean_prompt:
        return False
    ui_markers = (
        "付款资料 id", "付款账号 id", "正在加载 google play 管理中心",
        "选择要与此账号或交易相关联的支付资料", "添加新的电汇详细信息",
        "声明您的交易者身份", "chevron_right",
    )
    low = clean_prompt.lower()
    hits = sum(1 for m in ui_markers if m in low)
    return hits >= 2 or (hits >= 1 and len(clean_prompt) >= 60 and not any(q in clean_prompt for q in ("怎么", "如何", "为啥", "为什么", "建议", "帮我", "应该", "有没有")))


def is_hook_skippable(clean_prompt: str, raw_text: str = "") -> bool:
    """Fast <1ms pre-filter before touching SQLite/embeddings."""
    if is_automated_dispatch(raw_text, clean_prompt):
        return True
    if not clean_prompt or is_trivial_ack(clean_prompt) or is_raw_console_paste(clean_prompt):
        return True
    meaningful = "".join(_MEANINGFUL_RE.findall(clean_prompt))
    if len(meaningful) < 8:
        return True
    return False


def has_deepen_or_stall_cue(clean_prompt: str) -> bool:
    low = clean_prompt.lower()
    return any(cue in low for cue in _DEEPEN_OR_STALL_CUES)


def _load_hook_state(state_path: Path) -> dict[str, dict[str, Any]]:
    if not state_path.exists():
        return {}
    try:
        raw = json.loads(state_path.read_text("utf-8", "ignore"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_hook_state(state_path: Path, state: dict[str, dict[str, Any]]) -> None:
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        # Trim to 200 most recent conversations
        if len(state) > 200:
            items = sorted(state.items(), key=lambda kv: float(kv[1].get("ts", 0.0)), reverse=True)[:200]
            state = dict(items)
        tmp = state_path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(state_path)
    except Exception:
        pass


def _short_summary(item: dict[str, Any]) -> str:
    scn = str(item.get("short_cn") or "").strip()
    if scn:
        return scn[:48]
    desc = clean_card_text(str(item.get("description") or ""))
    return desc[:54]


def _format_radar_message(
    primary_item: dict[str, Any] | None,
    suggested_item: dict[str, Any] | None,
    *,
    is_multiturn_deepen: bool = False,
) -> str:
    lines: list[str] = []
    if is_multiturn_deepen:
        lines.append(
            "[skill-router 实时雷达｜多轮深化/破局信号] 本地索引命中候选武器"
            "（仅供判断，不相关则静默忽略，严禁生搬硬套）："
        )
    else:
        lines.append(
            "[skill-router 实时雷达] 本地索引命中候选武器"
            "（仅供判断，不相关则静默忽略，严禁生搬硬套）："
        )

    if primary_item:
        tier_lbl = _TIER_LABELS.get(str(primary_item.get("tier") or ""), "Skill")
        summary = _short_summary(primary_item)
        p_path = primary_item.get("path", "")
        lines.append(f"- 主匹配：{primary_item['slug']}（{tier_lbl}｜{summary}）→ file://{p_path}")

    if suggested_item and (not primary_item or suggested_item.get("slug") != primary_item.get("slug")):
        tier_lbl = _TIER_LABELS.get(str(suggested_item.get("tier") or ""), "Skill")
        summary = _short_summary(suggested_item)
        s_path = suggested_item.get("path", "")
        lines.append(f"- 顺带可选：{suggested_item['slug']}（{tier_lbl}｜{summary}）→ file://{s_path}")

    if is_multiturn_deepen:
        lines.append(
            "建议动作：若直接切入最合适，先 skill_read 后按其执行；否则请在正文末尾用 1 句自然人话主动提议是否切换上述高阶 Skill/工作流跑一轮，"
            "并在冒泡行附 `｜顺带可选：[slug](file://<path>)（≤18字说明多带来什么）`。"
        )
    else:
        lines.append(
            "建议动作：若正合当前任务，请先 skill_read 后按其执行；若先给轻回答或正在讨论/规划，"
            "请在冒泡行补 `｜顺带可选：[slug](file://<path>)（≤18字说明多带来什么）`（或正文尾用 1 句人话提议）；不相关则静默忽略。"
        )
    return "\n".join(lines)


def build_hook_response(
    payload: dict[str, Any],
    cfg: RouterConfig,
    *,
    fmt: str = "agy",
    router: SkillRouter | None = None,
    dense_timeout: float = 1.8,
    llm_timeout: float = 3.5,
) -> dict[str, Any]:
    """Evaluate one prompt-hook payload and return host-formatted JSON dict ({} when silent)."""
    if not isinstance(payload, dict):
        return {}

    raw_prompt = (
        payload.get("lastUserInput")
        or payload.get("prompt")
        or payload.get("user_prompt")
        or ""
    )
    clean_prompt = extract_user_prompt(str(raw_prompt))
    if is_hook_skippable(clean_prompt, str(raw_prompt)):
        return {}

    conv_id = str(payload.get("conversationId") or payload.get("session_id") or payload.get("sessionId") or "").strip()
    prompt_hash = hashlib.sha256(clean_prompt.encode("utf-8", "ignore")).hexdigest()[:16]
    turn_count = 1

    if conv_id:
        state_path = cfg.data_dir / "hook_state.json"
        state = _load_hook_state(state_path)
        prev = state.get(conv_id) or {}
        if prev.get("last_hash") == prompt_hash:
            return {}
        turn_count = int(prev.get("turns") or 0) + 1
        state[conv_id] = {"last_hash": prompt_hash, "turns": turn_count, "ts": round(time.time(), 1)}
        _save_hook_state(state_path, state)

    rt = router or SkillRouter(cfg)
    if not rt.records:
        if not cfg.db_path.exists():
            return {}
        rt.load_memory_structures()
        if not rt.records:
            return {}

    res = rt.route(
        query=clean_prompt,
        top_k=3,
        mode="auto",
        dense_timeout=dense_timeout,
        llm_timeout=llm_timeout,
        log_trace=True,
        via="hook",
    )

    dec = res.get("decision") or {}
    zone = str(dec.get("zone") or "")
    conf = float(dec.get("confidence", 1.0))
    top_cos = float(dec.get("top_cos", 0.0))

    primary_slug = str(res.get("primary") or "NONE")
    results = res.get("results") or []
    primary_item: dict[str, Any] | None = None
    if primary_slug != "NONE" and results:
        cand = results[0]
        if not cand.get("restricted"):
            if zone in {"stage0_bm25_3ms_accept", "zone3_hot_accept", "bm25_only"}:
                primary_item = cand
            elif zone == "zone2_llm_arbiter":
                if conf >= 0.65 and (top_cos == 0.0 or top_cos >= 0.51):
                    primary_item = cand

    suggested_item: dict[str, Any] | None = None
    raw_sug = res.get("suggested")
    if isinstance(raw_sug, dict) and raw_sug.get("slug"):
        if primary_slug != "NONE" and primary_item is None:
            # Primary failed hook quality gate; only keep an explicit workflow_upgrade if any
            if raw_sug.get("reason") == "workflow_upgrade":
                suggested_item = raw_sug
        else:
            suggested_item = raw_sug

    if primary_item is None and suggested_item is None:
        return {}

    is_deepen = (turn_count >= 2) and has_deepen_or_stall_cue(clean_prompt)
    msg = _format_radar_message(primary_item, suggested_item, is_multiturn_deepen=is_deepen)

    if fmt == "claude":
        return {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": msg,
            }
        }
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": msg,
                }
            }
        ]
    }


def run_hook_cli(cfg: RouterConfig, *, fmt: str = "agy", dense_timeout: float = 1.8, llm_timeout: float = 3.5) -> int:
    """Read hook JSON from stdin, write response JSON to stdout, never fail non-zero."""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        out = build_hook_response(
            payload,
            cfg,
            fmt=fmt,
            dense_timeout=dense_timeout,
            llm_timeout=llm_timeout,
        )
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        sys.stdout.write("{}\n")
        sys.stdout.flush()
    return 0
