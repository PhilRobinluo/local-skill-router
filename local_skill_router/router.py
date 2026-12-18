"""Core 4-stage local Skill Router engine (EXP-17 Hybrid Cascade + EXP-16 0-Ollama + 3-state FMEA)."""

from __future__ import annotations

import json
import math
import operator
import re
import sqlite3
import struct
import time
import urllib.parse
import urllib.request
from array import array
from pathlib import Path
from typing import Any

from .bm25 import BM25Index
from .config import RouterConfig, is_slug_blocked
from .http_client import PersistentJsonClient
from .parser import (
    SkillRecord,
    clean_card_text,
    classify_tier,
    detect_vendor_prefixes,
    discover_skill_files,
    discover_workflow_files,
    load_core_slugs,
    parse_skill_md,
    parse_workflow_json,
    vendor_group,
    workflow_mtime,
)
from .tokenizer import is_mostly_english, tokenize_weighted

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except Exception:
    np = None
    HAS_NUMPY = False


def pack_vec(vec: list[float]) -> bytes:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    normed = [v / norm for v in vec]
    return struct.pack(f"<{len(normed)}f", *normed)


def unpack_vec_array(blob: bytes) -> array:
    arr = array("f")
    arr.frombytes(blob)
    return arr


def _normalize_list(vec: list[float]) -> array:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return array("f", (v / norm for v in vec))


_TRIVIAL_ACK_EXACT: frozenset[str] = frozenset(
    {
        "好",
        "好的",
        "好呀",
        "好吧",
        "好嘞",
        "行",
        "行吧",
        "可以",
        "可以的",
        "收到",
        "明白",
        "明白了",
        "了解",
        "知道了",
        "嗯",
        "嗯嗯",
        "哦",
        "喔",
        "是的",
        "对",
        "对的",
        "没错",
        "是的呢",
        "不是",
        "不用",
        "不用了",
        "算了",
        "先这样",
        "试一下",
        "试试",
        "试试看",
        "测一下",
        "继续",
        "继续吧",
        "继续干活",
        "开始",
        "开始吧",
        "干吧",
        "做吧",
        "落地吧",
        "看看",
        "看一下",
        "然后呢",
        "还有吗",
        "在哪呢",
        "搞定",
        "谢谢",
        "感谢",
        "辛苦了",
        "ok",
        "okay",
        "yes",
        "yep",
        "yeah",
        "no",
        "nope",
        "sure",
        "thanks",
        "thank you",
        "thx",
        "go",
        "go ahead",
        "continue",
        "proceed",
        "hi",
        "hello",
        "hey",
        "你好",
        "在吗",
    }
)
_STRIP_PUNCT_RE = re.compile(r"[\s,，.。!！?？~～、；;：:\"'`（）()\[\]【】\-—]+")


def is_trivial_ack(query: str) -> bool:
    """Return True for pure conversational acks, greetings, or slash commands."""
    s = (query or "").strip()
    if not s:
        return True
    if s.startswith("/"):
        return True
    norm = _STRIP_PUNCT_RE.sub("", s).lower()
    if not norm:
        return True
    if norm in _TRIVIAL_ACK_EXACT:
        return True
    norm_spaced = re.sub(r"\s+", " ", s.strip(".,!?。！？~～，、 ")).lower()
    if norm_spaced in _TRIVIAL_ACK_EXACT:
        return True
    return False


class SkillRouter:
    """Production 4-stage local Skill Router with incremental SQLite index and 3-state FMEA."""

    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig.from_env()
        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

        self.ollama_http = PersistentJsonClient(self.config.ollama_url)
        self.llm_http = PersistentJsonClient(self.config.llm_url)

        self.records: list[SkillRecord] = []
        self.slug_to_idx: dict[str, int] = {}
        self.bm25: BM25Index | None = None
        self.meta_matrix: Any = None
        self.meta_arrays: list[array | None] = []
        self.active_vendor_prefixes: tuple[str, ...] = self.config.vendor_prefixes
        self._resolved_llm: str | None = self.config.llm_model or None
        self._last_dir_sig: tuple[float, ...] = ()
        self._last_refresh_ts: float = 0.0

    def _init_db(self) -> None:
        with sqlite3.connect(self.config.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS skills (
                    slug TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    sha256 TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    restricted INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    anti_triggers TEXT NOT NULL,
                    headings TEXT NOT NULL,
                    body_snippet TEXT NOT NULL,
                    meta_vec BLOB
                )
                """
            )
            conn.commit()

    def _dir_signature(self) -> tuple[float, ...]:
        sig: list[float] = []
        for d in (*self.config.skills_dirs, *self.config.workflows_dirs):
            try:
                sig.append(d.stat().st_mtime)
            except OSError:
                sig.append(0.0)
        if self.config.synth_path.exists():
            try:
                sig.append(self.config.synth_path.stat().st_mtime)
            except OSError:
                sig.append(0.0)
        if self.config.blocklist_path.exists():
            try:
                sig.append(self.config.blocklist_path.stat().st_mtime)
            except OSError:
                sig.append(0.0)
        return tuple(sig)

    def _embed_batch_ollama(self, texts: list[str], timeout: float = 20.0) -> list[list[float]]:
        if not texts:
            return []
        data = self.ollama_http.post(
            "/api/embed",
            {
                "model": self.config.embed_model,
                "input": texts,
                "truncate": True,
                "keep_alive": self.config.ollama_keep_alive,
            },
            timeout=timeout,
        )
        embs = data.get("embeddings")
        if not isinstance(embs, list) or len(embs) != len(texts):
            raise RuntimeError(
                f"Unexpected Ollama embed response: len={len(embs) if isinstance(embs, list) else 'none'}"
            )
        return embs

    def sync_index(
        self,
        with_embeddings: bool | None = None,
        batch_size: int = 24,
        embed_timeout: float = 20.0,
    ) -> dict[str, Any]:
        """Incrementally sync `<skills_dir>/*/SKILL.md` and `<workflows_dir>/*/workflow.json` into SQLite."""
        t0 = time.perf_counter()
        want_embed = self.config.use_ollama if with_embeddings is None else with_embeddings
        core_slugs = load_core_slugs(self.config.packs_dir, self.config.core_skills)
        skill_files = discover_skill_files(self.config.skills_dirs)
        workflow_files = discover_workflow_files(self.config.workflows_dirs)
        vendor_prefixes = detect_vendor_prefixes(
            list(skill_files.keys()),
            configured_prefixes=self.config.vendor_prefixes,
            min_cluster=self.config.auto_vendor_min_count,
        )
        self.active_vendor_prefixes = vendor_prefixes

        blocked_slugs = self.config.effective_blocked_slugs()
        disk_entries: dict[str, tuple[str, Path]] = {
            slug: ("skill", p) for slug, p in skill_files.items() if not is_slug_blocked(slug, blocked_slugs)
        }
        for slug, p in workflow_files.items():
            if slug not in disk_entries and not is_slug_blocked(slug, blocked_slugs):
                disk_entries[slug] = ("workflow", p)

        parsed_count = 0
        removed_count = 0
        embedded_count = 0
        embed_error: str | None = None

        with sqlite3.connect(self.config.db_path) as conn:
            existing = {
                row[0]: (row[1], row[2], row[3] is not None, row[4])
                for row in conn.execute("SELECT slug, mtime, sha256, meta_vec, tier FROM skills")
            }

            removed = [s for s in existing if s not in disk_entries]
            if removed:
                conn.executemany("DELETE FROM skills WHERE slug = ?", [(s,) for s in removed])
                removed_count = len(removed)

            to_upsert: list[SkillRecord] = []
            tier_updates: list[tuple[str, str]] = []
            for slug, (kind, fpath) in disk_entries.items():
                cur_mtime = workflow_mtime(fpath) if kind == "workflow" else fpath.stat().st_mtime
                ex = existing.get(slug)
                new_tier = "workflow" if kind == "workflow" else classify_tier(slug, core_slugs, vendor_prefixes)
                if ex and abs(ex[0] - cur_mtime) < 1e-6:
                    if ex[3] != new_tier:
                        tier_updates.append((new_tier, slug))
                    continue
                rec = parse_workflow_json(fpath) if kind == "workflow" else parse_skill_md(fpath, core_slugs, vendor_prefixes)
                if ex and ex[1] == rec.sha256:
                    conn.execute(
                        "UPDATE skills SET path=?, mtime=?, tier=?, restricted=? WHERE slug=?",
                        (rec.path, rec.mtime, rec.tier, int(rec.restricted), slug),
                    )
                    continue
                to_upsert.append(rec)

            if tier_updates:
                conn.executemany("UPDATE skills SET tier=? WHERE slug=?", tier_updates)

            for rec in to_upsert:
                conn.execute(
                    """
                    INSERT INTO skills (
                        slug, path, mtime, sha256, tier, restricted, name,
                        description, anti_triggers, headings, body_snippet, meta_vec
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    ON CONFLICT(slug) DO UPDATE SET
                        path=excluded.path, mtime=excluded.mtime, sha256=excluded.sha256,
                        tier=excluded.tier, restricted=excluded.restricted, name=excluded.name,
                        description=excluded.description, anti_triggers=excluded.anti_triggers,
                        headings=excluded.headings, body_snippet=excluded.body_snippet,
                        meta_vec=NULL
                    """,
                    (
                        rec.slug,
                        rec.path,
                        rec.mtime,
                        rec.sha256,
                        rec.tier,
                        int(rec.restricted),
                        rec.name,
                        rec.description,
                        rec.anti_triggers,
                        rec.headings,
                        rec.body_snippet,
                    ),
                )
            parsed_count = len(to_upsert)
            conn.commit()

            if want_embed:
                missing = conn.execute(
                    "SELECT slug, name, description FROM skills WHERE meta_vec IS NULL ORDER BY slug"
                ).fetchall()
                if missing:
                    try:
                        for i in range(0, len(missing), batch_size):
                            chunk = missing[i : i + batch_size]
                            meta_texts = [f"{r[0]} | {r[1]}\n{r[2][:700]}" for r in chunk]
                            vecs = self._embed_batch_ollama(meta_texts, timeout=embed_timeout)
                            for r, mv in zip(chunk, vecs):
                                conn.execute(
                                    "UPDATE skills SET meta_vec=? WHERE slug=?",
                                    (pack_vec(mv), r[0]),
                                )
                            embedded_count += len(chunk)
                            conn.commit()
                    except Exception as e:
                        embed_error = f"{type(e).__name__}: {e}"

        self.load_memory_structures()
        self._last_dir_sig = self._dir_signature()
        self._last_refresh_ts = time.monotonic()

        return {
            "total_skills": len(self.records),
            "workflows_count": sum(1 for r in self.records if r.tier == "workflow"),
            "parsed_updated": parsed_count,
            "removed": removed_count,
            "embedded_new": embedded_count,
            "embed_error": embed_error,
            "synth_enriched": sum(1 for r in self.records if r.synth_queries or r.short_cn),
            "vendor_prefixes_count": len(self.active_vendor_prefixes),
            "numpy_accel": HAS_NUMPY,
            "db_path": str(self.config.db_path),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def load_memory_structures(self) -> dict[str, Any]:
        """Load SQLite records + blind synthetic query cache into in-memory BM25 & dense matrix."""
        with sqlite3.connect(self.config.db_path) as conn:
            rows = conn.execute(
                """
                SELECT slug, path, mtime, sha256, tier, restricted, name,
                       description, anti_triggers, headings, body_snippet, meta_vec
                FROM skills ORDER BY slug
                """
            ).fetchall()

        synth_map: dict[str, Any] = {}
        if self.config.synth_path.exists():
            try:
                synth_map = json.loads(self.config.synth_path.read_text("utf-8"))
            except Exception:
                synth_map = {}

        slugs = [r[0] for r in rows]
        self.active_vendor_prefixes = detect_vendor_prefixes(
            slugs,
            configured_prefixes=self.config.vendor_prefixes,
            min_cluster=self.config.auto_vendor_min_count,
        )

        self.records = []
        for r in rows:
            sdata = synth_map.get(r[0]) or {}
            self.records.append(
                SkillRecord(
                    slug=r[0],
                    path=r[1],
                    mtime=float(r[2]),
                    sha256=r[3],
                    tier=r[4],
                    restricted=bool(r[5]),
                    name=r[6],
                    description=r[7],
                    anti_triggers=r[8],
                    headings=r[9],
                    body_snippet=r[10],
                    short_cn=str(sdata.get("short_cn") or ""),
                    synth_queries=" ".join(str(q) for q in (sdata.get("queries") or [])),
                    meta_vec=r[11],
                )
            )
        self.slug_to_idx = {rec.slug: i for i, rec in enumerate(self.records)}
        self.bm25 = BM25Index(self.records)

        self.meta_matrix = None
        self.meta_arrays = []
        first_vec = next((r.meta_vec for r in self.records if r.meta_vec), None)
        if first_vec:
            dim = len(first_vec) // 4
            if HAS_NUMPY:
                mat = np.zeros((len(self.records), dim), dtype=np.float32)
                for i, rec in enumerate(self.records):
                    if rec.meta_vec and len(rec.meta_vec) == dim * 4:
                        mat[i] = np.frombuffer(rec.meta_vec, dtype=np.float32)
                self.meta_matrix = mat
            else:
                self.meta_arrays = [
                    unpack_vec_array(rec.meta_vec) if (rec.meta_vec and len(rec.meta_vec) == dim * 4) else None
                    for rec in self.records
                ]

        return {
            "total_skills": len(self.records),
            "embedded": sum(1 for r in self.records if r.meta_vec is not None),
            "synth_enriched": sum(1 for r in self.records if r.synth_queries or r.short_cn),
            "uses_ollama": self.config.use_ollama,
            "numpy_accel": HAS_NUMPY,
        }

    def maybe_refresh(self) -> None:
        """Debounced freshness check for long-lived MCP servers."""
        if not self.records:
            self.sync_index(with_embeddings=self.config.use_ollama, embed_timeout=3.0)
            return
        if self.config.auto_refresh_sec <= 0:
            return
        now = time.monotonic()
        if now - self._last_refresh_ts < self.config.auto_refresh_sec:
            return
        self._last_refresh_ts = now
        sig = self._dir_signature()
        if sig != self._last_dir_sig:
            self.sync_index(with_embeddings=self.config.use_ollama, embed_timeout=5.0)

    def _has_dense_vectors(self) -> bool:
        if HAS_NUMPY:
            return self.meta_matrix is not None
        return any(v is not None for v in self.meta_arrays)

    def _dense_search(self, query: str, top_k: int = 60, timeout: float = 3.0) -> list[tuple[int, float]]:
        data = self.ollama_http.post(
            "/api/embed",
            {
                "model": self.config.embed_model,
                "input": [query],
                "truncate": True,
                "keep_alive": self.config.ollama_keep_alive,
            },
            timeout=timeout,
        )
        raw_vec = data["embeddings"][0]
        if HAS_NUMPY and self.meta_matrix is not None:
            qv = np.asarray(raw_vec, dtype=np.float32)
            norm = float(np.linalg.norm(qv)) or 1.0
            qv = qv / norm
            sims = self.meta_matrix @ qv
            k = min(top_k, len(sims))
            if k <= 0:
                return []
            top_idx = np.argpartition(sims, -k)[-k:]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            return [(int(i), float(sims[i])) for i in top_idx]

        # Zero-dependency pure-Python fallback
        qv_arr = _normalize_list(raw_vec)
        scored: list[tuple[int, float]] = []
        for idx, vec in enumerate(self.meta_arrays):
            if vec is not None:
                scored.append((idx, float(sum(map(operator.mul, vec, qv_arr)))))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def _format_cand(self, rec: SkillRecord, score: float) -> dict[str, Any]:
        return {
            "slug": rec.slug,
            "name": rec.name,
            "tier": rec.tier,
            "restricted": rec.restricted,
            "score": round(score, 6),
            "description": rec.description[:220],
            "short_cn": rec.short_cn,
            "anti_triggers": rec.anti_triggers[:120],
            "path": rec.path,
        }

    def _recall(
        self,
        query: str,
        bm25_hits: list[tuple[int, float]],
        top_k: int = 10,
        use_dense: bool = True,
        dense_timeout: float = 3.0,
    ) -> dict[str, Any]:
        dense_hits: list[tuple[int, float]] = []
        degraded_dense = False
        top_cos = 0.0
        cos_margin = 0.0

        if use_dense and self._has_dense_vectors():
            try:
                dense_hits = self._dense_search(query, top_k=60, timeout=dense_timeout)
                if dense_hits:
                    top_cos = dense_hits[0][1]
                    cos_margin = top_cos - (dense_hits[1][1] if len(dense_hits) > 1 else 0.0)
            except Exception:
                degraded_dense = True

        rrf_k = 20.0
        bm_rank = {idx: r + 1 for r, (idx, _) in enumerate(bm25_hits)}
        dn_rank = {idx: r + 1 for r, (idx, _) in enumerate(dense_hits)}
        pool = set(bm_rank) | set(dn_rank)

        fused: list[tuple[int, float]] = []
        for idx in pool:
            s = 0.0
            if idx in bm_rank:
                s += 1.05 / (rrf_k + bm_rank[idx])
            if idx in dn_rank:
                s += 1.00 / (rrf_k + dn_rank[idx])
            rec = self.records[idx]
            if rec.tier == "owned-core":
                s *= 1.06
            elif rec.tier == "workflow":
                s *= 1.04
            elif rec.tier == "vendor-suite":
                s *= 0.94
            if rec.restricted:
                s *= 0.55
            fused.append((idx, s))
        fused.sort(key=lambda x: -x[1])

        out: list[dict[str, Any]] = []
        vg_counts: dict[str, int] = {}
        for idx, sc in fused:
            rec = self.records[idx]
            vg = vendor_group(rec.slug, self.active_vendor_prefixes)
            if vg is not None:
                if vg_counts.get(vg, 0) >= self.config.max_per_vendor:
                    continue
                vg_counts[vg] = vg_counts.get(vg, 0) + 1
            out.append(self._format_cand(rec, sc))
            if len(out) >= top_k:
                break

        bm1_idx = bm25_hits[0][0] if bm25_hits else -1
        bm1_score = bm25_hits[0][1] if bm25_hits else 0.0
        bm_ratio = (bm1_score / bm25_hits[1][1]) if len(bm25_hits) >= 2 and bm25_hits[1][1] > 0 else 1.0
        dn1_idx = dense_hits[0][0] if dense_hits else -1

        return {
            "cands": out,
            "top_cos": top_cos,
            "cos_margin": cos_margin,
            "degraded_dense": degraded_dense,
            "unanimous": (bm1_idx >= 0 and bm1_idx == dn1_idx),
            "bm_ratio": bm_ratio,
            "unanimous_slug": self.records[bm1_idx].slug if (bm1_idx >= 0 and bm1_idx == dn1_idx) else "",
            "unanimous_restricted": self.records[bm1_idx].restricted if (bm1_idx >= 0 and bm1_idx == dn1_idx) else True,
        }

    def _fetch_lmstudio_loaded_chat_models(self, timeout: float = 0.8) -> list[str] | None:
        """Query LM Studio /api/v0/models to list ONLY already-loaded chat models (prevents JIT RAM spikes)."""
        parsed = urllib.parse.urlsplit(str(self.config.llm_url or ""))
        if not parsed.netloc:
            return None
        origin = f"{parsed.scheme or 'http'}://{parsed.netloc}"
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(f"{origin}/api/v0/models", method="GET")
            with opener.open(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) != 200:
                    return None
                payload = json.loads(resp.read().decode("utf-8", "ignore"))
            rows = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                return None
            loaded: list[str] = []
            for item in rows:
                if not isinstance(item, dict):
                    continue
                if item.get("state") != "loaded":
                    continue
                if str(item.get("type") or "").lower() == "embeddings":
                    continue
                mid = str(item.get("id") or "").strip()
                if mid and "embed" not in mid.lower():
                    loaded.append(mid)
            return loaded
        except Exception:
            return None

    def _resolve_llm_model(self) -> str:
        # Guard against LM Studio JIT cold-loading giant unloaded models into RAM.
        loaded = self._fetch_lmstudio_loaded_chat_models(timeout=0.8)
        if loaded is not None:
            pinned = (self.config.llm_model or "").strip()
            if pinned:
                if pinned in loaded:
                    self._resolved_llm = pinned
                    return pinned
                if loaded:
                    # Never JIT cold-load an unloaded pinned model; safely reuse an already-loaded hot chat model.
                    self._resolved_llm = loaded[0]
                    return loaded[0]
                raise RuntimeError(
                    f"Pinned model {pinned!r} is not loaded in LM Studio (loaded={loaded}); refusing JIT cold-load"
                )
            if loaded:
                self._resolved_llm = loaded[0]
                return loaded[0]
            raise RuntimeError("No chat model loaded in LM Studio; refusing JIT cold-load")

        if self._resolved_llm:
            return self._resolved_llm
        data = self.llm_http.get("/models", timeout=3.0)
        for m in data.get("data", []):
            mid = str(m.get("id") or "")
            if mid and "embed" not in mid.lower():
                self._resolved_llm = mid
                return mid
        raise RuntimeError(f"No chat model loaded at {self.config.llm_url}/models")

    def _rerank_llm(self, query: str, cands: list[dict[str, Any]], timeout: float = 8.0) -> dict[str, Any]:
        top_cands = cands[:7]
        if not top_cands:
            return {"primary": "NONE", "confidence": 1.0}
        enum_choices = [c["slug"] for c in top_cands] + ["NONE"]

        if self.config.prompt_lang == "en":
            lines = [
                "Skill & Workflow router arbiter: pick the single best matching Skill or Workflow from candidates. "
                "For generic Q&A, coding fixes, debugging, regex, arithmetic, translation, concept explanations, or chitchat, pick NONE. "
                "Never pick [RESTRICTED] skills.",
                "Candidates:",
            ]
            for c in top_cands:
                if c["tier"] == "owned-core":
                    tag = "[CORE]"
                elif c["tier"] == "workflow":
                    tag = "[WORKFLOW]"
                elif c["tier"] == "owned":
                    tag = "[OWN]"
                else:
                    tag = "[EXT]"
                warn = "[RESTRICTED]" if c["restricted"] else ""
                raw_desc = clean_card_text(c["description"])
                card = raw_desc[:125]
                anti = f"|NO:{clean_card_text(c['anti_triggers'])[:50]}" if c["restricted"] else ""
                lines.append(f"- {c['slug']}{tag}{warn}: {card}{anti}")
            lines.append("- NONE: generic Q&A, concept explanation, debugging, simple coding, or chitchat")
            user_msg = f"User request: {query}"
        else:
            lines = [
                "Skill/工作流路由裁判：从候选选最匹配1个Skill或工作流，通用问答/改代码/报错/正则/算术/翻译/概念科普/闲聊(含概念讲解类)必选NONE；标[受限]禁选。",
                "候选：",
            ]
            for c in top_cands:
                if c["tier"] == "owned-core":
                    tag = "[核心]"
                elif c["tier"] == "workflow":
                    tag = "[工作流]"
                elif c["tier"] == "owned":
                    tag = "[自有]"
                else:
                    tag = "[外部]"
                warn = "[受限]" if c["restricted"] else ""
                raw_desc = clean_card_text(c["description"])
                if is_mostly_english(raw_desc) and c.get("short_cn"):
                    card = f"{c['short_cn']}({raw_desc[:50]})"
                else:
                    card = raw_desc[:118]
                anti = (
                    f"|禁:{clean_card_text(c['anti_triggers'])[:50]}"
                    if (c["restricted"] or "禁止" in c["anti_triggers"] or "拒绝" in c["anti_triggers"])
                    else ""
                )
                lines.append(f"- {c['slug']}{tag}{warn}: {card}{anti}")
            lines.append("- NONE: 通用问答/科普/报错/简单编码/闲聊")
            user_msg = f"用户请求：{query}"

        payload = {
            "model": self._resolve_llm_model(),
            "temperature": 0,
            "max_tokens": 30,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "pick",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "primary": {"type": "string", "enum": enum_choices},
                            "confidence": {"type": "number"},
                        },
                        "required": ["primary", "confidence"],
                        "additionalProperties": False,
                    },
                },
            },
            "messages": [
                {"role": "system", "content": "\n".join(lines)},
                {"role": "user", "content": user_msg},
            ],
        }
        body = self.llm_http.post("/chat/completions", payload, timeout=timeout)
        parsed = json.loads(body["choices"][0]["message"].get("content") or "{}")
        raw_primary = parsed.get("primary") or "NONE"
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
        primary = "NONE" if conf < 0.45 else raw_primary
        out_dec: dict[str, Any] = {"primary": primary, "confidence": round(conf, 4)}
        if primary == "NONE" and raw_primary != "NONE" and conf >= 0.25:
            out_dec["raw_primary"] = raw_primary
        return out_dec

    def _format_suggestion(self, c: dict[str, Any], reason: str, **extra: Any) -> dict[str, Any]:
        out: dict[str, Any] = {
            "slug": c["slug"],
            "tier": c.get("tier", ""),
            "path": c.get("path", ""),
            "short_cn": c.get("short_cn") or "",
            "description": c.get("description", "")[:120],
            "reason": reason,
        }
        out.update(extra)
        return out

    def _build_companion_suggestion(
        self,
        primary_slug: str,
        cands: list[dict[str, Any]],
        top_cos: float = 0.0,
        conf: float = 1.0,
    ) -> dict[str, Any] | None:
        """When primary != NONE, surface at most 1 non-restricted workflow or strong companion skill."""
        if not primary_slug or primary_slug == "NONE" or not cands:
            return None
        cmap = {c["slug"]: c for c in cands}
        primary_item = cmap.get(primary_slug)
        primary_score = float(primary_item.get("score", 0.0)) if primary_item else 0.0
        primary_vg = vendor_group(primary_slug, self.active_vendor_prefixes)

        others: list[dict[str, Any]] = []
        for c in cands[:5]:
            slug = c["slug"]
            if slug == primary_slug or c.get("restricted"):
                continue
            cand_vg = vendor_group(slug, self.active_vendor_prefixes)
            if primary_vg is not None and cand_vg == primary_vg:
                continue
            others.append(c)
        if not others:
            return None

        # Priority 1: Higher-leverage workflow in top 4 with genuinely competitive score
        for c in others[:3]:
            c_score = float(c.get("score", 0.0))
            if c.get("tier") == "workflow" and (primary_score <= 0.0 or c_score >= primary_score * 0.72):
                return self._format_suggestion(c, "workflow_upgrade", top_cos=round(top_cos, 4))

        # Priority 2: Owned-core companion in top 4 with competitive score
        for c in others[:3]:
            c_score = float(c.get("score", 0.0))
            if c.get("tier") == "owned-core" and (primary_score <= 0.0 or c_score >= primary_score * 0.68):
                return self._format_suggestion(c, "core_companion", top_cos=round(top_cos, 4))

        # Priority 3: Strong runner-up companion from a distinct capability family
        best = others[0]
        b_score = float(best.get("score", 0.0))
        if (primary_score <= 0.0 or b_score >= primary_score * 0.80) and (top_cos >= 0.54 or conf >= 0.70):
            return self._format_suggestion(best, "companion_upgrade", top_cos=round(top_cos, 4))
        return None

    def _build_suggestion(
        self,
        cands: list[dict[str, Any]],
        dec: dict[str, Any],
        top_cos: float,
        deg_dense: bool,
    ) -> dict[str, Any] | None:
        """Return at most 1 non-restricted suggestion (grey-zone near-miss or companion/workflow upgrade)."""
        primary = dec.get("primary") or "NONE"
        if primary != "NONE":
            return self._build_companion_suggestion(
                primary_slug=primary,
                cands=cands,
                top_cos=0.0 if deg_dense else top_cos,
                conf=float(dec.get("confidence", 1.0)),
            )

        cmap = {c["slug"]: c for c in cands}

        # Signal 1: LLM picked a skill/workflow with grey-zone confidence [0.25, 0.45)
        raw_p = dec.get("raw_primary")
        if raw_p and raw_p in cmap:
            if cmap[raw_p]["restricted"]:
                return None
            return self._format_suggestion(
                cmap[raw_p],
                "low_conf_near_miss",
                confidence=dec.get("confidence", 0.0),
                top_cos=round(top_cos, 4),
            )

        # Signal 2: Arbiter conservatively returned NONE, yet dense similarity is notably above negative baseline (>=0.55)
        if not deg_dense and top_cos >= 0.55:
            for c in cands:
                if not c["restricted"]:
                    return self._format_suggestion(
                        c,
                        "high_semantic_near_miss",
                        top_cos=round(top_cos, 4),
                    )
        return None

    def _log_trace(self, query: str, mode: str, result: dict[str, Any], via: str = "single") -> None:
        if not self.config.enable_trace:
            return
        try:
            self.config.trace_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "ts": round(time.time(), 3),
                "mode": mode,
                "via": via,
                "query": query[:200],
                "primary": result.get("primary", "NONE"),
                "suggested": (result.get("suggested") or {}).get("slug", ""),
                "zone": (result.get("decision") or {}).get("zone", ""),
                "top3": [r["slug"] for r in (result.get("results") or [])[:3]],
                "degraded": result.get("degraded") or [],
                "total_ms": result.get("total_ms", 0.0),
            }
            with self.config.trace_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def route_plan(
        self,
        steps: list[str],
        top_k: int = 3,
        mode: str = "auto",
        dense_timeout: float = 3.0,
        llm_timeout: float = 8.0,
        log_trace: bool = True,
    ) -> dict[str, Any]:
        """Plan-then-Route: route 1-5 decomposed solution steps and assemble a deduplicated skill combo."""
        if not self.records:
            self.load_memory_structures()
        t0 = time.perf_counter()
        clean_steps = [str(s).strip() for s in steps if str(s).strip()][:5]
        if not clean_steps:
            return {
                "mode": "plan",
                "steps": [],
                "recommended_combo": [],
                "suggested_extras": [],
                "total_ms": 0.0,
            }

        step_results: list[dict[str, Any]] = []
        combo: list[dict[str, Any]] = []
        combo_seen: set[str] = set()
        extras: list[dict[str, Any]] = []
        extras_seen: set[str] = set()

        for step_q in clean_steps:
            res = self.route(
                query=step_q,
                top_k=top_k,
                mode=mode,
                dense_timeout=dense_timeout,
                llm_timeout=llm_timeout,
                log_trace=False,
            )
            if log_trace:
                self._log_trace(step_q, res.get("mode", mode), res, via="plan")
            primary = res.get("primary", "NONE")
            sug = res.get("suggested")
            step_results.append(
                {
                    "step": step_q,
                    "primary": primary,
                    "suggested": sug,
                    "results": res.get("results", []),
                    "decision": res.get("decision", {}),
                    "degraded": res.get("degraded", []),
                    "total_ms": res.get("total_ms", 0.0),
                }
            )
            if primary != "NONE" and primary not in combo_seen:
                first_item = (res.get("results") or [{}])[0]
                combo.append(
                    {
                        "slug": primary,
                        "tier": first_item.get("tier", ""),
                        "short_cn": first_item.get("short_cn", ""),
                        "description": first_item.get("description", "")[:140],
                        "path": first_item.get("path", ""),
                        "for_step": step_q,
                    }
                )
                combo_seen.add(primary)
            if isinstance(sug, dict):
                s_slug = sug.get("slug", "")
                if s_slug and s_slug not in combo_seen and s_slug not in extras_seen:
                    extras.append({**sug, "for_step": step_q})
                    extras_seen.add(s_slug)

        return {
            "mode": "plan",
            "steps": step_results,
            "recommended_combo": combo,
            "suggested_extras": extras,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def route(
        self,
        query: str,
        top_k: int = 3,
        mode: str = "auto",
        dense_timeout: float = 3.0,
        llm_timeout: float = 8.0,
        log_trace: bool = True,
        via: str = "single",
    ) -> dict[str, Any]:
        """Route a user query through the 4-stage cascade (auto / hybrid / bm25_llm / bm25)."""
        if not self.records:
            self.load_memory_structures()

        t0 = time.perf_counter()
        degraded: list[str] = []
        top_k = max(1, min(int(top_k), 10))

        eff_mode = mode.strip().lower() or "auto"
        if eff_mode == "auto":
            if self.config.use_ollama and self.config.use_llm:
                eff_mode = "hybrid"
            elif self.config.use_llm:
                eff_mode = "bm25_llm"
            else:
                eff_mode = "bm25"

        if is_trivial_ack(query):
            out = {
                "query": query,
                "mode": eff_mode,
                "primary": "NONE",
                "results": [],
                "suggested": None,
                "decision": {
                    "primary": "NONE",
                    "fast_skipped": True,
                    "zone": "trivial_ack_reject",
                },
                "degraded": degraded,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if log_trace:
                self._log_trace(query, eff_mode, out, via=via)
            return out

        use_dense = eff_mode == "hybrid" and self.config.use_ollama
        use_llm = eff_mode in {"hybrid", "bm25_llm"} and self.config.use_llm

        # Stage 0: Bilingual BM25 (~3ms, 0 Ollama, 0 LLM)
        bm25_hits = self.bm25.search(query, top_k=60) if self.bm25 else []
        bm1_idx = bm25_hits[0][0] if bm25_hits else -1
        bm1_score = bm25_hits[0][1] if bm25_hits else 0.0
        bm_ratio = (bm1_score / bm25_hits[1][1]) if len(bm25_hits) >= 2 and bm25_hits[1][1] > 0 else 1.0
        q_weight_sum = max(1.0, sum(w for _, w in tokenize_weighted(query)))
        norm_bm1 = bm1_score / q_weight_sum

        if eff_mode == "bm25":
            rec_info = self._recall(query, bm25_hits=bm25_hits, top_k=top_k, use_dense=False)
            cands = [c for c in rec_info["cands"] if not c["restricted"]]
            p_slug = cands[0]["slug"] if cands else "NONE"
            sug = self._build_companion_suggestion(p_slug, cands, top_cos=0.0, conf=1.0) if p_slug != "NONE" else None
            out = {
                "query": query,
                "mode": eff_mode,
                "primary": p_slug,
                "results": cands[:top_k],
                "suggested": sug,
                "decision": {
                    "primary": p_slug,
                    "zone": "bm25_only",
                    "norm_bm1": round(norm_bm1, 3),
                    "bm_ratio": round(bm_ratio, 2),
                },
                "degraded": degraded,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if log_trace:
                self._log_trace(query, eff_mode, out, via=via)
            return out

        # Stage 0 Hot-Head Fast Accept (~50-59% of clear positive tasks, 0 GPU/LLM)
        if (
            bm1_idx >= 0
            and not self.records[bm1_idx].restricted
            and norm_bm1 >= 2.20
            and bm_ratio >= 1.45
        ):
            top_recs = []
            for idx, sc in bm25_hits[: max(8, top_k)]:
                rec = self.records[idx]
                if rec.restricted and idx != bm1_idx:
                    continue
                top_recs.append(self._format_cand(rec, sc))
            u_slug = self.records[bm1_idx].slug
            sug = self._build_companion_suggestion(u_slug, top_recs, top_cos=0.0, conf=1.0)
            out = {
                "query": query,
                "mode": eff_mode,
                "primary": u_slug,
                "results": top_recs[:top_k],
                "suggested": sug,
                "decision": {
                    "primary": u_slug,
                    "fast_accepted": True,
                    "zone": "stage0_bm25_3ms_accept",
                    "norm_bm1": round(norm_bm1, 3),
                    "bm_ratio": round(bm_ratio, 2),
                },
                "degraded": degraded,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if log_trace:
                self._log_trace(query, eff_mode, out, via=via)
            return out

        # Stage 1: Hybrid RRF Recall (+ optional Ollama bge-m3 clean Meta vectors)
        rec_info = self._recall(
            query,
            bm25_hits=bm25_hits,
            top_k=max(10, top_k),
            use_dense=use_dense,
            dense_timeout=dense_timeout,
        )
        cands = rec_info["cands"]
        top_cos = rec_info["top_cos"]
        deg_dense = rec_info["degraded_dense"]
        if deg_dense:
            degraded.append("dense_failed->bm25_only")

        # Zone 1: Semantic Cold-Tail Fast Reject (50-75% generic/chitchat rejected in ~30ms)
        if use_dense and not deg_dense and self._has_dense_vectors() and top_cos < 0.49:
            out = {
                "query": query,
                "mode": eff_mode,
                "primary": "NONE",
                "results": [],
                "suggested": None,
                "decision": {
                    "primary": "NONE",
                    "fast_skipped": True,
                    "zone": "zone1_cold_reject",
                    "top_cos": round(top_cos, 4),
                },
                "degraded": degraded,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if log_trace:
                self._log_trace(query, eff_mode, out, via=via)
            return out

        # Zone 3: Unanimous Dual-Path Hot-Head Accept (~30ms, 0 LLM)
        if (
            use_dense
            and not deg_dense
            and rec_info["unanimous"]
            and not rec_info["unanimous_restricted"]
            and top_cos >= 0.58
            and rec_info["cos_margin"] >= 0.03
            and rec_info["bm_ratio"] >= 1.12
        ):
            u_slug = rec_info["unanimous_slug"]
            cmap = {c["slug"]: c for c in cands}
            if u_slug in cmap:
                ordered = [cmap[u_slug]] + [c for c in cands if c["slug"] != u_slug and not c["restricted"]][
                    : top_k - 1
                ]
                sug = self._build_companion_suggestion(u_slug, cands, top_cos=top_cos, conf=1.0)
                out = {
                    "query": query,
                    "mode": eff_mode,
                    "primary": u_slug,
                    "results": ordered[:top_k],
                    "suggested": sug,
                    "decision": {
                        "primary": u_slug,
                        "fast_accepted": True,
                        "zone": "zone3_hot_accept",
                        "top_cos": round(top_cos, 4),
                        "cos_margin": round(rec_info["cos_margin"], 4),
                    },
                    "degraded": degraded,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
                if log_trace:
                    self._log_trace(query, eff_mode, out, via=via)
                return out

        # Stage 2: Ambiguous Grey Zone -> System-1 Strict-Enum Arbiter
        ordered: list[dict[str, Any]] = []
        dec: dict[str, Any] = {}
        suggested: dict[str, Any] | None = None
        if use_llm and cands:
            try:
                dec = self._rerank_llm(query, cands, timeout=llm_timeout)
                dec["zone"] = "zone2_llm_arbiter"
                if not deg_dense and top_cos > 0.0:
                    dec["top_cos"] = round(top_cos, 4)
                suggested = self._build_suggestion(cands, dec, top_cos=top_cos, deg_dense=deg_dense)
                if dec["primary"] == "NONE":
                    ordered = []
                else:
                    cmap = {c["slug"]: c for c in cands}
                    if dec["primary"] in cmap:
                        picked = dict(cmap[dec["primary"]])
                        picked["rerank_conf"] = dec["confidence"]
                        ordered.append(picked)
                    seen = {dec["primary"]}
                    for c in cands:
                        if len(ordered) >= top_k:
                            break
                        if c["slug"] not in seen and not c["restricted"]:
                            ordered.append(c)
                            seen.add(c["slug"])
            except Exception as e:
                degraded.append(f"llm_failed:{type(e).__name__}->recall_fallback")
                safe_cands = [c for c in cands if not c["restricted"]] or cands
                ordered = safe_cands[:top_k]
                dec = {
                    "primary": ordered[0]["slug"] if ordered else "NONE",
                    "zone": "fallback_recall",
                    "fallback": True,
                }
        else:
            safe_cands = [c for c in cands if not c["restricted"]] or cands
            ordered = safe_cands[:top_k]
            dec = {
                "primary": ordered[0]["slug"] if ordered else "NONE",
                "zone": "recall_only",
            }

        out = {
            "query": query,
            "mode": eff_mode,
            "primary": ordered[0]["slug"] if ordered else "NONE",
            "results": ordered[:top_k],
            "suggested": suggested,
            "decision": dec,
            "degraded": degraded,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        if log_trace:
            self._log_trace(query, eff_mode, out, via=via)
        return out

    def read_skill(self, slug: str, max_chars: int = 24000) -> dict[str, Any]:
        if not self.records:
            self.load_memory_structures()
        idx = self.slug_to_idx.get(slug)
        if idx is None:
            low = slug.lower()
            for i, rec in enumerate(self.records):
                if rec.slug.lower() == low or rec.name.lower() == low:
                    idx = i
                    break
        if idx is None:
            raise ValueError(f"Skill not found: {slug}")
        rec = self.records[idx]
        text = Path(rec.path).read_text("utf-8", "ignore")
        return {
            "slug": rec.slug,
            "name": rec.name,
            "tier": rec.tier,
            "restricted": rec.restricted,
            "path": rec.path,
            "char_count": len(text),
            "truncated": len(text) > max_chars,
            "content": text[:max_chars],
        }

    def status(self) -> dict[str, Any]:
        if not self.records and self.config.db_path.exists():
            self.load_memory_structures()
        embedded = sum(1 for r in self.records if r.meta_vec is not None)
        synth_enriched = sum(1 for r in self.records if r.synth_queries or r.short_cn)
        restricted_cnt = sum(1 for r in self.records if r.restricted)
        core_cnt = sum(1 for r in self.records if r.tier == "owned-core")
        wf_cnt = sum(1 for r in self.records if r.tier == "workflow")
        vendor_cnt = sum(1 for r in self.records if r.tier == "vendor-suite")
        return {
            "total_skills": len(self.records),
            "embedded_skills": embedded,
            "synth_enriched_skills": synth_enriched,
            "tier_breakdown": {
                "owned-core": core_cnt,
                "workflow": wf_cnt,
                "owned": len(self.records) - core_cnt - wf_cnt - vendor_cnt,
                "vendor-suite": vendor_cnt,
                "restricted": restricted_cnt,
            },
            "skills_dirs": [str(p) for p in self.config.skills_dirs],
            "workflows_dirs": [str(p) for p in self.config.workflows_dirs],
            "db_path": str(self.config.db_path),
            "db_size_kb": round(self.config.db_path.stat().st_size / 1024.0, 1)
            if self.config.db_path.exists()
            else 0.0,
            "synth_path": str(self.config.synth_path),
            "synth_exists": self.config.synth_path.exists(),
            "uses_ollama": self.config.use_ollama,
            "uses_llm": self.config.use_llm,
            "embed_model": self.config.embed_model,
            "llm_model": self._resolved_llm or self.config.llm_model or "(auto-discover)",
            "numpy_accel": HAS_NUMPY,
        }
