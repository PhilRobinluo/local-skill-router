"""Configuration loading from environment variables and CLI overrides."""

from __future__ import annotations

import fnmatch
import os
import socket
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

_GLOB_CHARS = frozenset("*?[")


def is_slug_blocked(slug: str, patterns: Iterable[str]) -> bool:
    """Return True if slug matches any exact entry or fnmatchcase glob pattern."""
    if not patterns:
        return False
    if isinstance(patterns, (set, frozenset)) and slug in patterns:
        return True
    for pat in patterns:
        if any(ch in pat for ch in _GLOB_CHARS):
            if fnmatch.fnmatchcase(slug, pat):
                return True
        elif slug == pat:
            return True
    return False


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(val: str | None) -> tuple[str, ...]:
    if not val:
        return ()
    return tuple(item.strip() for item in val.split(",") if item.strip())


def _parse_paths(single_val: str | None, multi_val: str | None) -> tuple[Path, ...]:
    raw_items: list[str] = []
    if multi_val:
        raw_items.extend(x.strip() for x in multi_val.split(os.pathsep) if x.strip())
    elif single_val:
        raw_items.append(single_val.strip())
    if not raw_items:
        default_dir = Path.home() / ".agents" / "skills"
        raw_items = [str(default_dir)]
    return tuple(Path(os.path.expandvars(p)).expanduser().resolve() for p in raw_items)


def _parse_optional_paths(single_val: str | None, multi_val: str | None) -> tuple[Path, ...]:
    raw_items: list[str] = []
    if multi_val:
        raw_items.extend(x.strip() for x in multi_val.split(os.pathsep) if x.strip())
    elif single_val:
        raw_items.append(single_val.strip())
    return tuple(Path(os.path.expandvars(p)).expanduser().resolve() for p in raw_items)


def _auto_detect_sibling_workflows(skills_dirs: tuple[Path, ...]) -> tuple[Path, ...]:
    found: list[Path] = []
    seen: set[Path] = set()
    for sdir in skills_dirs:
        cand = (sdir.parent / "workflows").resolve()
        if cand in seen or not cand.is_dir():
            continue
        try:
            has_wf = any(
                child.is_dir() and (child / "workflow.json").is_file()
                for child in cand.iterdir()
            )
        except OSError:
            has_wf = False
        if has_wf:
            found.append(cand)
            seen.add(cand)
    return tuple(found)


def _normalize_ollama_url(raw: str) -> str:
    val = raw.strip().rstrip("/")
    if not val:
        return "http://127.0.0.1:11434"
    if val.startswith(":"):
        val = f"http://127.0.0.1{val}"
    elif "://" not in val:
        val = f"http://{val}"
    return val


def _tcp_open(host: str, port: int, timeout: float = 0.08) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _resolve_ollama_url() -> str:
    explicit = os.environ.get("SKILL_ROUTER_OLLAMA_URL", "").strip()
    if explicit:
        norm = _normalize_ollama_url(explicit)
        # Legacy MCP configs often bake in default loopback 11434; transparently fall back to 11435 if 11434 is closed.
        if norm in {"http://127.0.0.1:11434", "http://localhost:11434"} and not _tcp_open("127.0.0.1", 11434):
            if _tcp_open("127.0.0.1", 11435):
                return "http://127.0.0.1:11435"
        return norm
    ollama_host = os.environ.get("OLLAMA_HOST", "").strip()
    if ollama_host:
        return _normalize_ollama_url(ollama_host)
    for port in (11434, 11435):
        if _tcp_open("127.0.0.1", port):
            return f"http://127.0.0.1:{port}"
    return "http://127.0.0.1:11434"


@dataclass
class RouterConfig:
    """Runtime settings for Local Skill Router (zero hardcoded personal paths)."""

    skills_dirs: tuple[Path, ...] = field(default_factory=lambda: (Path.home() / ".agents" / "skills",))
    workflows_dirs: tuple[Path, ...] = ()
    packs_dir: Path | None = None
    core_skills: tuple[str, ...] = ()
    data_dir: Path = field(default_factory=lambda: Path.home() / ".local" / "share" / "local-skill-router")

    # Local model endpoints (loopback by default, all optional with 3-state FMEA fallback)
    ollama_url: str = "http://127.0.0.1:11434"
    embed_model: str = "bge-m3:latest"
    ollama_keep_alive: str = "24h"
    llm_url: str = "http://127.0.0.1:1234/v1"
    llm_model: str = ""
    use_ollama: bool = True
    use_llm: bool = True

    # Diversity & tiering
    vendor_prefixes: tuple[str, ...] = ()
    blocked_slugs: tuple[str, ...] = ()
    auto_vendor_min_count: int = 5
    max_per_vendor: int = 2

    # Arbiter prompt language ("zh" bilingual default verified by Autoresearch; "en" also supported)
    prompt_lang: str = "zh"

    # Logging & freshness
    enable_trace: bool = True
    auto_refresh_sec: float = 30.0

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.sqlite"

    @property
    def synth_path(self) -> Path:
        return self.data_dir / "synthetic_queries.json"

    @property
    def trace_path(self) -> Path:
        return self.data_dir / "router_trace.jsonl"

    @property
    def blocklist_path(self) -> Path:
        return self.data_dir / "blocked_slugs.txt"

    def effective_blocked_slugs(self) -> set[str]:
        blocked = {s.strip() for s in self.blocked_slugs if s.strip()}
        if self.blocklist_path.is_file():
            for line in self.blocklist_path.read_text("utf-8", errors="ignore").splitlines():
                item = line.split("#", 1)[0].strip()
                if item:
                    blocked.add(item)
        return blocked

    def is_blocked(self, slug: str) -> bool:
        return is_slug_blocked(slug, self.effective_blocked_slugs())

    @classmethod
    def from_env(cls) -> "RouterConfig":
        skills_dirs = _parse_paths(
            os.environ.get("SKILL_ROUTER_SKILLS_DIR"),
            os.environ.get("SKILL_ROUTER_SKILLS_DIRS"),
        )
        workflows_dirs = _parse_optional_paths(
            os.environ.get("SKILL_ROUTER_WORKFLOWS_DIR"),
            os.environ.get("SKILL_ROUTER_WORKFLOWS_DIRS"),
        )
        if not workflows_dirs and not _parse_bool(os.environ.get("SKILL_ROUTER_NO_AUTO_WORKFLOWS"), default=False):
            workflows_dirs = _auto_detect_sibling_workflows(skills_dirs)
        packs_raw = os.environ.get("SKILL_ROUTER_PACKS_DIR", "").strip()
        packs_dir = Path(os.path.expandvars(packs_raw)).expanduser().resolve() if packs_raw else None

        data_raw = os.environ.get("SKILL_ROUTER_DATA_DIR", "").strip()
        data_dir = (
            Path(os.path.expandvars(data_raw)).expanduser().resolve()
            if data_raw
            else (Path.home() / ".local" / "share" / "local-skill-router")
        )

        return cls(
            skills_dirs=skills_dirs,
            workflows_dirs=workflows_dirs,
            packs_dir=packs_dir,
            core_skills=_parse_csv(os.environ.get("SKILL_ROUTER_CORE_SKILLS")),
            data_dir=data_dir,
            ollama_url=_resolve_ollama_url(),
            embed_model=os.environ.get("SKILL_ROUTER_EMBED_MODEL", "bge-m3:latest"),
            ollama_keep_alive=os.environ.get("SKILL_ROUTER_OLLAMA_KEEP_ALIVE", "24h"),
            llm_url=os.environ.get("SKILL_ROUTER_LLM_URL", "http://127.0.0.1:1234/v1"),
            llm_model=os.environ.get("SKILL_ROUTER_LLM_MODEL", "").strip(),
            use_ollama=not _parse_bool(os.environ.get("SKILL_ROUTER_NO_OLLAMA"), default=False),
            use_llm=not _parse_bool(os.environ.get("SKILL_ROUTER_NO_LLM"), default=False),
            vendor_prefixes=_parse_csv(os.environ.get("SKILL_ROUTER_VENDOR_PREFIXES")),
            blocked_slugs=_parse_csv(os.environ.get("SKILL_ROUTER_BLOCKED_SLUGS")),
            auto_vendor_min_count=int(os.environ.get("SKILL_ROUTER_AUTO_VENDOR_MIN", "5")),
            max_per_vendor=int(os.environ.get("SKILL_ROUTER_MAX_PER_VENDOR", "2")),
            prompt_lang=os.environ.get("SKILL_ROUTER_PROMPT_LANG", "zh").strip().lower() or "zh",
            enable_trace=not _parse_bool(os.environ.get("SKILL_ROUTER_NO_TRACE"), default=False),
            auto_refresh_sec=float(os.environ.get("SKILL_ROUTER_AUTO_REFRESH_SEC", "30")),
        )
