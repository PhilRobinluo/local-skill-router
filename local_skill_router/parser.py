"""SKILL.md frontmatter/body parser, backup-dir filter, and strict restriction detector."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ANTI_TRIGGER_PATTERNS = re.compile(
    r"(禁止默认调用|不得作为默认|不要用于|不适用于|拒绝与此无关|明确拒绝|仅限|"
    r"Do not use|Don't use|Not for|NOT use|When NOT|仅在用户明确要求|Legacy)",
    re.I,
)

# Narrowed to explicit self-deprecation in description only (prevents false positives
# when healthy skills mention "deprecated" inside prose examples or migration notes).
STRICT_RESTRICTED_RE = re.compile(
    r"(禁止默认调用|不得作为默认|Legacy\s+Chrome/CDP|本\s*skill\s*已废弃|"
    r"deprecated\s+skill|do\s+not\s+use\s+by\s+default)",
    re.I,
)

IGNORE_DIR_RE = re.compile(
    r"(^\.|^_|\.backup-|\.before-rollback-|\.bak$|\.disabled$|\.tmp$)",
    re.I,
)

MD_NOISE_RE = re.compile(r"[`*_#>⛔⚠️]+")


@dataclass
class SkillRecord:
    slug: str
    path: str
    mtime: float
    sha256: str
    tier: str
    restricted: bool
    name: str
    description: str
    anti_triggers: str
    headings: str
    body_snippet: str
    short_cn: str = ""
    synth_queries: str = ""
    meta_vec: bytes | None = None


def clean_card_text(text: str) -> str:
    return re.sub(r"\s+", " ", MD_NOISE_RE.sub("", text)).strip()


def should_skip_dir(dir_name: str) -> bool:
    return bool(IGNORE_DIR_RE.search(dir_name))


def load_core_slugs(packs_dir: Path | None, extra_core: tuple[str, ...] = ()) -> set[str]:
    slugs = set(extra_core)
    if packs_dir and packs_dir.is_dir():
        for p in sorted(packs_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text("utf-8"))
                for s in data.get("skills") or []:
                    slugs.add(str(s))
            except Exception:
                continue
    return slugs


def detect_vendor_prefixes(
    slugs: list[str],
    configured_prefixes: tuple[str, ...] = (),
    min_cluster: int = 5,
) -> tuple[str, ...]:
    """Combine explicit vendor prefixes with auto-detected multi-skill prefix suites."""
    prefixes: list[str] = [p.lower() for p in configured_prefixes if p]
    seen = {p.rstrip("-") for p in prefixes}

    if min_cluster > 1:
        counts: Counter[str] = Counter()
        for slug in slugs:
            low = slug.lower()
            if "-" in low:
                head = low.split("-", 1)[0]
                if len(head) >= 3:
                    counts[head] += 1
        for head, cnt in counts.most_common():
            if cnt >= min_cluster and head not in seen:
                prefixes.append(f"{head}-")
                seen.add(head)
    return tuple(prefixes)


def vendor_group(slug: str, prefixes: tuple[str, ...]) -> str | None:
    low = slug.lower()
    for p in prefixes:
        base = p.rstrip("-")
        if low == base or low.startswith(p):
            return base
    return None


def classify_tier(slug: str, core_slugs: set[str], vendor_prefixes: tuple[str, ...]) -> str:
    if slug in core_slugs:
        return "owned-core"
    if vendor_group(slug, vendor_prefixes) is not None:
        return "vendor-suite"
    return "owned"


def discover_skill_files(skills_dirs: tuple[Path, ...]) -> dict[str, Path]:
    """Discover `<dir>/<slug>/SKILL.md` across configured roots (earlier root wins on duplicate slug)."""
    found: dict[str, Path] = {}
    for root in skills_dirs:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or should_skip_dir(entry.name):
                continue
            skill_md = entry / "SKILL.md"
            if skill_md.is_file() and entry.name not in found:
                found[entry.name] = skill_md
    return found


def parse_skill_md(
    path: Path,
    core_slugs: set[str],
    vendor_prefixes: tuple[str, ...],
) -> SkillRecord:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    st = path.stat()
    text = raw.decode("utf-8", "ignore")
    slug = path.parent.name

    name = slug
    desc = ""
    body = text

    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if m:
        fm, body = m.group(1), m.group(2)
        nm = re.search(r"^name:\s*(.+)$", fm, re.M)
        if nm:
            name = nm.group(1).strip().strip("'\"")
        dm = re.search(r"^description:\s*(.*)$", fm, re.M)
        if dm:
            first = dm.group(1).strip()
            lines = fm[dm.end() :].splitlines()
            if first in ("|", ">", "|-", ">-", "|+", ">+"):
                buf = []
                for ln in lines:
                    if ln.startswith("  ") or ln.startswith("\t") or ln.strip() == "":
                        buf.append(ln.strip())
                    else:
                        break
                desc = " ".join(x for x in buf if x)
            else:
                buf = [first]
                for ln in lines:
                    if ln.startswith("  ") or ln.startswith("\t"):
                        buf.append(ln.strip())
                    else:
                        break
                desc = " ".join(x for x in buf if x).strip("'\"")

    headings_list = [h.strip("# ").strip() for h in re.findall(r"^#{1,3}\s+(.+)$", body, re.M)]
    headings = " | ".join(headings_list[:15])

    body_clean = re.sub(r"```.*?```", " ", body, flags=re.S)
    body_clean = re.sub(r"\s+", " ", body_clean).strip()
    body_snippet = body_clean[:700]

    anti_hits: list[str] = []
    scan_text = f"{desc}\n{body_clean[:1200]}"
    for sent in re.split(r"[。！？!\n；;]+", scan_text):
        s = sent.strip()
        if s and ANTI_TRIGGER_PATTERNS.search(s):
            anti_hits.append(s[:140])
            if len(anti_hits) >= 3:
                break
    anti_triggers = "；".join(anti_hits)
    restricted = bool(STRICT_RESTRICTED_RE.search(desc))

    return SkillRecord(
        slug=slug,
        path=str(path),
        mtime=st.st_mtime,
        sha256=sha,
        tier=classify_tier(slug, core_slugs, vendor_prefixes),
        restricted=restricted,
        name=name,
        description=desc,
        anti_triggers=anti_triggers,
        headings=headings,
        body_snippet=body_snippet,
    )
