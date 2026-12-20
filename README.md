# Local Skill Router

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

**Scale your AI Agent from 30 skills to 500+ skills with 99% less prompt bloat, ~3–50ms median latency, and 0% false triggers on generic tasks.**

`local-skill-router` is a zero-dependency Python CLI and stdio **MCP server** that implements a **4-stage asymmetric routing cascade** evolved through 19 rounds of Karpathy-style Autoresearch on a real 560-skill production corpus.

Instead of injecting 130+ KB of `SKILL.md` descriptions into every prompt (or getting silently evicted by host context budgets), your agent loads only **3 tiny MCP tools (~1.5 KB total)** and dynamically retrieves the exact skill it needs on demand.

> **Why `MITNC-1.0` (MIT + NO CLAUDE)?**
> Precisely because I built 560+ skills heavily around modern coding hosts — including Claude Code — I learned the hard way not to lock my agent workflow inside any closed lab's unilateral terms. On December 18, 2026, Anthropic restricted public users from LLM pretraining research while keeping its own internal research uncapped. So this router is **100% local, zero-cloud, zero-dependency**, and licensed under [`MITNC-1.0`](https://github.com/the-shop/mitnc): **free under MIT-style terms for everyone else, excluded for Anthropic, PBC.** Any host can connect; Anthropic gets zero rights to train on, evaluate on, or use it.

- Full reusable paradigm (Chinese): [500+ Skill 智能调度标准范式（V1.0）](docs/paradigm-500-plus-skill-routing.md)
- Full 19-round Autoresearch deep dive (Chinese): [docs/article-local-skill-router.md](docs/article-local-skill-router.md)

---

## Important: Put 500+ Skills in a Standalone Cold Vault First

**If you leave 500 skills inside `~/.agents/skills/` (or `~/.claude/skills/`), every agent harness will still auto-scan and inject all 500 descriptions into the prompt — saving you zero tokens.**

This router only works when you separate **hot** vs. **cold** directories:

```text
~/.agents/skills/          # HOT  — keep only 5–15 daily-core skills (auto-loaded by harnesses)
~/skill-vault/skills/      # COLD — move your 500+ overflow skills into a standalone repo/folder
                           #        (NO harness auto-scans this folder; point SKILL_ROUTER_SKILLS_DIR here)
```

- You can put that cold vault in its own standalone Git repository (e.g. `~/skill-vault/`), making it easy to version, back up, and share across machines without bloating any agent host.
- Want the router to search both your cold vault and a few hot skills? Pass multiple roots via `SKILL_ROUTER_SKILLS_DIRS` (path-separator-delimited, e.g. `$HOME/skill-vault/skills:$HOME/.agents/skills`).
- Note: the code falls back to `~/.agents/skills` only when `SKILL_ROUTER_SKILLS_DIR` is unset — always set it explicitly to your cold vault.

### One-Prompt Setup (Copy & Paste to Your AI)

```text
Clone https://github.com/PhilRobinluo/local-skill-router, help me plan a hot-vs-cold split
(keep only my core daily skills in ~/.agents/skills and put overflow skills in a standalone
folder/repo ~/skill-vault/skills — ask before moving any files), point SKILL_ROUTER_SKILLS_DIR
at ~/skill-vault/skills, start in --no-ollama mode, run `status` + a sample `search`, and wire
the stdio MCP server into my client config.
```

---

## Architecture (4-Stage Asymmetric Cascade)

```mermaid
flowchart TD
    Q["User Task Query"] --> S0

    subgraph Stage0["Stage 0 · Lexical Hot-Head (~3ms · 0 GPU · 0 LLM)"]
        S0["Bilingual BM25<br/>(CJK 2-grams w/o unigram flooding + EN/tech x1.6)<br/>Indexes: slug + description + blind synthetic queries + body headings"]
        S0 --> G0{"Not restricted AND<br/>norm_bm1 >= 2.20 AND<br/>Top1/Top2 >= 1.45 ?"}
    end

    G0 -->|"Yes (~50-59% explicit tasks)"| Hit0["Fast Accept (~3ms)"]
    G0 -->|"No (colloquial / ambiguous / chitchat)"| S1

    subgraph Stage1["Stage 1 · Semantic Cold-Tail Firewall (~30ms · 0 LLM)"]
        S1["Local Ollama bge-m3 against clean Meta vectors (~2.2MB)<br/>Sharp RRF (k=20, pool=60) + Suite Diversity Cap (<=2) + Tiering"]
        S1 --> G1{"top_cos < 0.49 ?"}
        G1 -->|"Yes (50-75% generic/chitchat)"| Rej1["Fast Reject NONE (~30ms)"]
        G1 -->|"No"| G3{"BM25#1 == Dense#1 AND<br/>cos >= 0.58 & margin >= 0.03 ?"}
        G3 -->|"Yes (~10% unanimous)"| Hit3["Unanimous Accept (~30ms)"]
    end

    G3 -->|"No (~25% true grey zone)"| S2

    subgraph Stage2["Stage 2 · System-1 Strict-Enum Arbiter (~650ms)"]
        S2["Local OpenAI-compatible LLM (Top-7 slugs + NONE)<br/>Strict JSON Schema {primary, confidence} + Anti-Trigger Guard"]
        S2 --> Out["Single Exact Skill or NONE"]
    end
```

### Built-in 3-State Graceful Degradation (FMEA)
- **Ollama offline** -> automatically falls back to `Bilingual BM25 + Local LLM Arbiter` (`--no-ollama` mode).
- **Local LLM offline** -> automatically falls back to `Hybrid RRF` (~30ms).
- **Both offline** -> automatically falls back to `Bilingual BM25` (~3–6ms). Never blocks the calling agent.

---

## Real Benchmark Results (560 Skills · Physically Locked 60-Case Holdout)

All numbers below come from a 160-case sandwich benchmark (`100 Dev` + **`60 physically locked unseen Holdout`**) across 560 real bilingual skills (including 28% English-only skills, twin conflicts, deprecated traps, and trap-word negative queries):

| Configuration | Locked Holdout Score | Strict Hit@1 | Hit@3 | Generic/Chitchat TNR | False Trigger (FPR) | Forbidden Violations | Pos P50 Latency | Requires Ollama |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Hybrid + LLM (`v2`) | `82.50` | 91.7% | 91.7% | 91.7% | 8.3% | 1 | 1955.9 ms | Yes |
| Baseline BM25 + LLM (`0-Ollama`) | `75.00` | 83.3% | 83.3% | 83.3% | 16.7% | 2 | 1682.2 ms | No |
| **`local-skill-router --no-ollama` (`EXP-16`)** | **`82.08`** (`+7.08`) | **89.6%** | **93.8%** | 91.7% | 8.3% | **0** | 1207.6 ms *(4.8ms on Dev)* | **No** |
| **`local-skill-router` Full 4-Stage (`EXP-17`)** | **`92.64`** (**`+10.14`**) | **93.8%** *(96.7% twin-aware)* | **95.8%** | **100.0%** | **0.0%** | **0** | **49.7 ms** *(3.2ms on Dev)* | Optional |

### 7 Counter-Intuitive Engineering Findings
1. **Small discriminative classifiers (`GLiNER2.5`, 287M CPU) collapse (`3.3% H@1`) on dynamic Skill routing**, whereas a local `llm-enum` with strict JSON Schema excels.
2. **Never replace slug enums with numeric indices (`"0".."6","N"`)**: saving 11 output tokens breaks autoregressive semantic attention alignment.
3. **Never move candidate lists into the `user` role to chase KV-cache**: breaking `system` (rules + candidate space) vs `user` (target request) role separation drops Hit@1 by `-5%`.
4. **2-field `{"primary", "confidence"}` beats 1-field `{"primary"}` by `+2.5–3.8%`**: the extra float acts as a cheap implicit calibration head.
5. **Feed synthetic queries ONLY to sparse BM25, never to dense vectors**: IDF protects precision (`+3.75% Hit@3`), while stuffing queries into single `bge-m3` embeddings causes semantic smearing and raises negative-query cosine noise.
6. **Suppress multi-char CJK unigrams & boost English/tech tokens (`×1.6`)**: single biggest accuracy lever (`+5.12 pts` in subtraction ablation).
7. **Sharpen RRF from `k=60` to `k=20` for <1,000-doc catalogs**: textbook `k=60` flattens rank-#1 lexical exact hits too aggressively.

---

## Quick Start

Zero mandatory Python packages required (`numpy` is optional for sub-millisecond vector dot products).

### 1. Try Immediately on the Included Sample Skills (No Models Needed)
```bash
git clone https://github.com/PhilRobinluo/local-skill-router.git
cd local-skill-router

# Build index & run pure BM25 search
python3 bin/local-skill-router sync --skills-dir ./examples/sample-skills --data-dir ./.cache/demo --no-ollama
python3 bin/local-skill-router search "检查 PostgreSQL ALTER TABLE 迁移脚本锁表风险" \
  --skills-dir ./examples/sample-skills --data-dir ./.cache/demo --mode bm25
```

### 2. Full 4-Stage Production Setup (Ollama + Local OpenAI-Compatible LLM)
1. Start **Ollama** (`http://127.0.0.1:11434`) with `ollama pull bge-m3:latest`.
2. Start any local OpenAI-compatible server (e.g. **LM Studio** at `http://127.0.0.1:1234/v1` with a fast quantized Qwen/Llama model).
3. Sync your real skills directory and optionally generate blind offline synthetic queries:

```bash
export SKILL_ROUTER_SKILLS_DIR="$HOME/skill-vault/skills"
export SKILL_ROUTER_DATA_DIR="$HOME/.local/share/local-skill-router"

# Incremental metadata + bge-m3 vector sync (~15s for 500 skills, ~50ms thereafter)
python3 bin/local-skill-router sync

# Optional (recommended for bilingual/colloquial recall): one-time blind synthetic query enrichment
python3 bin/local-skill-router synth --workers 4

# Check index health, active backends, and fallback state
python3 bin/local-skill-router status

# Test single-query routing
python3 bin/local-skill-router search "your natural language task"

# Optional: multi-step Plan-then-Route decomposition (1–5 steps)
python3 bin/local-skill-router search --step "audit SQL migration locks" --step "draft release notes"

# Optional: pre-prompt automatic radar hook (avoids waiting for the host to remember skill_search)
python3 bin/local-skill-router hook --format agy      # or --format claude
```

---

## MCP Server Integration

Expose `skill_search`, `skill_read`, and `skill_index_status` to Claude Code, Codex, Cursor, Windsurf, or **Magpie**:

### Claude Code / Cursor (`mcp.json`)
```json
{
  "mcpServers": {
    "skill-router": {
      "command": "python3",
      "args": ["/path/to/local-skill-router/bin/local-skill-router", "mcp"],
      "env": {
        "SKILL_ROUTER_SKILLS_DIR": "/path/to/your/skill-vault/skills",
        "SKILL_ROUTER_DATA_DIR": "/Users/you/.local/share/local-skill-router",
        "SKILL_ROUTER_LLM_URL": "http://127.0.0.1:1234/v1",
        "SKILL_ROUTER_OLLAMA_URL": "http://127.0.0.1:11434"
      }
    }
  }
}
```

### Magpie Library MCP Router (Shared Across All Local Agents)
```bash
magpie library mcp add skill-router \
  /opt/homebrew/bin/python3 /path/to/local-skill-router/bin/local-skill-router mcp \
  env=SKILL_ROUTER_SKILLS_DIR="$HOME/skill-vault/skills" \
  env=SKILL_ROUTER_DATA_DIR="$HOME/.local/share/local-skill-router" \
  idle=never --local
```

Add `--no-ollama` (or `SKILL_ROUTER_NO_OLLAMA=1`) if you prefer the lightweight 0-Ollama mode.

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SKILL_ROUTER_SKILLS_DIR` | `~/.agents/skills` (fallback) | **Set explicitly to your standalone cold vault** (e.g. `~/skill-vault/skills`) containing `<slug>/SKILL.md` folders |
| `SKILL_ROUTER_SKILLS_DIRS` | *(unset)* | Path-separator-delimited list of multiple skill directories |
| `SKILL_ROUTER_PACKS_DIR` | *(unset)* | Optional directory of `*.json` pack manifests (`{"skills": [...]}`) for gentle core tiering (`x1.06`) |
| `SKILL_ROUTER_CORE_SKILLS` | *(unset)* | Comma-separated core skill slugs |
| `SKILL_ROUTER_VENDOR_PREFIXES` | *(auto `>=5`)* | Comma-separated suite prefixes capped at `<=2` candidates per query |
| `SKILL_ROUTER_DATA_DIR` | `~/.local/share/local-skill-router` | Storage for `index.sqlite`, `synthetic_queries.json`, and `router_trace.jsonl` |
| `SKILL_ROUTER_OLLAMA_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `SKILL_ROUTER_EMBED_MODEL` | `bge-m3:latest` | Embedding model name |
| `SKILL_ROUTER_LLM_URL` | `http://127.0.0.1:1234/v1` | Local OpenAI-compatible LLM endpoint |
| `SKILL_ROUTER_LLM_MODEL` | *(auto-discover)* | Pin a specific chat model ID (prevents auto-swap in LM Studio) |
| `SKILL_ROUTER_NO_OLLAMA` | `0` | Set `1` to run the zero-Ollama `EXP-16` mode |
| `SKILL_ROUTER_PROMPT_LANG` | `zh` | Arbiter system prompt language (`zh` bilingual default, or `en`) |

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

**`MITNC-1.0` (`LicenseRef-MITNC-1.0`) — MIT + NO CLAUDE** ([source](https://github.com/the-shop/mitnc)).

This is a **source-available** license (not OSI-approved open source) that grants MIT-style rights to everyone **except Anthropic, PBC**, its affiliates, crawlers, training/evaluation pipelines, products, and internal research models. See [`LICENSE`](LICENSE) for the full verbatim terms. For alternative commercial licensing inquiries, contact the maintainer via [luolaoshi.club](https://www.luolaoshi.club).
