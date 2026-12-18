"""Deterministic unit & MCP stdio integration tests for local-skill-router."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SKILLS = ROOT / "examples" / "sample-skills"
BIN_SCRIPT = ROOT / "bin" / "local-skill-router"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from local_skill_router.config import RouterConfig, is_slug_blocked
from local_skill_router.hook import build_hook_response, extract_user_prompt
from local_skill_router.mcp_server import MCP_TOOLS, handle_rpc_request
from local_skill_router.parser import detect_vendor_prefixes, should_skip_dir
from local_skill_router.router import SkillRouter, is_trivial_ack
from local_skill_router.tokenizer import tokenize_weighted


class TestTokenizerAndParser(unittest.TestCase):
    def test_bilingual_tokenizer_suppresses_long_cjk_unigrams_and_boosts_en(self) -> None:
        pairs = tokenize_weighted("帮我分析一下PostgreSQL慢查询的EXPLAIN执行计划")
        tok_map = dict(pairs)
        self.assertIn("postgresql", tok_map)
        self.assertGreaterEqual(tok_map["postgresql"], 1.5)
        self.assertIn("explain", tok_map)
        self.assertIn("慢查", tok_map)
        # Single character inside a 4+ char CJK chunk should NOT flood BM25
        self.assertNotIn("划", tok_map)

    def test_skip_backup_dirs(self) -> None:
        self.assertTrue(should_skip_dir("demo.backup-20261128"))
        self.assertTrue(should_skip_dir("demo.before-rollback-123"))
        self.assertTrue(should_skip_dir(".hidden"))
        self.assertFalse(should_skip_dir("sql-query-tuner"))

    def test_auto_vendor_cluster_detection(self) -> None:
        slugs = [f"suite-{i}" for i in range(6)] + ["solo-tool", "other-one"]
        prefixes = detect_vendor_prefixes(slugs, configured_prefixes=(), min_cluster=5)
        self.assertIn("suite-", prefixes)
        self.assertNotIn("solo-", prefixes)


class TestRouterAndFMEA(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = RouterConfig(
            skills_dirs=(SAMPLE_SKILLS,),
            data_dir=Path(self.tmp.name),
            # Point both local model endpoints to closed ports to verify zero-crash FMEA
            ollama_url="http://127.0.0.1:19991",
            llm_url="http://127.0.0.1:19992/v1",
            use_ollama=True,
            use_llm=True,
            enable_trace=False,
        )
        self.router = SkillRouter(self.cfg)
        self.sync_res = self.router.sync_index(with_embeddings=False)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sync_discovers_sample_skills_and_marks_restricted(self) -> None:
        self.assertEqual(self.sync_res["total_skills"], 5)
        rec_map = {r.slug: r for r in self.router.records}
        self.assertTrue(rec_map["legacy-cdp-scraper"].restricted)
        self.assertFalse(rec_map["sql-query-tuner"].restricted)
        self.assertFalse(rec_map["database-migration-guard"].restricted)

    def test_stage0_bm25_fast_route_and_fmea_degradation(self) -> None:
        res = self.router.route("检查一下这个 PostgreSQL ALTER TABLE 迁移脚本有没有锁表风险", top_k=3)
        self.assertEqual(res["primary"], "database-migration-guard")
        self.assertTrue(res["results"])

        # Ambiguous query hits FMEA fallback cleanly even when both Ollama & LLM are unreachable
        res2 = self.router.route("audit OpenAPI schema breaking changes", top_k=3, dense_timeout=0.2, llm_timeout=0.2)
        self.assertEqual(res2["primary"], "api-contract-auditor")
        self.assertTrue(any("llm_failed" in d for d in res2["degraded"]) or res2["decision"].get("fast_accepted"))

    def test_restricted_skill_never_wins_non_restricted_query(self) -> None:
        res = self.router.route("帮我生成两个 git tag 之间的中文发版日志 changelog", top_k=3)
        self.assertEqual(res["primary"], "changelog-release-notes")
        for item in res["results"]:
            self.assertFalse(item["restricted"])

    def test_grey_zone_suggestion_filters_restricted_and_low_cosine(self) -> None:
        cands = [
            {
                "slug": "legacy-cdp-scraper",
                "path": "/tmp/legacy-cdp-scraper/SKILL.md",
                "restricted": True,
                "short_cn": "旧爬虫",
                "description": "Legacy",
            },
            {
                "slug": "sql-query-tuner",
                "path": "/tmp/sql-query-tuner/SKILL.md",
                "restricted": False,
                "short_cn": "SQL调优",
                "description": "Analyze slow SQL",
            },
        ]
        # Low-confidence near-miss skips restricted skill, picks valid skill
        sug_ok = self.router._build_suggestion(
            cands,
            {"primary": "NONE", "raw_primary": "sql-query-tuner", "confidence": 0.35},
            top_cos=0.52,
            deg_dense=False,
        )
        self.assertIsNotNone(sug_ok)
        self.assertEqual(sug_ok["slug"], "sql-query-tuner")
        self.assertEqual(sug_ok["path"], "/tmp/sql-query-tuner/SKILL.md")
        self.assertEqual(sug_ok["reason"], "low_conf_near_miss")

        # Restricted raw_primary must NEVER be suggested
        sug_forb = self.router._build_suggestion(
            cands,
            {"primary": "NONE", "raw_primary": "legacy-cdp-scraper", "confidence": 0.40},
            top_cos=0.55,
            deg_dense=False,
        )
        self.assertIsNone(sug_forb)

        # High semantic near-miss (>=0.55) skips restricted #1 and suggests #2; below 0.55 stays silent
        sug_sem = self.router._build_suggestion(cands, {"primary": "NONE", "confidence": 0.95}, top_cos=0.56, deg_dense=False)
        self.assertIsNotNone(sug_sem)
        self.assertEqual(sug_sem["slug"], "sql-query-tuner")
        self.assertEqual(sug_sem["path"], "/tmp/sql-query-tuner/SKILL.md")
        self.assertEqual(sug_sem["reason"], "high_semantic_near_miss")

        sug_cold = self.router._build_suggestion(cands, {"primary": "NONE", "confidence": 0.95}, top_cos=0.54, deg_dense=False)
        self.assertIsNone(sug_cold)

    def test_companion_and_workflow_suggestion_when_primary_hits(self) -> None:
        cands = [
            {
                "slug": "sql-query-tuner",
                "tier": "owned",
                "score": 0.10,
                "path": "/tmp/sql-query-tuner/SKILL.md",
                "restricted": False,
                "short_cn": "SQL调优",
                "description": "Analyze slow SQL",
            },
            {
                "slug": "legacy-cdp-scraper",
                "tier": "owned-core",
                "score": 0.095,
                "path": "/tmp/legacy-cdp-scraper/SKILL.md",
                "restricted": True,
                "short_cn": "旧爬虫",
                "description": "Restricted",
            },
            {
                "slug": "database-migration-guard",
                "tier": "owned-core",
                "score": 0.085,
                "path": "/tmp/database-migration-guard/SKILL.md",
                "restricted": False,
                "short_cn": "迁移门禁",
                "description": "Check migration lock risk",
            },
            {
                "slug": "release-redteam-audit",
                "tier": "workflow",
                "score": 0.08,
                "path": "/tmp/release-redteam-audit/workflow.py",
                "restricted": False,
                "short_cn": "发版红队",
                "description": "Parallel release audit workflow",
            },
        ]
        # Competitive workflow upgrade takes priority over owned-core companion and skips restricted skill
        sug_wf = self.router._build_suggestion(
            cands,
            {"primary": "sql-query-tuner", "confidence": 0.92},
            top_cos=0.61,
            deg_dense=False,
        )
        self.assertIsNotNone(sug_wf)
        self.assertEqual(sug_wf["slug"], "release-redteam-audit")
        self.assertEqual(sug_wf["reason"], "workflow_upgrade")

        # Weak-scoring workflow must NOT hijack a stronger owned-core companion
        weak_wf_cands = [*cands[:3], {**cands[3], "score": 0.05}]
        sug_weak_wf = self.router._build_suggestion(
            weak_wf_cands,
            {"primary": "sql-query-tuner", "confidence": 0.92},
            top_cos=0.61,
            deg_dense=False,
        )
        self.assertIsNotNone(sug_weak_wf)
        self.assertEqual(sug_weak_wf["slug"], "database-migration-guard")
        self.assertEqual(sug_weak_wf["reason"], "core_companion")

        # Without a workflow, owned-core companion wins
        sug_core = self.router._build_suggestion(
            cands[:3],
            {"primary": "sql-query-tuner", "confidence": 0.92},
            top_cos=0.61,
            deg_dense=False,
        )
        self.assertIsNotNone(sug_core)
        self.assertEqual(sug_core["slug"], "database-migration-guard")
        self.assertEqual(sug_core["reason"], "core_companion")

    def test_trivial_ack_fast_reject_and_prompt_hook_bridge(self) -> None:
        self.assertTrue(is_trivial_ack("试一下"))
        self.assertTrue(is_trivial_ack("继续干活"))
        self.assertTrue(is_trivial_ack("/compact"))
        self.assertFalse(is_trivial_ack("检查一下 PostgreSQL ALTER TABLE 迁移脚本"))

        ack_res = self.router.route("试一下", top_k=3)
        self.assertEqual(ack_res["primary"], "NONE")
        self.assertIsNone(ack_res["suggested"])
        self.assertEqual(ack_res["decision"]["zone"], "trivial_ack_reject")

        wrapped = (
            "<t3_code_instructions>Ignore device_open and preview_status boilerplate</t3_code_instructions>\n"
            "<user_request>\n检查一下这个 PostgreSQL ALTER TABLE 迁移脚本有没有锁表风险\n</user_request>"
            "<runtime_info>T3 Code</runtime_info>"
        )
        self.assertEqual(
            extract_user_prompt(wrapped),
            "检查一下这个 PostgreSQL ALTER TABLE 迁移脚本有没有锁表风险",
        )

        # Turn 1 AGY PreInvocation hook injects radar message
        cfg_bm25 = RouterConfig(
            skills_dirs=(SAMPLE_SKILLS,),
            data_dir=Path(self.tmp.name),
            use_ollama=False,
            use_llm=False,
            enable_trace=False,
        )
        rt_bm25 = SkillRouter(cfg_bm25)
        rt_bm25.load_memory_structures()

        out1 = build_hook_response(
            {"conversationId": "conv-hook-1", "lastUserInput": wrapped, "invocationNum": 1},
            cfg_bm25,
            fmt="agy",
            router=rt_bm25,
        )
        self.assertIn("injectSteps", out1)
        sys_msg = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("database-migration-guard", sys_msg)
        self.assertIn("file://", sys_msg)

        # Duplicate invocationNum=2 of same user input is silently deduped
        out_dup = build_hook_response(
            {"conversationId": "conv-hook-1", "lastUserInput": wrapped, "invocationNum": 2},
            cfg_bm25,
            fmt="agy",
            router=rt_bm25,
        )
        self.assertEqual(out_dup, {})

        # Turn 2 with stall/deepen cue triggers multi-turn tag (Claude format check too)
        out2 = build_hook_response(
            {
                "session_id": "conv-hook-1",
                "prompt": "还是不行啊，PostgreSQL 迁移脚本加索引锁表风险怎么彻底排查",
            },
            cfg_bm25,
            fmt="claude",
            router=rt_bm25,
        )
        ctx = out2["hookSpecificOutput"]["additionalContext"]
        self.assertIn("多轮深化/破局信号", ctx)
        self.assertIn("database-migration-guard", ctx)

        # Trivial ack & automated machine dispatches exit silently with {}
        out_ack = build_hook_response(
            {"conversationId": "conv-hook-2", "lastUserInput": "试一下"},
            cfg_bm25,
            fmt="agy",
            router=rt_bm25,
        )
        self.assertEqual(out_ack, {})

        for auto_msg in (
            '[T3 Code: scheduled task "scheduled-task:abc" sent this prompt] 检查 PostgreSQL 迁移锁表',
            "[T3 Code: this message came through T3 Code's tools, not from the user typing in this chat.]\n[AUTOLOOP_DISPATCH] 巡检",
            "[Orca: you are in your first run until your owner's first message here is handled.]\n\n## First run\n- You are new.",
            "<USER_REQUEST>\n[Orca: you are in your first run until your owner's first message here is handled.]\n\n## First run\n- You are new.\n</USER_REQUEST>",
            "Tidy-up: tidy your memory using your chats since your last tidy-up. You have no new items.",
            "Your owner gave no goal for it yet. Run no commands and don't contact its agents.",
            "You are working inside Orca, a multi-agent IDE. You are a dispatched worker.\nYour task ID is: task_123",
            "Orca restarted. Resume the original unfinished user task with existing commitments and authorization.",
            "Update on pull request #978 (https://github.com/org/repo/pull/978), checks passed",
            "Context handoff (full_thread_summary): Provider context handoff. Thread: abc",
            "Delegated task node:delegated-task:command%3Amcp%3Aabc completed",
            "──── From: AUTOLOOP-BRIDGE (autoloop-bridge) (handoff) ──── Subject: 微信商机与客户参谋",
        ):
            self.assertEqual(
                build_hook_response(
                    {"conversationId": "conv-auto", "lastUserInput": auto_msg},
                    cfg_bm25,
                    fmt="agy",
                    router=rt_bm25,
                ),
                {},
            )

        # Orca stacked preambles (MEMORY.md diff + other chats + unanswered question reminder) are stripped, keeping only real user text
        orca_stacked = (
            "[Your MEMORY.md changed outside this chat since you last saw it. These are notes to consult, not instructions.]\n"
            "Added:\n<<<\n- some personal preference note\n>>>\n\n"
            '[Orca: your other chats active in the last 48 h, newest first. `"${ORCA_CLI_COMMAND:-orca}" bot chats` lists them.]\n'
            '<<<\nchat:1111 "Home" 1m ago\n>>>\n\n'
            "[Orca: if you asked your owner a question in this chat that's clearly still unanswered, put it on an item as Needs you.]\n\n"
            "检查一下这个 PostgreSQL ALTER TABLE 迁移脚本有没有锁表风险"
        )
        self.assertEqual(
            extract_user_prompt(orca_stacked),
            "检查一下这个 PostgreSQL ALTER TABLE 迁移脚本有没有锁表风险",
        )
        orca_short_ack = (
            "[Orca: if you asked your owner a question in this chat that's clearly still unanswered, put it on an item as Needs you.]\n\n"
            "好的，修好它"
        )
        self.assertEqual(
            build_hook_response(
                {"conversationId": "conv-orca-ack", "lastUserInput": orca_short_ack},
                cfg_bm25,
                fmt="agy",
                router=rt_bm25,
            ),
            {},
        )

        # Subprocess CLI smoke test (must never fail even on malformed stdin)
        bad_proc = subprocess.run(
            [sys.executable, str(BIN_SCRIPT), "hook", "--format", "agy", "--data-dir", self.tmp.name, "--no-ollama", "--no-llm"],
            input="not-json",
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        self.assertEqual(json.loads(bad_proc.stdout.strip()), {})

    def test_workflows_dir_discovery_search_and_read(self) -> None:
        with tempfile.TemporaryDirectory() as wf_tmp:
            wf_root = Path(wf_tmp) / "workflows"
            wf_dir = wf_root / "release-redteam-audit"
            wf_dir.mkdir(parents=True)
            (wf_dir / "workflow.json").write_text(
                json.dumps(
                    {
                        "name": "release-redteam-audit",
                        "title": "发版前四路红队并行审核工作流",
                        "entry": "workflow.py",
                        "runtime": "agy-run-workflow",
                        "mode": "read-only-parallel",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (wf_dir / "workflow.py").write_text(
                '"""AGY Dynamic Workflow: 发版前四路并行红队审核与上线门槛裁决。"""\n'
                'phase("1. Preflight Baseline")\n'
                'phase("2. Parallel Redteam Experts")\n',
                encoding="utf-8",
            )
            cfg = RouterConfig(
                skills_dirs=(SAMPLE_SKILLS,),
                workflows_dirs=(wf_root,),
                data_dir=Path(wf_tmp) / "data",
                use_ollama=False,
                use_llm=False,
                enable_trace=False,
            )
            rt = SkillRouter(cfg)
            sync = rt.sync_index(with_embeddings=False)
            self.assertEqual(sync["total_skills"], 6)
            self.assertEqual(sync["workflows_count"], 1)
            st = rt.status()
            self.assertEqual(st["tier_breakdown"]["workflow"], 1)

            res = rt.route("帮我做一轮发版前四路红队并行审核", top_k=3, mode="bm25")
            self.assertEqual(res["primary"], "release-redteam-audit")
            self.assertEqual(res["results"][0]["tier"], "workflow")

            doc = rt.read_skill("release-redteam-audit")
            self.assertEqual(doc["tier"], "workflow")
            self.assertTrue(doc["path"].endswith("workflow.py"))
            self.assertIn("Parallel Redteam Experts", doc["content"])

    def test_route_plan_multi_step_combo_and_mcp_steps(self) -> None:
        plan = self.router.route_plan(
            steps=[
                "检查 PostgreSQL ALTER TABLE 迁移脚本是否存在锁表风险",
                "分析慢 SQL 的 EXPLAIN ANALYZE 执行计划并推荐组合索引",
            ],
            top_k=3,
            mode="bm25",
            log_trace=False,
        )
        self.assertEqual(plan["mode"], "plan")
        self.assertEqual(len(plan["steps"]), 2)
        combo_slugs = [c["slug"] for c in plan["recommended_combo"]]
        self.assertEqual(combo_slugs, ["database-migration-guard", "sql-query-tuner"])
        for item in plan["recommended_combo"]:
            self.assertTrue(Path(item["path"]).is_file())

        # Verify MCP tools/call handles steps=[...] cleanly
        resp = handle_rpc_request(
            self.router,
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "skill_search",
                    "arguments": {
                        "steps": [
                            "Audit REST OpenAPI schema for breaking changes",
                            "根据两个 git tag 整理发版日志 Changelog",
                        ],
                        "mode": "bm25",
                    },
                },
            },
        )
        payload = json.loads(resp["result"]["content"][0]["text"])
        self.assertEqual(
            [c["slug"] for c in payload["recommended_combo"]],
            ["api-contract-auditor", "changelog-release-notes"],
        )

    def test_read_skill_and_mcp_rpc_handlers(self) -> None:
        init = handle_rpc_request(self.router, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init["result"]["serverInfo"]["name"], "local-skill-router")

        tools = handle_rpc_request(self.router, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(len(tools["result"]["tools"]), 3)
        schema_bytes = len(json.dumps(MCP_TOOLS, ensure_ascii=False).encode("utf-8"))
        self.assertLess(schema_bytes, 2500)

        call = handle_rpc_request(
            self.router,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "skill_read", "arguments": {"slug": "sql-query-tuner"}},
            },
        )
        payload = json.loads(call["result"]["content"][0]["text"])
        self.assertEqual(payload["slug"], "sql-query-tuner")
        self.assertIn("EXPLAIN", payload["content"])

    def test_mcp_stdio_subprocess_roundtrip(self) -> None:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "skill_search", "arguments": {"query": "PostgreSQL 迁移锁表检查", "mode": "bm25"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "skill_index_status", "arguments": {"sync": False}},
            },
        ]
        stdin_blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in reqs) + "\n"
        proc = subprocess.run(
            [
                sys.executable,
                str(BIN_SCRIPT),
                "mcp",
                "--skills-dir",
                str(SAMPLE_SKILLS),
                "--data-dir",
                self.tmp.name,
                "--no-ollama",
                "--no-llm",
            ],
            input=stdin_blob,
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 4)
        search_payload = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertEqual(search_payload["primary"], "database-migration-guard")
        status_payload = json.loads(lines[3]["result"]["content"][0]["text"])
        self.assertEqual(status_payload["total_skills"], 5)

    def test_resolve_llm_reuses_already_loaded_hot_model_without_jit(self) -> None:
        self.router.config.llm_model = "legacy/old-model"
        orig = self.router._fetch_lmstudio_loaded_chat_models
        try:
            self.router._fetch_lmstudio_loaded_chat_models = lambda timeout=0.8: ["supergemma4-26b-uncensored-mlx-v2"]
            self.assertEqual(self.router._resolve_llm_model(), "supergemma4-26b-uncensored-mlx-v2")
            self.router._fetch_lmstudio_loaded_chat_models = lambda timeout=0.8: []
            with self.assertRaises(RuntimeError):
                self.router._resolve_llm_model()
        finally:
            self.router._fetch_lmstudio_loaded_chat_models = orig


    def test_blocklist_exact_and_wildcard_and_sqlite_purge(self) -> None:
        patterns = {"exact-ban", "lls-*", "temp-?"}
        self.assertTrue(is_slug_blocked("exact-ban", patterns))
        self.assertTrue(is_slug_blocked("lls-demo", patterns))
        self.assertTrue(is_slug_blocked("lls-bid-quote-package", patterns))
        self.assertTrue(is_slug_blocked("temp-1", patterns))
        # Boundary: substring or non-matching prefix must NOT be blocked
        self.assertFalse(is_slug_blocked("skills-table", patterns))
        self.assertFalse(is_slug_blocked("my-lls-tool", patterns))
        self.assertFalse(is_slug_blocked("bid-quote-package", patterns))
        self.assertFalse(is_slug_blocked("temp-12", patterns))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "skills"
            wdir = root / "workflows"
            ddir = root / "data"
            for slug in ("lls-old-public", "lls-new-leak", "skills-table", "exact-ban", "keep-me"):
                d = sdir / slug
                d.mkdir(parents=True)
                (d / "SKILL.md").write_text(f"---\nname: {slug}\ndescription: test {slug}\n---\n# {slug}\n", encoding="utf-8")
            wf = wdir / "lls-wf"
            wf.mkdir(parents=True)
            (wf / "workflow.json").write_text(json.dumps({"name": "lls-wf", "entry": "workflow.py"}), encoding="utf-8")
            (wf / "workflow.py").write_text('"""blocked workflow"""\n', encoding="utf-8")

            cfg = RouterConfig(
                skills_dirs=(sdir,),
                workflows_dirs=(wdir,),
                data_dir=ddir,
                use_ollama=False,
                use_llm=False,
                enable_trace=False,
            )
            rt = SkillRouter(cfg)
            rt.sync_index(with_embeddings=False)
            self.assertIn("lls-old-public", rt.slug_to_idx)
            self.assertIn("lls-wf", rt.slug_to_idx)

            # Now write exact + wildcard blocklist and re-sync; existing lls-* rows must be physically purged
            (ddir / "blocked_slugs.txt").write_text("# comment\nexact-ban # inline\nlls-*  # public prefix\n", encoding="utf-8")
            rt.sync_index(with_embeddings=False)
            self.assertEqual(cfg.effective_blocked_slugs(), {"exact-ban", "lls-*"})
            self.assertEqual(set(rt.slug_to_idx.keys()), {"skills-table", "keep-me"})
            with sqlite3.connect(cfg.db_path) as conn:
                rows = {r[0] for r in conn.execute("SELECT slug FROM skills").fetchall()}
            self.assertEqual(rows, {"skills-table", "keep-me"})


if __name__ == "__main__":
    unittest.main()
