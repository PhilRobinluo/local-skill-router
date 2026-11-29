"""Deterministic unit & MCP stdio integration tests for local-skill-router."""

from __future__ import annotations

import json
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

from local_skill_router.config import RouterConfig
from local_skill_router.mcp_server import MCP_TOOLS, handle_rpc_request
from local_skill_router.parser import detect_vendor_prefixes, should_skip_dir
from local_skill_router.router import SkillRouter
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


if __name__ == "__main__":
    unittest.main()
