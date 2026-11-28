---
name: sql-query-tuner
description: >
  Analyze slow SQL queries using EXPLAIN ANALYZE plans, recommend composite indexes,
  rewrite N+1 subqueries, and estimate cardinality bottlenecks.
---

# SQL Query Tuner

## Workflow
1. Inspect `EXPLAIN (ANALYZE, BUFFERS)` output.
2. Identify sequential scans, hash spills, and stale statistics.
3. Propose minimal covering indexes and verify rewritten execution cost.
