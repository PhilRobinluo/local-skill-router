---
name: database-migration-guard
description: >
  检查 PostgreSQL / MySQL 数据库表结构迁移脚本（ALTER TABLE / 索引变更）是否存在锁表风险、回滚缺失或零停机兼容隐患。
---

# 数据库零停机迁移审查

## 审查项
1. 禁止无 `CONCURRENTLY` 的大表加索引。
2. 禁止一次性改名或删列，必须走 expand-and-contract 两阶段迁移。
3. 校验每条迁移是否附带可逆 down 脚本。
