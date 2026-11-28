---
name: changelog-release-notes
description: >
  根据两个 Git tag 之间的提交记录自动整理发版日志（Changelog）与面向用户的中英文 Release Notes，按新功能、修复、破坏性变更分类。
---

# 发版日志与 Release Notes 生成器

## 执行步骤
1. 拉取两个 tag 之间的 `git log --oneline`。
2. 过滤内部 chore/test 提交，提炼用户可感知变更。
3. 输出 `CHANGELOG.md` 段落与简短发布公告。
