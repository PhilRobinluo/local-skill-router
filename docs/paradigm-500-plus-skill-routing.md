# 500+ Skill 智能调度标准范式（V1.0）

> 适用场景：当你沉淀的 Agent Skill 从几十个长到 **500+ 个**，系统提示词被描述文本塞爆、闲聊疯狂误触发、英文技能中文搜不到。  
> 核心思路：**把宿主上下文开销压成恒定 O(1)（3 个极简 MCP 工具 ≈ 1.5 KB），把检索、消歧和「什么时候闭嘴」下沉到一个零微调、纯本地、可容灾的 4 阶非对称漏斗里。**

---

## 一、先判边界：你真的需要这套范式吗？

| Skill 数量 | 推荐做法 | 原因 |
| :--- | :--- | :--- |
| **< 30 个** | 直接全量注入 System Prompt | 零工具调用延迟，性价比最高，别过度工程化 |
| **30 – 100 个** | 静态元索引 Skill（渐进式披露） | 维护一个目录索引文件按需读取，零额外组件 |
| **100 – 2,000 个** | **本范式：本地混合检索 + 弃权级联 MCP** | 固定 ~1.5 KB 开销，毫秒级分流，防误触发，跨宿主通用 |
| **> 2,000 个 / 强多步 DAG** | 参考微调双阶段检索或能力树 OS | 如 `SkillRet` / `AgentSkillOS` 方向，需专门训练与编排层 |

真实痛点样本（实测自一个 **560 个** 真实双语 Skill 生产库）：

- 仅 `description` 汇总就达 **133,758 字**（约 8–10 万 Token），正文共 **6.55 MB**；
- **157 个（28.0%）** 是纯英文简介，中文提问时关键词检索天生失明；
- 仅 **24 个（4.3%）** 写了明确的 `When NOT` 禁触边界；
- 余弦相似度 `>= 0.78` 的孪生高重叠 Skill 对高达 **101 对**。

---

## 二、2026 现有方案横评（为什么还要单独定一版范式？）

| 项目 / 论文 | 核心路线 | 指标 / 活跃度 | 适用与局限 |
| :--- | :--- | :--- | :--- |
| [mattpocock/skills (`ask-matt`)](https://skills.sh/mattpocock/skills/ask-matt) | 静态路由 Skill（在目录里选） | 96 万+ installs | 小型单一仓库最轻便；Skill 破百后列表本身撞预算 |
| [Vibe-Skills](https://github.com/foryourhealth111-pixel/Vibe-Skills) | 智能 Skill 路由与工作流编排 | ★3,882 · 2026-11 | 偏完整编排框架（SkillsBench +21.12 pp, −29.6% tokens） |
| [hermes-jev-skills](https://github.com/kerpopule/hermes-jev-skills) | 云端 Jev 驱动模型/技能选择 | ★1,401 · 2026-11 | 能力面广，但依赖外部云端 Jev 接口 |
| [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router) | 推理层信号驱动路由（`arXiv:2603.04444`） | 活跃开源 | 重点是路由**大模型与算力**，不是本地 `SKILL.md` 目录 |
| [SkillRouter](https://github.com/zhengyanzhao1997/SkillRouter) | 1.2B 正文感知检索 + 重排（`arXiv:2603.22455`） | 学术开源 | 精度高，但需微调 1.2B 权重，重 Hit@1、弱弃权评估 |
| [AgentSkillOS](https://github.com/ynulihao/AgentSkillOS) | 递归能力树 + DAG 编排（`arXiv:2603.02176`） | 学术开源 | 面向 20 万生态级任务编排，个人/小团队接入偏重 |
| [SkillRet](https://github.com/ThakiCloud/SKILLRET) | 1.8 万 Skill 基准 + 微调向量/重排（`arXiv:2605.05726`） | 学术基准 | 适合研究微调检索器，不提供开箱即用本地 MCP |
| [mcp-skillset](https://github.com/bobmatnyc/mcp-skillset) | 向量 + 知识图谱混合 MCP | ★19 · 2026-03 | 同样走 MCP 动态发现，但缺少显式弃权门禁与盲测消融 |
| **本范式（`local-skill-router`）** | **零微调 · 纯本地 · 弃权感知 4 阶非对称级联 MCP** | **盲测 93.8% H1 / 0% 误触 / 49.7ms** | 填补「100–2,000 双语 Skill + 离线零泄漏 + 学会闭嘴」空白 |

> 安全提示：搜索生态中偶见 Radicle 等非 GitHub 独立源相关脚本，未经主流平台安全审核，不建议在主力机直接运行。

---

## 三、标准架构：5 层可复刻范式

核心设计原则：**别用本地大模型打蚊子，也别用 3ms 关键词猜隐喻。把每一层放在它最擅长的耗时阶梯上。**

```mermaid
flowchart TD
    Q["用户自然语言请求"] --> S0

    subgraph L1["Layer 1 · 恒定契约 (O(1) ≈ 1.5 KB)"]
        M["MCP 仅暴露 3 个工具: skill_search / skill_read / skill_index_status"]
    end

    subgraph S0Box["Stage 0 · 双语词法热头 (~3ms · 0 GPU · 0 LLM)"]
        S0["BM25 (中文 2-gram 去单字刷分 + 英文/技术词 x1.6)<br/>索引: slug + description + 盲合成口语 + 正文标题"]
        S0 --> G0{"非受限 且 norm_bm1 >= 2.20 且 Top1/Top2 >= 1.45 ?"}
    end

    G0 -->|"是 (约 50-59% 明确任务)"| Hit0["3ms 直接命中返回"]
    G0 -->|"否"| S1

    subgraph S1Box["Stage 1 · 语义冷尾防火墙 (~30ms · 0 LLM)"]
        S1["本地 bge-m3 仅比对干净 Meta 向量 (~2.2 MB)<br/>锐化 RRF (k=20, pool=60) + 同前缀套件限流 (<=2)"]
        S1 --> G1{"top_cos < 0.49 ?"}
        G1 -->|"是 (50-75% 闲聊/泛问答)"| Rej["30ms 直接弃权返回 NONE"]
        G1 -->|"否"| G2{"BM25#1 == Dense#1 且 cos >= 0.58 且 margin >= 0.03 ?"}
        G2 -->|"是 (约 10% 双路一致)"| Hit1["30ms 双路确认返回"]
    end

    G2 -->|"否 (约 25% 真灰区)"| S2

    subgraph S2Box["Stage 2 · 本地枚举终审 (~650ms)"]
        S2["严格 JSON Schema: primary (Top-7 真实 slug 或 NONE) + confidence (0-1)<br/>system 与 user 角色隔离 · 关闭思考链 · 反触发规则"]
        S2 --> Out["唯一 Skill 或 NONE"]
    end
```

### Layer 1：恒定契约层 + 冷热分仓（跨宿主通用）

**前提铁律：先把 500+ 个 Skill 放进单独的冷仓库/独立目录（例如 `~/skill-vault/skills`）。**  
如果 500 个 Skill 依然留在 `~/.agents/skills/` 或 `~/.claude/skills/` 这类宿主默认自动扫描的目录里，所有 Harness 照样会全量塞进提示词，装了路由器也白省 Token。正确拆法：

- **热目录（`~/.agents/skills/` 等）**：只留 5–15 个天天必用的核心 Skill（甚至留空）；
- **冷库（`~/skill-vault/skills` 独立仓库/目录）**：收纳 500+ 个全量/长尾 Skill，不被任何宿主自动扫描，单独用 Git 做版本管理，再把 `SKILL_ROUTER_SKILLS_DIR` 指向这里。

不管宿主是 Claude Code、Codex、Cursor 还是其他支持 stdio MCP 的客户端，**永远只挂载 3 个工具**（总 Schema 约 1.5 KB）：
1. `skill_search(query)`：只推荐 0–1 个最匹配技能（或返回 `NONE`），**绝不直接执行技能**；
2. `skill_read(slug)`：命中后才按需读取对应 `SKILL.md` 正文；
3. `skill_index_status()`：只读检查索引健康度、覆盖量与降级状态。

### Layer 2：增量索引与离线盲合成（建一次，长期复用）
- 用 `mtime + sha256` 增量更新 SQLite，自动跳过备份目录；
- **跨语言补齐（不改任何原始 `SKILL.md`）**：离线让本地小模型只读单个 `SKILL.md`，预先生成 1 句 ≤35 字中文概括 + 4–5 条大白话查询句；
- **关键分工**：这些盲合成口语**只喂给稀疏 BM25**（靠 IDF 保护区分度），**稠密 `bge-m3` 向量永远只存干净的原始简介**，防止语义涂抹把闲聊余弦底噪抬高。

### Layer 3：4 阶非对称级联 + 3 态断电容灾
- **Stage 0（词法热头，~3ms）**：关掉多字中文单字 Unigram 刷分，给英文和技术标识符 `×1.6` 权重，瞬间解决一半以上明确任务。
- **Stage 1（语义防火墙，~30ms）**：`top_cos < 0.49` 直接弃权返回 `NONE`；BM25 与向量双路第 1 名一致且拉开 margin 直接放行；RRF 常数从教材 `k=60` 锐化到 **`k=20`**，同一批量导入套件限流 `<= 2` 个候选防止刷屏。
- **Stage 2（枚举终审，~650ms）**：只接 ~25% 真正疑难灰区（口语隐喻、孪生冲突、含技术热词的科普负例），用严格枚举 JSON Schema `{primary, confidence}` 在 Top-7 真实 slug + `NONE` 里拍板。
- **3 态容灾（FMEA）**：向量服务离线 → 自动退化为「双语 BM25 + 本地 LLM」；LLM 离线 → 退化为「混合 RRF (~33ms)」；全部离线 → 退化为「双语 BM25 (~6ms)」。任何组件挂掉都不阻塞主 Agent。

### Layer 4：三明治防过拟合评测（决定能不能真上线）
- **开发集（100 题）**：日常看错题、提单一机制假说、KEEP / DISCARD；
- **物理锁死盲测集（60 题）**：调参全程不看，定稿后一次性盲考；
- **AST 反作弊门禁**：自动扫描源码，禁止硬编码任何具体 Skill 名或评测题子串；
- **4 条硬红线**：禁触违例 `== 0`、负例误触发率 `<= 2%`、正例 P95 `<= 1200ms`、反作弊通过。

### Layer 5：运行日志反哺元数据治理（最后一公里）
**路由器只能放大边界清晰的库。** 定期从 `router_trace.jsonl` 抽两类样本：
1. 反复互撞的孪生 Skill → 合并或去重；
2. 反复被“问概念却误触发执行”的 Skill → 补写一句明确的 `When NOT to use`。

---

## 四、实测成绩单（560 真实 Skill · 60 题物理锁死盲测）

| 冻结方案 | 盲测主分 | Strict Hit@1 | Hit@3 | 负例拒答 TNR | 误触发 FPR | 禁触违例 | 正例 P50 | 依赖向量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 常规混合基线（`v2`） | `82.50` | 91.7% | 91.7% | 91.7% | 8.3% | 1 | 1955.9 ms | 是 |
| 常规纯 BM25 + LLM | `75.00` | 83.3% | 83.3% | 83.3% | 16.7% | 2 | 1682.2 ms | 否 |
| 本范式轻量档（`--no-ollama`） | `82.08` (+7.08) | 89.6% | 93.8% | 91.7% | 8.3% | **0** | 1207.6 ms *(Dev 4.8ms)* | **否** |
| **本范式满血 4 阶（推荐）** | **`92.64` (+10.14)** | **93.8%** *(孪生 96.7%)* | **95.8%** | **100.0%** | **0.0%** | **0** | **49.7 ms** *(Dev 3.2ms)* | 可选 |

### 6 组减法消融（证明无冗余零件，Dev 基线 `96.76` 分）

| 移除模块 | 掉分 | 直接退化后果 |
| :--- | :---: | :--- |
| Stage 1 语义防火墙 (`bge-m3`) | **`-10.51`** *(盲测 `-10.56`)* | 盲测误触发从 `0%` 涨到 `8.3%`，中位延迟跳入慢峰 |
| Stage 2 本地 LLM 枚举裁判 | **`-8.95`** | 负例误触飙到 `25%`，出现禁触违例 |
| 双语分词升级（去单字刷分 + EN×1.6） | **`-5.12`** | 中文句里关键英文技术词被单字淹没 |
| 离线盲合成口语（仅喂 BM25） | **`-3.44`** | Pos P95 暴涨至 `1902ms` |
| 同前缀套件限流 (`<=2`) | **`-2.67`** | 批量导入工具族霸榜挤掉目标 Skill |
| Stage 0 词法热头 | **`-2.17`** | 一半以上明确任务白跑向量，P50 慢 17 倍 |

---

## 五、直接省掉弯路的 7 条反常识结论

1. **轻量判别式模型（如 287M CPU `GLiNER2.5`）做动态 560-Skill 路由会崩盘**（实测 Strict Hit@1 仅 `3.3%`），它更适合固定 4–8 类的消息/工单分诊；动态路由请用严格枚举小 LLM。
2. **禁止把候选 slug 压缩成数字序号（`"0".."6","N"`）**：虽然省了 11 个 Token，但丢掉了自回归语义注意力对齐锚点，准确率显著下降。
3. **禁止为了蹭 KV-Cache 把候选列表塞进 `user` 角色**：打破 `system`（规则与菜单）与 `user`（待判请求）隔离后，Hit@1 下跌 `3.8%–5%`。
4. **双字段 `{"primary", "confidence"}` 稳定胜过单字段 `{"primary"}`**（高出 `+2.5%–3.8%`），不要改成 `0–100` 整数标度（易发生 `0.9` vs `90` 混乱）。
5. **合成口语只能喂 BM25，不要混进单向量**：混进 `bge-m3` 会语义涂抹，把负例余弦底噪抬高并击穿 `0.49` 防火墙。
6. **超过 3 字的中文文本关掉单字 Unigram，并给英文/技术词 `×1.6`**：单点最大精度杠杆（`+5.12` 分）。
7. **小目录别照抄 RRF `k=60`**：在 <1,000 文档目录里应锐化至 `k=20, pool=60`；且**必须留物理锁死 Holdout**（没有盲测，光看开发集很容易误删掉真正负责泛化的语义层）。

---

## 六、3 档零门槛接入路线（直接抄作业）

```bash
# Level 1 · 5 分钟体验（零模型、零依赖，用内置示例技能目录）
python3 bin/local-skill-router sync --skills-dir ./examples/sample-skills --data-dir ./.cache/demo --no-ollama
python3 bin/local-skill-router search "检查 PostgreSQL ALTER TABLE 锁表风险" \
  --skills-dir ./examples/sample-skills --data-dir ./.cache/demo --mode bm25

# Level 2 · 15 分钟轻量档（免向量，仅需任意本地 OpenAI 兼容小模型；注意指向独立冷库，别指 ~/.agents/skills）
export SKILL_ROUTER_SKILLS_DIR="$HOME/skill-vault/skills"
export SKILL_ROUTER_NO_OLLAMA=1
python3 bin/local-skill-router sync
python3 bin/local-skill-router status
python3 bin/local-skill-router mcp

# Level 3 · 30 分钟满血档（本地 Ollama bge-m3 + 本地 LLM + 离线盲合成）
ollama pull bge-m3:latest
unset SKILL_ROUTER_NO_OLLAMA
python3 bin/local-skill-router sync
python3 bin/local-skill-router synth --workers 4
python3 bin/local-skill-router mcp
```

最小 MCP 注册示例（`mcp.json`）：

```json
{
  "mcpServers": {
    "skill-router": {
      "command": "python3",
      "args": ["/path/to/local-skill-router/bin/local-skill-router", "mcp"],
      "env": {
        "SKILL_ROUTER_SKILLS_DIR": "/path/to/your/skill-vault/skills",
        "SKILL_ROUTER_DATA_DIR": "/path/to/local-skill-router-data",
        "SKILL_ROUTER_LLM_URL": "http://127.0.0.1:1234/v1",
        "SKILL_ROUTER_OLLAMA_URL": "http://127.0.0.1:11434"
      }
    }
  }
}
```

---

## 七、可复现性与隐私声明

- 本范式中的 560 技能实测数据均来自私有双语生产库的**聚合指标**，未公开任何私有技能原文、个人路径或对话记录；
- 公开复现评测（含弃权门禁消融与自动化隐私扫描脚本）已拆分至独立合成数据仓（`paper-skill-abstention-router`），仅使用英文合成 Skill 与合成查询，支持离线复现；
- 完整零依赖实现位于 `local-skill-router`（`MITNC-1.0` 协议：对所有人按 MIT 放行，仅排除 Anthropic, PBC）。
