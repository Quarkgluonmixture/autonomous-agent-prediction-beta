# CHECKPOINT — autonomous-agent-prediction-beta

> **状态：比赛已结束、项目已收尾（2026-08-07）。** 没有进行中的工作。
> 恢复入口：本文件 → `docs/final-results.md`（赛果与复盘）→ `LOG.md`（历史与为什么）。
> ⚠ **已公开**：https://github.com/Quarkgluonmixture/autonomous-agent-prediction-beta （PUBLIC）。
> **双分支**：本地 `master` = 完整工作历史（CHECKPOINT/TODO/references/cross-ai transcript 都 gitignored）；
> 远程 `origin/main` = clean 公开版。改公开内容 = 切 main 改 + push；**别把 CHECKPOINT/TODO/references 推到 main**。

## 最终成绩

| | 分数 | 名次 |
|---|---|---|
| Public | 0.818 | 286 / 571 |
| **Private（定榜）** | **0.780** | **131 / 571** |

榜首 private 0.783。我们五次 COMPLETE 提交的 private：v3 0.780 / v6 0.779 / **v8 0.782** / v9 0.779 / v11 0.780。
**v8（public 最低的那版）private 最好**，并列第 2–27 名；因为没手动指定最终两选，Kaggle 按 public 自动挑了
v9 + 一个 0.817，v8 被挤掉 → 差 0.002 AUC = 110 个名次。数据、复盘、复现命令全在 `docs/final-results.md`。

## 留给下一个比赛的结论（durable）

1. ⭐ **两把尺子同名不同物**。"agent 在一次运行内用内层 public 半分挑自己的候选"（社区量化，成立）
   ≠ "跨提交、跨版本追外层 Kaggle public 榜"（我们 8-03 的外推，**实测错**）。
   全场实测：Spearman(public, private) = 0.404；竞争带（public ≥ 0.80，n=475）**只有 0.142**；
   public 第 1/2/3 名在 private 上是 361/424/337 名。
2. ⭐ **文档里的结论不等于系统里的决定**。7-15 的 CHECKPOINT 已经写下"建模到顶、押 private、
   当前最终提交 = v8"，private 把每一句都证实了——但那句话从没变成 Kaggle 网站上的一次点击。
   **凡是"最终选择/最终版本"，收尾时必须去承载它的系统里确认状态，而不是在 repo 里写一遍。**
3. **防御性工作才是兑现的工作**：v8 相对 v6 只加了可靠性（floor-first 早提交保底、禁自写代码 debug），
   public 最低、private 最高。205 个只提交 1 次的队伍 private 均值 0.7609 = 头号失败仍是"跑完什么都没交"。
4. **提交次数的回报在 private 上 4–5 次就饱和**（1 次 0.7609 → 4–5 次 0.7791 → 21+ 次 0.7802），
   同期 public 一路涨到 0.8240。之后的迭代买到的全是 public 分。
5. **离线 sweep 比两个榜都好用**：16 个可见集能把改动定价到 ±0.002 带区间；public 分辨率不够、private 看不见。
6. ⚠ **未确证的机制问题（留着，别当结论用）**：8-03 采纳的"public/private = 同一份 10,000 test 行对半分"
   对**内层**（agent 一次运行内、`solution.csv` 的 `Usage` 列）是可验证为真的，但**解释不了榜面**：
   我们 5 次提交的 public−private 差稳定在 0.037–0.039，且全场 public 铺开 ~0.04 而 private 只有 ~0.006。
   更像"外层 private 来自另一个/多个隐藏数据集或多集平均"。**下次别把内层机制直接套到外层。**

## 技术事实（下次再碰这类 agent 比赛会用到）

- **官方 evaluator 要 Docker**（几十 GB 镜像）→ 本仓库自写 `scripts/run_local_eval_nodocker.py`（LocalSandbox：
  subprocess + tempdir），端到端一次 $0.05–0.22。`Evaluation(config, metric, sandbox=…)` 传自定义沙箱时
  **不会**自动 initialize，runner 要自己写 train/test/sample_submission 三个 CSV（官方也只给这三个）。
- **ADK skill 脚本从临时目录执行**（`skill_toolset.py` 会 chdir）→ 相对路径必挂；脚本内要有 resolve_input/output 兜底。
  官方 demo 同样中招。`run_skill_script` 真实签名是 `file_path=` + args 为 dict/list（demo 文档写错）。
- **沙箱不提供 `target_col.txt`** → 目标列必须从 train/test 列差集或 sample_submission 推断。
- **`pd.read_csv` 在 `train_14/test.csv` 上静默 segfault**（pandas 2.3.3，C/python/chunked 全中）→ 必须 `engine="pyarrow"`。
- **agent 目录里不能有 `__pycache__`/`.pyc`**，官方 validator dry-run 编译直接 FAIL。
- **上传的 zip 必须叫 `submission.zip`**，否则 400 Bad Request（不创建提交）。sub-agent yaml 的
  `skills:`/`agent_tool.config_path` 不能带 `../`（从包根解析）。
- **赛末按模型拥挤度选模型，不按强度**：`gemini-3.1-flash-lite`（106 队共用的社区模板首选）赛末
  429 RESOURCE_EXHAUSTED 直接 ERROR；`gemini-3.5-flash` 两次都跑完。失败原因 CLI 不给，要用 Python API 的 `error_description`。
- **配额**：`max_daily_submissions = 1`（8-04 起；早期是 2）。**ERROR 不占配额**（8-05 实测），
  但**因文件名被拒的 400 似乎占**。v9 那种用满 60 分钟的 agent 一次提交约 2 小时才出分。
- **信息源**：`kaggle kernels list --competition <c> --sort-by voteCount`——社区公开 notebook 才是主力情报，
  discussion 不是。7-14 只扫 discussion 是这个项目最大的信息盲区。

## 操作手册

```bash
cd /Users/jamie/Documents/Promptfoo/autonomous-agent-prediction-beta
.venv/bin/python scripts/package_submission.py                       # 打包 zip（必须叫 submission.zip）
.venv/bin/python competition_data/validate_submission.py \
  --agent-dir "$PWD/submissions/01_starter/agent"                    # 官方校验（要绝对路径）
.venv/bin/python scripts/sweep_baselines.py                          # 16 数据集基线扫描
.venv/bin/python scripts/run_local_eval_nodocker.py \
  --submission-dir submissions/01_starter/agent --dataset train_01   # 端到端（需 LLM key）
.venv/bin/python scripts/leaderboard_postmortem.py --public-csv <csv> # public vs private 复盘
```

## 目录

- `submissions/01_starter/` — 最后一版自研 agent（v11）。`02_deepseek/` 本地测试变体（停在 v6 结构）。
  `03_community_freeroll/` 社区 0.824 模板原样物化（对照锚点）。`04_hybrid/` 他们的三阶段外壳 + 我们的 portfolio。
- `docs/final-results.md` — 赛果 + 复盘（公开）。`docs/competition-notes.md` — 任务格式与逐数据集分析。
  `docs/cross-ai-audits/` — cross-AI 战略复盘。`references/community_notebooks/` — 社区情报（不推 main）。
