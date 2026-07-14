# CHECKPOINT — autonomous-agent-prediction-beta

> 恢复入口：先读本文件，再看 `TODO.md`（未来工作）与 `LOG.md`（历史）。
> 比赛：https://www.kaggle.com/competitions/autonomous-agent-prediction-beta
> 截止：2026-08-06 23:59 UTC。指标 ROC AUC。每 session：60 分钟 / $2 LLM / 30 次提交 / 选 2 个最终提交。

## 关键事实（不易再发现的）

- **官方 evaluator 需要 Docker**：`Evaluation` 默认建 `DockerSandbox(image="gcr.io/kaggle-images/python")`（几十 GB）。本机磁盘只剩 ~20Gi，装不下 → 用 `scripts/run_local_eval_nodocker.py`（自写 `LocalSandbox`，subprocess + tempdir，已冒烟测试通过）。
- **`Evaluation(config, metric, sandbox=…)` 接受自定义沙箱**；传入时**不会**自动 initialize——runner 必须自己写入 `train.csv`/`test.csv`/`sample_submission.csv`（官方也只给这三个文件，agent 看不到 DATA.md/target_col.txt/solution.csv）。
- **直连模式只支持 Gemini 系模型**（`GEMINI_API_KEY`）：models.yaml 的 path 是 OpenRouter 风格 `openai/<vendor>/<model>`，直连时只有 `openai/google/*` 被改写成 `gemini/<alias>`；其他 vendor 需要 `MODEL_PROXY_URL`+`MODEL_PROXY_API_KEY`（OpenRouter 兼容端点）。
- **LLM key 未解决**（用户决策）：本机未确认有 GEMINI/OpenRouter key；不要扫其他项目的 .env 找 key（权限层会拦，且属用户决策）。
- **agent 目录里不能有 `__pycache__`/`.pyc`**：官方 validator dry-run 编译直接 FAIL。本地跑过 skill 脚本后要清理（`find … -name __pycache__ -exec rm -rf {} +`）。`scripts/package_submission.py` 打 zip 时已排除。
- 16 个可见数据集：500–50k 行、10–32 列，全部 `row_id`/`target`，solution.csv 带 Usage=Public/Private 划分；风格像 Kaggle Tabular Playground 合成数据。
- validator 用法：`.venv/bin/python competition_data/validate_submission.py --agent-dir <绝对路径>`（相对路径会错误地拼到 competition_data 下）。

## 当前状态（2026-07-13）

- venv：`.venv/`，官方 requirements + 两个 wheel 已装好（pandas 2.3.3 / sklearn 1.9.0）。
- `submissions/01_starter/` 通过官方 validator（7 tools 编译成功），`submission.zip` 干净（7 文件）。**尚未上传 Kaggle，尚未跑过端到端 LLM eval。**
- **starter 的 target_col.txt 依赖已修复**（harness 根本不提供该文件；skill 脚本现在自动推断目标列，详见 LOG 2026-07-13）。
- **16 数据集 sweep 完成，零失败**（5–40s/数据集）。基线已迭代到 v3：ET + HGB + 正则化 logistic +（n<3000 时）强正则 HGB 变体，blend=CV 前二均值 → **较 v1 平均 +0.0056 Private，8 涨 0 跌**；logistic 在 6/16 上 CV 最优（合成数据准线性）。双最终「CV-best 单模 + blend」在全部数据集命中候选最优（oracle gap 0.00007）。表：`submissions/01_starter/output/sweep/summary.md`（v1 存 `sweep_v1/`），分析：`docs/competition-notes.md`。
- **第二个真实 bug 已修**：SKILL.md 的 `run_skill_script` 示例参数签名错误（真实工具是 `file_path=` + args 为 dict/list，不是 `script_name=` + shell 字符串；官方 demo 也写错了）——已按 ADK `skill_toolset.py` 真实 schema 修正。
- **e2e 干跑通过**：LocalSandbox + `Evaluation` + `compile_submission` 全链路 OK（工具集含 read_file），只差 LLM key。
- 本目录已 `git init` 并提交（本地 repo，无 remote）。

## 操作手册

```bash
cd /Users/jamie/Documents/Promptfoo/autonomous-agent-prediction-beta
.venv/bin/python scripts/package_submission.py                    # 打包 zip
.venv/bin/python competition_data/validate_submission.py \
  --agent-dir "$PWD/submissions/01_starter/agent"                 # 官方校验
.venv/bin/python scripts/sweep_baselines.py                       # 16 数据集基线扫描
.venv/bin/python scripts/run_local_eval_nodocker.py \
  --submission-dir submissions/01_starter/agent --dataset train_01  # 端到端（需 LLM key）
```

## Kaggle 榜单状态（2026-07-14）

- **v3 与 v6 public 都 = 0.817**（排名 35/120，gemini 版）。榜首 0.830；0.817 原本就 11 队扎堆 ≈ demo 收敛带。
- ⭐ **LB 负结果**：v6 的离线 +0.0072（LightGBM+CatBoost+NaN，12/16 零回退）**public 零兑现**（两次同分到 3 位）。→ **停止 baseline 模型堆砌**（public 无回报 + 过拟合可见集）。v6 保留（private 多数据集或兑现）。
- **agent 日志拿不到**：CLI `episodes`/`logs` 是 simulation 类比赛功能，此赛无 episodes；COMPLETE 提交网页只给分数（ERROR 才有失败摘要）。只能靠分数这个黑盒信号。
- ⭐ **cross-AI 战略结论（Claude + gpt-5.5，各自独立，2026-07-14，详见 `docs/cross-ai-audits/2026-07-14-agent-architecture/SYNTHESIS.md`）**：双方独立一致 = 终点是**确定性 declarative batch AutoML agent**（LLM 只写 config 禁写代码，为可靠性+省预算+private 稳健，**非**为突破 public 0.817）；0.817 是 public 那个隐藏集的天花板不是我们上限，别追 public；按 policy 在 16 集评估（gpt-5.5 建议 LODO）；最终两选要 diverse；public 只当 canary。**用户选路径 B（增量起步）**。seed ensembling 实测仅 +0.001（树种子方差小），"用满预算"主力是宽超参网格（CV 现场选/adaptivity），非 seed 平均。
- ⚠ **提交只能用 gemini 系**：deepseek-v3.2 在官方 proxy 过载（RateLimitError×100 → ERROR）；deepseek 只做本地测试大脑。
- ⚠ **每日提交配额 ≈ 2**（推断）：当日 deepseek(ERROR)+gemini(0.817) 两次后，第 3 次 v4 上传 **400 Bad Request**（ERROR 也计数）。等 UTC 午夜重置再传。
- **v6 已上传，public = 0.817**（= v3，public 天花板）。当前主力仍是 `submissions/01_starter/`（gemini-3.5-flash）。

## 光标（下一步）—— 路径 B（增量起步，用户选定 2026-07-14）

1. **进行中：B 第一步 = 适度宽超参网格**（train_baselines 加 lightgbm_deep + catboost_deep，让 CV 现场按数据集选深浅 = adaptivity/用满预算主力）。**v7 sweep 验证中**（`sweep_v6` 存旧版）；净正且 policy-level 不回退才保留，否则回滚（同 v5 处理）。
2. **B 第二步 = diverse 双最终选择**：用 v7 sweep 的多候选预测，离线模拟"稳健 CV blend + 低相关备选"vs 现状"CV-best 单模 + blend"，policy-level 选更优。
3. **B 之后 → 路径 A（declarative batch 重构）**：cross-ai 共识的终点（profile/batch.yaml/train_batch/select 脚本 + 禁 agent 写代码 + Golden-Rule prompt），根治 agent 写代码浪费、保 private 下限。B 验证完增量收益后再评估 A 的投入。
4. **提交纪律**：配额 ≈2/天 UTC 午夜重置；只在离线 sweep 净正 + e2e 冒烟后，攒"有把握的合版"再传，别浪费配额。别再单纯堆固定模型（v3=v6=0.817 已证 public 零回报）——增益必须来自 adaptivity/泛化，不是 hardcode 可见集最优。

## e2e 已验证（2026-07-13）

- **LLM 方案已落地**：用户 DeepSeek key + `scripts/model_proxy_shim.py`（先启 shim 再跑 eval；`deepseek-chat`=deepseek-v4-flash）。`submissions/02_deepseek/`（deepseek-v3.2）为本地+正式主力变体。
- train_01：private **0.7127** = 离线 v3 oracle，8.2 分钟，$——（计价修复前）。
- train_13（全修复后验证）：private **0.6615**，**超离线 v3 policy(0.6408) +0.021**；21 提交选 2（其 best private 0.6619，选择损失仅 0.0004）；run_skill_script 一次成功、零文件系统扫描、成本计价正常（$0.22，1.26M tokens，86% 缓存命中）。

## 链接

- 任务/约束/风险与实验计划：`docs/competition-notes.md`
- 官方 demo notebook：`references/demo_notebook/`
- wheel 源码解包（临时）：`/tmp/kk_wheel`、`/tmp/adk_wheel`
