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
- **下一步诊断（需用户，登录墙）**：看 v6 提交页 agent 日志——public LB 几个隐藏集？agent 最终选了什么模型？→ 定位瓶颈。
- ⚠ **提交只能用 gemini 系**：deepseek-v3.2 在官方 proxy 过载（RateLimitError×100 → ERROR）；deepseek 只做本地测试大脑。
- ⚠ **每日提交配额 ≈ 2**（推断）：当日 deepseek(ERROR)+gemini(0.817) 两次后，第 3 次 v4 上传 **400 Bad Request**（ERROR 也计数）。等 UTC 午夜重置再传。
- **v6 已就绪待传**（`submissions/01_starter/submission.zip`，validator 通过）：LightGBM + CatBoost + 梯度提升原生吃 NaN + 反 public-overfit 纪律 prompt。**累计离线 +0.0072 vs 已上榜 v3，12/16 改善零回退**（train_05 e2e 提交 27→10、追平基线）。**下次配额可用时第一件事就传它。**

## 光标（下一步）

1. **配额重置后立刻传 `01_starter/submission.zip`**（v6），拿 LB 反馈，对比 0.817。**已挂后台自动重试循环**（每 30min 试一次，配额恢复即传，~15h 上限）；若 session 中断循环会断，届时手动 `kaggle competitions submit -c autonomous-agent-prediction-beta -f submissions/01_starter/submission.zip -m "v6..."`。传成功后挂评分 monitor 看分。
2. ⚠ **传 v6 前先别再堆离线建模增益**：16 可见集是有限样本，已连续优化 3 轮（v4 LightGBM+NaN / v6 CatBoost），继续抠有过拟合可见集风险。**v6 的 +0.0072 需 LB 反馈验证迁移率**（可见集增益→隐藏集增益）再决定下一步方向。
3. 传 v6 前可做的（不占配额、非过拟合）：多数据集 e2e 质量保证（train_02/12 等，确认 v6 agent 端到端可靠 + 纪律行为跨数据集稳定）。
4. 每次只攒"有把握的合版"再传，别浪费 ≈2/天 的配额。

## e2e 已验证（2026-07-13）

- **LLM 方案已落地**：用户 DeepSeek key + `scripts/model_proxy_shim.py`（先启 shim 再跑 eval；`deepseek-chat`=deepseek-v4-flash）。`submissions/02_deepseek/`（deepseek-v3.2）为本地+正式主力变体。
- train_01：private **0.7127** = 离线 v3 oracle，8.2 分钟，$——（计价修复前）。
- train_13（全修复后验证）：private **0.6615**，**超离线 v3 policy(0.6408) +0.021**；21 提交选 2（其 best private 0.6619，选择损失仅 0.0004）；run_skill_script 一次成功、零文件系统扫描、成本计价正常（$0.22，1.26M tokens，86% 缓存命中）。

## 链接

- 任务/约束/风险与实验计划：`docs/competition-notes.md`
- 官方 demo notebook：`references/demo_notebook/`
- wheel 源码解包（临时）：`/tmp/kk_wheel`、`/tmp/adk_wheel`
