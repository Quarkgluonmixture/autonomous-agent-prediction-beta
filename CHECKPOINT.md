# CHECKPOINT — autonomous-agent-prediction-beta

> 恢复入口：先读本文件，再看 `TODO.md`（未来工作）与 `LOG.md`（历史）。
> ⚠ **已公开**：https://github.com/Quarkgluonmixture/autonomous-agent-prediction-beta （PUBLIC，2026-07-15）。**双分支**：本地 `master`=完整工作历史（CHECKPOINT/TODO/references/cross-ai transcript 都 gitignored 不公开）；远程 `origin/main`=clean 单 commit 公开版。更新公开=切 main 改+push；日常工作在 master。别把内部文件（本文件/TODO/references）推到 main。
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

## ⛔ 机制订正（2026-08-03，一手核实，推翻下方多条旧结论）

**先读这一节再读别的。** 下面「Kaggle 榜单状态」和「历史光标」里若与本节冲突，本节为准。

1. **public/private = 同一份 10,000 test 行对半分（各 5,000 行）**，`solution.csv` 的 `Usage` 列就是那个划分。
   **不是**两个隐藏数据集、不是两个 session（旧 CHECKPOINT 的说法错了）。
   → 含义：16 个可见集**可以离线精确模拟 public 尺子与 private 结果**（我们 sweep 已经在算这两列，只差把策略层套上去）。
2. **private 分数 = 两个 selection 中更好的那个**（max，非平均）；`select_submission` **不调用**时 harness 自动填「public 最高的两个」。
   ⚠ **我们 system.md 第 8 步「严格按 CV 选两个」= 社区在 16 集上实测的最差策略**（train_13 −0.0166），
   而整个选择问题的 hindsight 上限只有 **+0.0005**。→ **删掉 select 逻辑**（或只传 1 个 id）。
3. **本赛 public 是好尺子，可以放心追**：训练集 <5,000 行时 public 排序候选的 Spearman 0.949 vs CV 0.813（+0.0061）；
   30 轮贪心追 public 的乐观偏差 +0.0021 ≈ 无反馈对照 +0.0023，而 private 真实收益 **+0.0136 vs +0.0060**。
   → **2026-07-13 从 train_05 得出的「public 非验证集 / 提交 <10 次」纪律是把特例当通则**（train_05 恰是少数 CV 胜出的小样本集）。
4. **`pd.read_csv` 在 `train_14/test.csv` 上 segfault**（pandas 2.3.3；C/python/chunked 全中，无 traceback，容器静默死）→ **必须 `engine="pyarrow"`**。私榜撞上就是 0 分。
5. **信息源漏了 kernels**（7-14 只扫了 discussion 12 帖）：`.venv/bin/kaggle kernels list --competition autonomous-agent-prediction-beta --sort-by voteCount`。
   已拉到 `references/community_notebooks/`（gitignore 之外别推 main）：
   - `lb-0-822-easy-to-edit-agent-template` = 榜上 **106 队卡 0.822** 的那套：10 个顺序 sub-agent 确定性 portfolio
     （quick/portfolio/zeroshot/**xgb**/small/**gam**/**random-subspace**/**neural**/**meta-stack**）+ **rank-blend** + **一次提交 8 个候选**让 best-public 挑。
   - `lb-0-823-the-freeroll-gemini-pro-strategy` (标题已 0.824) = 上者 + 删 select + 第三阶段 gemini-3.1-pro 用掉剩余 48 分钟/$1.9 做 FE 循环。
   - `your-agent-s-selection-policy-is-worth-0-0005-auc` = 上面 1/2/3 的量化来源（16 集 × 30 候选 × 三种分数）。

### 榜单现状（2026-08-03 实拉）

481 队（7-14 仅 120）。0.830 榜首 / 0.824–0.828 共 20 队 / **0.822 = 106 队** / 0.821 = 35 队 / **我们 0.817 = 246 名**。
提交次数与分数单调正相关（1 次均值 0.795 → 3 次 0.808 → 5–10 次 0.817 → 10–20 次 0.821 → 20+ 次 0.823）。
**我们总共只提交过 4 次（含 1 次 ERROR），最后一次 2026-07-15。** 8 月配额基本没动。

### 用户选定路线（2026-08-03）= 混合

自研 v9 按上述 1–4 改造 **+** 社区 0.824 模板原样跑一次作对照锚点/保险，两条腿都留着；公开 README 注明出处（Kaggle notebook 默认 Apache-2.0）。具体排期见 `TODO.md`。

### ⭐ 当前状态（2026-08-03 22:20 UTC）

- **v9 已上榜：public 0.818**（v8 0.816 / v6 0.817 / v3 0.817）——三周来第一次离开 0.817 平台。
  幅度在单集方差量级内，但方向与离线 +0.0021 一致；**且这一版 optimizer 被饿死了**（见下），
  所以 0.818 是纯「模型广度 + rank/hillclimb + best-public 选择」的分数。
- **v11 已打包待传**（`/tmp/subB/submission.zip`，validator PASS）：离线 **+0.00159 vs v9，13 涨 1 跌，
  90% 区间 [+0.00026, +0.00293]**。今天配额已尽 → 挂了后台任务在 UTC 午夜后自动上传。
  ⚠ **新发现：因文件名被拒的 400 似乎也占配额**（今天 1 次被拒 + 1 次成功 = 第 3 次就 400）。
- **v11 相对 v9 的改动**（全部经 16 集实测，`sweep_v11/`）：
  1. ⭐ **原生类别处理**（CatBoost `cat_features=` / LightGBM category dtype / XGBoost `enable_categorical`）
     ——**CatBoost 单模 +0.00668，12 涨 1 跌，dev +0.0056 / holdout +0.0078**。这是缺陷修复：
     把无序类别 ordinal 编码后喂 CatBoost，等于关掉了它赖以生存的 ordered target statistics。
  2. **逐折 early stopping**（取自两份互不相关的公开 0.822 配方）：小样本集 +0.0007（4 涨 1 跌），
     并让 sweep 快 6 倍（迭代数自己收敛）。
  3. `stack_cv`（cross-fit 加权 rank 集成，Codex #1）：**全候选最高均值**，16 集里 6 集是最优候选。
  4. `lda_copula`/`qda_copula`（Codex #4）：均值弱，但**恰是两个 500 行集的最优候选**。
  5. 提交预算在两阶段间切分（见下方 e2e bug）；`min_frequency=2` 稀有 level 合并；logistic `C` 按 n 自适应。
- **被实测否掉的（都是我的判断，不要再试）**：伪标签（6 个小集全负，均值 −0.0038）、
  弱去相关成员 kNN（集成只在 2/16 给权重、无收益）、小样本 10 折（−0.0008，train_13 −0.0046 → 已回退 5 折）、
  准类别数值列（全家只有 9 列 → 直接丢弃）。
- **train_05 −0.0066 是已知且故意不修的**：early stopping 在 6 个小集里 4 个是正的（含两个 500 行集），
  为一个数据集加 n 门槛＝拿真实效应换单集噪声，正是 v6 那个坑。

### v9 已实施并上传（2026-08-03 20:40 UTC → public 0.818）

- **离线定价（`scripts/compare_sweeps.py`，16 集零失败）**：v9 vs v8/v6 **private +0.00212，12 涨 4 跌，90% 区间 [+0.00093, +0.00334]**（区间不含 0）。
  拆项：**模型 +0.00198 / 策略 +0.00014**。最大赢家 train_16 +0.0097、train_13 +0.0054、train_07 +0.0046、train_02 +0.0043、train_08 +0.0042；输的 train_09 −0.0023、train_03 −0.0011。
  16 个数据集里 12 个的最佳候选是新加的 `hillclimb` 或 `rank_*`。
- **策略定价（`scripts/eval_policies.py`）**：在 v9 这个更宽的池上，旧的「CV-best + blend」比 harness 默认差 **−0.00051**（小样本子集 **−0.00139**）；harness 默认离 oracle 仅 0.00018。→ 删 `select_submission` 是对的，且池子越宽越重要。
- **v9 = 两阶段**：`agents/baseline.yaml`（原 agent，floor-first + 提交全部候选）→ `agents/optimizer.yaml`（gemini-3.1-pro-preview + `prompts/optimizer.md`，用掉剩余 ~50min/$1.9，每轮一个 FE 想法→提交→按 public 留弃，<5min 才停）。
- ⚠ **v9 没做过真 LLM e2e**（本机无 key）。缓解：validator dry-run PASS + floor-first 在阶段一不变 + 社区包证明 SequentialAgent 在 Kaggle 可用。最坏情况 ≈ v8 + 模型广度。**下次拿到 key 应先 e2e 一个数据集看 optimizer 阶段的真实行为。**
- ⚠ **新踩的坑**：上传的 zip **必须叫 `submission.zip`**，否则 400 Bad Request（不创建提交、不计配额）；sub-agent yaml 的 `skills:`/`agent_tool.config_path` 不能带 `../`（从包根解析）。

## 光标（历史）—— C+ 轻量防御加固（用户选定 2026-07-14）

- **机制关键**：每次提交同时跑 public+private 两 session；private LB 每次提交都累积（对我们隐藏），最终按 private 最佳。42 名是 public（33 队挤 0.817），最终 private 会大洗牌，我们稳健方法有利。
- **C+ 已实施**：system.md 加防御规则（floor-first 早提交保底 + fail-safe 段）防"0 提交"（官方头号失败）。validator PASS，e2e train_09 验证 floor-first 中。
- **v8 加固版已上传（2026-07-15），public = 0.816**（v6 0.817，差 0.001 = 单数据集方差，符合预期）。floor-first 验证生效（train_09 e2e：开跑 1.7min 即提交保底）。三次提交 v3/v6/v8 public 全 ≈0.817 = 天花板坐实。private 上 v8 最稳健（floor-first 保底），赛末取最佳。**当前最终提交 = v8（`submissions/01_starter/`）。**
- **⭐ 方案到位（收尾）**：建模到顶（B 证实）+ 全场卡 0.81–0.83（外部校准）+ C+ 加固保 private 下限。42 名是 public，最终按 private（每次提交累积、赛末取最佳）会大洗牌，我们稳健方法有利。押 private。
- A（declarative 大重构）仍是可选练手项，但不提分，ROI 低，非必要。

### 历史光标：B 建模增量已榨干（2026-07-14）

- **B 实证失败，代码已回滚回 v6**（6 模型）：宽网格净负（+0.00001，1 涨 3 跌，deep 变体 CV 过拟合，`sweep_v7_rejected/`）；diverse 选择无空间（当前「CV-best+blend」离 oracle 仅 0.00014，变体全更差）。
- ⭐ **建模层面到顶**（v4/v6 public 零兑现 + v5 负 + v7 净负 + diverse 已最优）。剩余价值只在架构层面。
- **待用户决策 A vs C**（B 已排除）：
  - **A = declarative batch 重构**（cross-ai 终点）：不提分，价值=消除 agent 写代码的尾部风险（private 未见数据集可能触发 agent 没见过的 bug→crash→0 提交）。~3-5 天。但 agent 现已相当可靠（4 个 e2e 全 completed、纪律 prompt 有效），A 的边际可靠性收益存疑。
  - **C = 接受 v6 押 private**：零工作量。v6 稳健 + 可靠已就位，最终按 private。可选务实中间路线：现有 agent 上加轻量防御性 prompt 规则（严格时间预算、早提交保底、禁过度 debug 自写代码），低成本获 A 的部分尾部风险防护。
  - **Claude 倾向**：C + 轻量防御加固（B 证明建模无空间 + agent 已可靠 → 大重构 A 的 ROI 低；务实加固性价比更高）。
- **提交纪律**：配额 ≈2/天 UTC 午夜重置。v6 已在榜 0.817。别再堆固定模型（public 零回报已证）。

## e2e 已验证（2026-07-13）

- **LLM 方案已落地**：用户 DeepSeek key + `scripts/model_proxy_shim.py`（先启 shim 再跑 eval；`deepseek-chat`=deepseek-v4-flash）。`submissions/02_deepseek/`（deepseek-v3.2）为本地+正式主力变体。
- train_01：private **0.7127** = 离线 v3 oracle，8.2 分钟，$——（计价修复前）。
- train_13（全修复后验证）：private **0.6615**，**超离线 v3 policy(0.6408) +0.021**；21 提交选 2（其 best private 0.6619，选择损失仅 0.0004）；run_skill_script 一次成功、零文件系统扫描、成本计价正常（$0.22，1.26M tokens，86% 缓存命中）。

## 链接

- 任务/约束/风险与实验计划：`docs/competition-notes.md`
- 官方 demo notebook：`references/demo_notebook/`
- wheel 源码解包（临时）：`/tmp/kk_wheel`、`/tmp/adk_wheel`
