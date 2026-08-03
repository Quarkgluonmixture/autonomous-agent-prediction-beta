# TODO（只放未来工作；做完即删，历史见 LOG.md）

> **先读 `CHECKPOINT.md` 的「⛔ 机制订正（2026-08-03）」**——它推翻了旧的 public/private 认知、
> 选择策略和「别追 public」纪律。下面的排期全部建立在那一节上。

## ⏰ 3 天冲刺（截止 2026-08-06 23:59 UTC；配额 ≈2/UTC 天，含 ERROR 计数）

路线 = **混合**（用户 2026-08-03 选定）：自研 v9 改造 + 社区 0.824 模板作对照锚点。

### 第 0 步（先证后发，零配额消耗）
- [ ] **离线 public/private 策略模拟器**：`scripts/sweep_baselines.py` 已经在算 CV/Public/Private 三列，
      加一层「策略」评估：对每个数据集，把 N 个候选按 ①best-public ②CV-top2-override ③best-public-top2
      三种策略选出，报 private = max(选中两个)。用 `solution.csv` 的 `Usage` 列。
      → 这一步就能在花提交之前证明「删 select + 多提交候选」的收益。
- [ ] 所有 CSV 读取改 `engine="pyarrow"`（skill 脚本 + sweep + 本地 eval runner）；用 `data/train_14/test.csv` 验证不 segfault。

### 第 1 步（v9，纯 prompt/yaml 改动，不动建模 → 风险最低）
- [ ] `agent.yaml` 删掉 `select_submission` 工具；`prompts/system.md` 删掉第 8 步「按 CV 选两个/不得因 public 更高而换」整段。
- [ ] system.md 改「提交纪律」：**提交每一个候选**（portfolio 的全部模型 + blend，≤8–10 个），
      不再限制 <10 次；public 分数**可以**用来排序候选（尤其 `len(train) < 5000` 时）。
- [ ] floor-first 保留（它正好是 freeroll 的前提）。
- [ ] validator PASS → 本地 e2e 一个数据集 → **今天/明天 UTC 上传**。

### 第 2 步（广度，才是 0.822 的主体）
- [ ] 扩模型族：XGBoost / GAM(样条 logistic) / MLP / random-subspace / **OOF rank-stack meta**。
      每一步先过第 0 步的模拟器（净正才进包），别再堆 GBM 同族参数变体（那个确实零回报）。
- [ ] blend 改 **rank 平均**（AUC 指标下通常优于概率平均）+ OOF 加权，替掉现在的「CV 前二概率均值」。

### 第 3 步（用掉被浪费的 48 分钟 / $1.9）
- [ ] freeroll 阶段：baseline 落地后交给强模型做 FE 循环、每轮提交、按 public 收敛。
      参考 `references/community_notebooks/lb-0-823-the-freeroll-gemini-pro-strategy/`。
- [ ] 社区 0.824 模板原样打包上传一次（对照锚点 + 保险）；README/LOG 注明出处与 Apache-2.0。

### 赛末纪律
- [ ] **8-6 UTC 白天就把最终版传完，留 ≥1 次配额缓冲**（ERROR 也计配额，卡到最后几小时会没机会补）。
- [ ] 每次上传后记录 public 分数进 LOG，别靠记忆。

## 已核查（无待办）

- 「选 2 个最终提交」不需要人工操作：`select_submission` 是沙箱内 agent 工具，账号层无此动作；
  不调用 = harness 自动填 public 最高的两个（**这正是我们现在想要的策略**）。

## 不阻塞

- [ ] 磁盘清理（若要跑官方 Docker 保真验证需 >40Gi；2026-08-03 本机剩 16Gi，不够）。
