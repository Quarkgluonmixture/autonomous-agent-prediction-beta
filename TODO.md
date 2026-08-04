# TODO（只放未来工作；做完即删，历史见 LOG.md）

> **先读 `CHECKPOINT.md` 的「⛔ 机制订正（2026-08-03）」**——它推翻了旧的 public/private 认知、
> 选择策略和「别追 public」纪律。下面的排期全部建立在那一节上。

## ⏰ 赛末冲刺（截止 2026-08-06 23:59 UTC）

### ⚠ 配额已变成 **1 次/UTC 天**（2026-08-04 实测，不再是 2 次）→ **总共只剩 2 发**

- 8-4：已用（v11，`55224180`，00:05 UTC 上传，等分中）。
- 8-5：1 发。 8-6：1 发（且**最迟 20:00 UTC**，评分要 ~2 小时）。
- **决策规则**（等 v11 分数出来后执行）：
  - v11 ≥ 0.820 → 我们这条线在涨，8-5 传我们的下一版迭代。
  - v11 ≈ 0.818（没涨）→ 8-5 **传社区 0.824 锚点包**（`submissions/03_community_freeroll/`，已打包
    `/tmp/subC/submission.zip`，validator PASS）。它是两队独立验证的 0.822–0.824，**高于我们的 0.818**，
    在只剩两发的情况下它不是"信息"而是期望分更高的出货物。
  - 8-6 传两者中已知更好的那个（或对更好的那版做一次安全重传）。

路线 = **混合**（用户 2026-08-03 选定）：自研 v9 + 社区 0.824 模板作对照锚点。

- [ ] **等 v9 public 分数**（2026-08-03 20:37 UTC 上传，`ref 55221167`）。判读：
      - ≥0.822：广度这条路兑现了 → v10 继续加广度/让 optimizer 阶段跑更久。
      - ≈0.817：说明分数卡在 agent 行为而非候选池 → 价值全在 optimizer 阶段（需 e2e 观察它到底做了什么）。
      - ERROR：读网页失败摘要，当天剩余配额修复重传。
- [ ] **社区 0.824 模板上传一次**（`submissions/03_community_freeroll/`，已 validator PASS + 打包流程验证）。
      作用：把「我们的 agent 差多少」与「今月隐藏 public 集本身偏难」分开。**建议今天第二个配额或明天第一个。**
- [ ] ⚠ **真 LLM e2e（唯一还没验证的东西，需要用户给 DeepSeek key）**：
      `.venv/bin/python scripts/model_proxy_shim.py &` 然后
      `scripts/run_local_eval_nodocker.py --submission-dir submissions/01_starter/agent --dataset train_09`。
      要看的三件事：① 两阶段 SequentialAgent 真的依次跑起来；② 阶段一是否仍在 ~2 分钟内交出 floor；
      ③ optimizer 阶段有没有进入「一个想法→提交→看 public→留弃」的循环（还是打完招呼就 "I am finished."）。
      **离线已到候选池上限（oracle gap 仅 0.00018），剩下的分只可能来自这个阶段** → 这是 v10 的唯一杠杆。
- [ ] **8-6 UTC 白天就把最终版传完，留 ≥1 次配额缓冲**（ERROR 也计配额）。
      ⚠ **评分延迟变长了**：v8 那版 agent 5 分钟就收工，v9 的 optimizer 用满 60 分钟，
      harness 又要跑 public+private → **一次提交约 2 小时才出分**（2026-08-03 实测 v9 PENDING >75 分钟）。
      赛末最后一版最迟 8-6 20:00 UTC 前上传，否则来不及看到分数、更来不及补救。
- [ ] 每次上传后把 public 分数记进 LOG，别靠记忆。

## 已核查（无待办）

- 「选 2 个最终提交」不需要人工操作：不调 `select_submission` = harness 自动填 public 最高的两个
  （这正是我们要的策略，v9 已把该工具从 tool list 删掉）。
- v9 离线定价完成：private +0.00212（12W/4L，90% 区间不含 0），拆项 模型 +0.00198 / 策略 +0.00014。

## 不阻塞

- [ ] 磁盘清理（若要跑官方 Docker 保真验证需 >40Gi；2026-08-03 本机剩 16Gi，不够）。
- [ ] `submissions/02_deepseek/` 仍是 v6 老结构（本地测试用变体），没跟着 v9 改。要用它做 e2e 时先同步。
