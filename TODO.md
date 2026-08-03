# TODO（只放未来工作；做完即删，历史见 LOG.md）

## ⏰ 赛末（截止 2026-08-06 23:59 UTC）

**「选 2 个最终提交」不需要人工操作 —— 已核查（2026-08-03）。** 它是 agent 层的事：
`select_submission(submission_ids)` 是沙箱内的 agent 工具（`agent_tools.md` §7），指 agent 在自己那 30 次
session 内提交里选 ≤2 个进 private 计分。**harness 默认「never called → best public score」**，而
`submissions/01_starter/agent/prompts/system.md` 第 8 步特意覆盖了这个默认：严格按 CV AUC 选
（CV 最高单模 + 次优的不同模型或 top2 blend），并明写不得因 public 更高而换人；fail-safe 段还要求
session 结束前必须已调用。工具在 `agent.yaml` 已接上。→ 已上传的 v8 自带这套逻辑，无待办。

- [ ] （可选，若想彻底确认）账号层是否另有「选哪几个 zip 进最终」的动作：本地官方包只文档化了
      session 内的选择，答不了这个；CHECKPOINT 记的是「private LB 每次提交都累积、赛末取最佳」（=自动）。
      要 100% 确认只能开比赛页面看一眼规则；CLI 无此接口。
      已 COMPLETE 的三个：v8 public 0.816（= v6 模型 + fail-safe）、v6 0.817、v3 0.817（模型集与前两者不同）。
      最后一次提交 2026-07-15。

## 就绪

- [ ] 多数据集 e2e：train_02（最易）、train_10（HGB 优势最大）、train_12（49k 大样本）、train_15（501 行小样本）各跑一次，对比离线 v3 policy，记录提交纪律/失败模式（先启 shim：`.venv/bin/python scripts/model_proxy_shim.py &`）。
- [ ] 汇总 e2e 证据后决定：是否约束提交次数（train_13 用了 21/30 但赚了 +0.021——n=1，别急着调）。

## 不阻塞

- [ ] 磁盘清理方案（若要跑官方 Docker 保真验证，需 >40Gi 空间；2026-08-03 清 promptfoo/node_modules 后本机剩 16Gi，仍不够）。
