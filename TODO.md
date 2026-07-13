# TODO（只放未来工作；做完即删，历史见 LOG.md）

## 阻塞中
- [ ] **LLM key 方案（用户决策）**：Gemini API key（免费档即可起步，agent 模型 gemini-3.5-flash 直连）或 OpenRouter 兼容 proxy（全 catalog 可用）。定了之后写入 `competition_data/.env`。

## 就绪（key 到位后）
- [ ] 首次端到端本地 eval：`run_local_eval_nodocker.py --dataset train_01`，记录 AUC/耗时/token 花费/失败模式。
- [ ] e2e 跑通后在结构不同的数据集上重复：train_13（501 行小样本）、train_12（49k 行大样本）、train_02（最易 0.96）、train_10（HGB 优势最大）。

## 不阻塞
- [ ] 下一个基线增量候选（每次只动一个）：目标编码高基数类别列；ET/HGB 轻量超参对（按 CV 选）；快速特征交互探测。用 sweep 对比验证不回归。
- [ ] 首个 Kaggle 上传（zip 已通过 validator——上传前问用户）。
- [ ] 磁盘清理方案（若要跑官方 Docker 保真验证，需 >40Gi 空间）。
