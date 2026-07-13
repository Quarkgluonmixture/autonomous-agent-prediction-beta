# TODO（只放未来工作；做完即删，历史见 LOG.md）

## 就绪
- [ ] 多数据集 e2e：train_02（最易）、train_10（HGB 优势最大）、train_12（49k 大样本）、train_15（501 行小样本）各跑一次，对比离线 v3 policy，记录提交纪律/失败模式（先启 shim：`.venv/bin/python scripts/model_proxy_shim.py &`）。
- [ ] 汇总 e2e 证据后决定：是否约束提交次数（train_13 用了 21/30 但赚了 +0.021——n=1，别急着调）。

## 不阻塞
- [ ] 下一个基线增量候选（每次只动一个）：目标编码高基数类别列；ET/HGB 轻量超参对（按 CV 选）；快速特征交互探测。用 sweep 对比验证不回归。
- [ ] 首个 Kaggle 上传（zip 已通过 validator——上传前问用户）。
- [ ] 磁盘清理方案（若要跑官方 Docker 保真验证，需 >40Gi 空间）。
