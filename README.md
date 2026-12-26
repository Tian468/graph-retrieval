# 整图相似性检索

在 11 个 TUDataset 数据集上比较 18 种整图表示方法，包括 IGK、WDK 系列和采用 SimGRACE 或 Triplet 训练的 GCN、GAT、GIN。

以同类图为相关项，按欧氏距离检索全库。每个种子用 64% 的图拟合、16% 验证选参，再用 80% 重新拟合、20% 测试。报告 10 个种子的全库 mAP 和单图查询耗时。

## 运行

使用 Linux 和 Python 3.10。将 [TUDataset 原始 ZIP](https://chrsmrrs.github.io/datasets/docs/datasets/) 放入 `data/tu-label/`，文件名与 `scripts/tu11.py` 中的 `ORDER` 一致。

```bash
python3 -m pip install -r requirements.txt
bash scripts/start_tu11.sh audit
bash scripts/start_tu11.sh smoke
TU_GPUS=0 bash scripts/start_tu11.sh start
```

重复执行最后一条命令可续跑。进度见 `results-tu11/progress.json`，各方法的 mAP、耗时和逐种子结果见 `results-tu11/summary/`。

历史 GED 检索入口为 `scripts/run_ged_search.py`。
