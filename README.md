# 整图相似性检索

在 11 个 [TUDataset](https://chrsmrrs.github.io/datasets/docs/datasets/) 数据集上比较 18 种方法。按整图向量的欧氏距离检索全库，以同类图为相关项，报告 mAP 和单图查询时间。

采用 5×5 嵌套分层交叉验证。内层按五折平均 mAP 选参，外层重新拟合并测试。五种 IGK 统一使用 Voronoi 划分。WL 和 Graph2Vec 对连续属性联合搜索 KMeans 的 K 和模型参数。

## 运行

Linux、Python 3.10。原始数据在 `data/tu-label/`，正式网格快照在 [configs/nested_cv.json](configs/nested_cv.json)，[划分文件](results-nested-cv/splits/)含各折图 ID 和检索顺序。

```bash
python3 -m pip install -r requirements.txt
bash scripts/start_nested.sh audit
bash scripts/start_nested.sh smoke --smoke
NESTED_CPU=8 NESTED_GPUS=0 bash scripts/start_nested.sh start
```

重复最后一条命令可续跑。多卡用 `NESTED_GPUS=0,1`，纯 CPU 用 `NESTED_GPUS=""`。进度见 `results-nested-cv/progress/status.json`，五折结果见 `results-nested-cv/summary/`。

历史随机划分实验入口为 `scripts/start_tu11.sh` 和 `scripts/start_igk_v2.sh`，GED 实验入口为 `scripts/run_ged_search.py`。
