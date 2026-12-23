# 无监督整图嵌入与图相似性检索

## 基于类别标签的图检索

最新类别检索实验使用 TUDataset 的 Letter-low、Letter-med、Letter-high、COIL-RAG、COLORS-3、MUTAG、PTC_MR、IMDB-BINARY、IMDB-MULTI。下载各数据集的原始 ZIP 文件到 `data/tu-label/`，文件名为相应的数据集名称加 `.zip`。数据源为 [TUDataset](https://chrsmrrs.github.io/datasets/docs/datasets/)。

使用 Python 3.10 或更新版本。在项目根目录安装 requirements.txt 中的依赖后执行：

```bash
python -m pip install -r requirements.txt
export PYTHONHASHSEED=0
python scripts/run_tu_label.py audit
python scripts/run_tu_label.py smoke
python scripts/run_tu_label.py full
```

Windows PowerShell 中设置随机哈希种子时使用 `$env:PYTHONHASHSEED = "0"`。

12 种方法在 10 个随机种子下使用分层 64%/16%/20% 划分，以验证集全库 mAP 选参，在完整 80% 数据库重新拟合后测试。采用欧氏距离、全库 mAP 与单图平均查询时间（ms）。默认优先运行前八个数据集上的 IGK 系列，再运行其他方法，最后运行 COLORS-3。通过环境变量 `TU_WORKERS` 和 `TU_COLOR_WORKERS` 控制并行进程数，默认为 4 和 2。

每次搜参和测试结果保存在 `results-tu-label/full/`，再次执行可断点续跑。`python scripts/run_tu_label.py report` 生成汇总表。

项目使用 PyTorch Geometric 的 AIDS700nef、LINUX、IMDBMulti 官方划分。训练图组成完整检索数据库，测试图作为查询，主实验使用随数据集发布的未归一化 GED、精确欧氏距离和 tie-aware P@10。默认种子为 `0 1 2`，确定性的 WL Subtree 运行一次。LINUX 和 IMDBMulti 用节点度作 WL Subtree 的初始标签，其他默认方法用数据库度词表生成 one-hot，并预留 OOV 维。IMDBMulti 的参考 GED 由近似算法预计算。 [PyG 数据集](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.GEDDataset.html) · [SimGNN 论文](https://web.cs.ucla.edu/~yzsun/papers/2019_WSDM_SimGNN.pdf)

| 方法 | 拟合方式 | GED 监督 |
|---|---|---|
| WL Subtree | 数据库子树计数词表 | No |
| Graph2Vec | Karate Club，仅用数据库图拟合；两个划分均调用同一模型的 `infer()` | No |
| GCC | 官方预训练 MoCo，冻结；只用图拓扑 | No |
| GRALE | 官方 `GRALE-128-32`，冻结；使用 `encode()` | No |
| GraphMAE | 数据库节点属性掩码重建 | No |
| IGK | 数据库 isolation tree 分区 | No |
| WDK | 数据库 Voronoi 分区 | No |
| mWDK | 每层拟合数据库 Voronoi 分区 | No |
| GREED | 官方训练集内部监督训练和验证 | Yes |


## 实现和评价口径

- IGK 按作者的 `DecisionTreeClassifier(splitter='random')` 与无放回采样复现树分区，以实际叶节点为坐标，压缩离散属性导致的空坐标。连续 WL 拼接第 0 至 `h` 层并取节点均值。 [AAAI 论文](https://cdn.aaai.org/ojs/17255/17255-13-20749-1-2-20210518.pdf) · [作者 IGK 代码](https://github.com/IsolationKernel/IGK)
- WDK 一次映射，mWDK 每轮重新拟合并保存映射。这里按实验公式使用最近欧氏 Voronoi 中心、不加入作者社区检测脚本的行列归一化，最终对每张图做 Mean Pooling。所有三种方法共享 CSR 连续 WL，孤立点保持原值。`h` 就是实际聚合次数。 [WDK/mWDK 论文](https://arxiv.org/html/2602.13634v1)
- GraphMAE 在 PyG 中复现可学习掩码、潜变量重新掩码和 scaled cosine reconstruction error，采用 3 层、128 维 GIN 编码器和 1 层 GIN 解码器。固定训练 50 轮，推理时直接编码完整节点属性并做 Mean Pooling。 [KDD 论文](https://arxiv.org/abs/2205.10803) · [官方实现](https://github.com/THUDM/GraphMAE)
- GREED 对应 Ranjan 等人的 NeurIPS 2022 论文。按官方 `NormGEDModel` 保留输入投影、残差 GIN、层拼接、sum pooling、输出 MLP 与欧氏距离。真值区间上下界都是同一个原始 GED，平方区间损失等价于 MSE。每个种子从官方训练集内按图划出 20% 验证图，通过验证图到训练子集的 GED 选早停权重。默认 3 层、64 维，每轮抽取至多 4,096 个训练对。模型编码完整官方数据库后统一用欧氏距离检索。 [NeurIPS 论文](https://arxiv.org/abs/2112.13143) · [官方模型源码](https://github.com/idea-iitd/greed/blob/1c756f49625abb62c9f6de5b0059876a4c7499c1/neuro/models.py)
- GED 与向量矩阵按全局 `data.i` 对齐。缺失 GED 在所有方法共用候选掩码中统一排除。P@K 用第 K 个有效 GED 作相关阈值，并列全部计入相关集合。向量距离并列按数据库图编号排序，同时保存随机并列顺序下的期望 P@K 和严格 Top-K 重合率。Spearman 和 Kendall Tau-b 对无法定义的查询单独计数。

- mAP 对完整的有效检索排名计算 AP。每条查询以第 10 小的有效 GED 为阈值，所有达到阈值的图（包括阈值处并列）都算相关。AP 在每个相关图出现的位置取该位置的精度并求平均，随后对查询求平均。有效候选不足 10 个的查询不计入 mAP。
- 已保存排名的结果可用 `python scripts/rescore.py results results-linux results-new-baselines results-local-ged-search` 重算指标。

## 池化与多层拼接变体

- `IGK-Sum` 沿用 IGK 的树分区、WL 聚合和第 0 至第 `h` 层拼接，整图使用 Sum Pooling。
- `WDK-Concat` 使用一次 Voronoi IK 映射，拼接第 1 至第 `h` 层。`mWDK-Concat` 每轮重新拟合 Voronoi IK 后做邻域平均聚合，同样拼接第 1 至第 `h` 层。两者均使用 Mean Pooling。
- `IGIN` 先对输入节点特征做 Voronoi IK 映射。每一轮在无自环的无向邻接矩阵上求邻居特征和，拼接中心特征与邻居和，再应用当层的 Voronoi IK。所有映射仅在数据库图上拟合。整图对第 0 至第 `h` 层的拼接特征做 Sum Pooling，向量维度为 `(h+1) * t * psi`。

可以用 `python scripts/run_main.py --datasets AIDS700nef LINUX --methods IGK-Sum WDK-Concat mWDK-Concat IGIN --output results-variants` 单独运行这些方法。

## 输出

`results-server/embeddings` 保存 DB/query 向量和图编号，`rankings` 保存原始及归一化 GED、欧氏距离、完整排名、Top-K 和向量范数。`metrics` 保存每查询 CSV 与每个试验的 JSON，包括训练配置、时间、硬件与库版本。`tables` 保存 CSV 和 LaTeX，`figures` 输出 PDF 和 300 DPI PNG。`logs` 保存数据核查和单次运行中的失败记录。

主表的拟合、数据库编码、查询编码和检索时间分别计时。mWDK 的拟合时间包括为拟合下一层所需的数据库中间表示。存储按数据库向量的实际 dtype 和数组字节数换算为 MB。表格汇报已完成种子数及样本标准差。

## 新增基线和 Linux 数据

- Graph2Vec 读取原子类型或节点度，按数据库图拟合 Karate Club 的 WL/Doc2Vec 模型，随后对数据库和查询都调用 `infer()`。本地用 Karate Club 1.3.3 和 Gensim 4.4.0 验证。Karate Club 旧包的依赖声明与当前 NumPy 不兼容，可单独安装其运行依赖 `gensim==4.4.0 pandas pygsp python-louvain decorator littleballoffur`，再用 `python -m pip install --no-deps karateclub==1.3.3`。 [官方代码](https://github.com/benedekrozemberczki/karateclub)
- GCC 从官方预训练包提取 MoCo GIN 的 `current.pth`，放到 `models/GCC/moco.pth`，或用 `--gcc-checkpoint` 指定。项目的 PyTorch 推理移植保留官方整图双视图、最大度根标记、归一化邻接谱特征、度 embedding、逐层 sum pooling 和 checkpoint 归一化设置。推理冻结所有参数。 [官方预训练下载与推理](https://github.com/THUDM/GCC#download-pretrained-models)
- GRALE 默认从 `data/source-downloads/grale-upstream` 导入官方包，读取 `models/GRALE/last.ckpt`。兼容输入可放在 `data/grale-inputs/<dataset>/<全局图编号>.npz`，每个文件提供与权重词表匹配的 `node_labels` 和 `edge_labels`。阈值来自权重的 `n_nodes_max`，超限报错。当前 PyG 图缺少与该 checkpoint 对齐的节点、边标签，程序会记录不兼容而不生成结果。 [官方 `encode()` 与权重](https://huggingface.co/PaulKrzakala/GRALE-128-32)
- 本地 LINUX 数据来自 GED-via-OT 发布的精确预计算 A* GED。原始 `train`、`test`、`TaGED.json` 保存在 `data/source-downloads/Linux/`，转换产物在 `data/raw/LINUX/`。`scripts/import_linux_gedot.py` 可复现转换，并要求覆盖全部 160,000 个查询—数据库图对。 [数据来源](https://github.com/chengqihao/GED-via-Optimal-Transport/tree/80205152c3d418da94f8b600cbfa36d6cf088a39/json_data/Linux)

## 按 GED 搜参

`python scripts/run_ged_search.py --output results-local-ged-search` 对 IGK、WDK、mWDK 遍历 `psi ∈ {8,16,32,64,128}`、`h ∈ {1,2,3,5}`，默认固定 `t=100`。用 `--sweep-t`、`--sweep-psi`、`--sweep-h` 可覆盖网格。每组在完整数据库上检索全部官方查询。对每个种子按 P@10 选优，P@10 相同时优先更小的 `h`、`psi`、`t`。取同一获选配置的 Spearman、Kendall 和 P@10，再对种子取均值。`tables/ged-search-*/` 保存覆盖率、获选参数和汇总。该表报告在同一批官方查询上选参后的网格最优结果。

## 本地验证状态

只跑 LINUX 和 IMDBMulti 时，可以指定 `python scripts/run_ged_search.py --datasets LINUX IMDBMulti --output results-local-ged-search`。加载器要求每个数据集下提供 `data/raw/<dataset>/train`、`test` 和 `ged.pickle`，也可以读取现成的 PyG 处理缓存。

- 17 项单元测试通过，AIDS700nef 的三种核心方法完成了种子 0 试跑。
- AIDS700nef 的六方法主表已在本地生成。深度敏感性只保存了中断前完成的部分，服务器可重新生成完整结果。
- LINUX 的 PyG 官方下载在本机超时，其实验待服务器取得原始图拆分与预计算 GED 文件后运行。
