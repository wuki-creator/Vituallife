# Vituallife

[![Formal and numerical checks](https://github.com/wuki-creator/Vituallife/actions/workflows/check.yml/badge.svg)](https://github.com/wuki-creator/Vituallife/actions/workflows/check.yml)

## 虚拟生命体的高斯驱动实验

[共享表达空间的下一代虚拟细胞实验](nextcell/README.md) 比较了跨扰动、双基因留出与双向细胞系迁移。使用目标系训练样本时，新模型的 K562 → RPE1 扰动识别分数为 0.77069。目标细胞系没有扰动标签时，主要收益来自未扰动对照的空间对齐。已测两个单基因时，直接相加优于这里的学习模型。

[Wave 与 MagAOP-Cell 的共同空间](formal/SharedGeometry.zh.md) 给出完整正交基之间的等距映射、图惩罚下的开集等价、观测商空间和降低平方误差的充要条件。见 [Lean 证明](formal/SharedGeometry.lean) 及 [512 维数值自检](fusion/check_geometry.py)。

[上一轮 MagAOP-Cell 与图频谱融合](fusion/README.md) 在 1,628 个共同靶点上加入 K562 的实测响应后，RPE1 的中心化相关性从 0.25658 升至 0.56741，再融合图频谱预测后为 0.56842。六组融合差值的配对区间都包含零。另做的 129 个双基因组合严格留出测试中，原模型和融合模型分别为 0.17765 和 0.17084。

[联合模型与留出检验](joint/README.md) 覆盖 104 种小分子和 71 个细胞系。联合模型相对频谱岭回归的主要改善来自未见细胞系。药物和细胞系同时留出时改善很小。显微影片中，联合模型未能超过保持形状不变的基线。

前一阶段的 [表型张量、命运转移与 MagCell 对照](wave/README.md) 和 [Lean 证明](formal/Wave.lean) 区分了虚拟分化事件、实测净生长以及空间相互作用。

直接在浏览器打开 [web/index.html](web/index.html) 的本地副本。初始状态已暂停。运行后可调高斯幅度、周期和宽度。停止刺激、输入量化为零或跳过一拍时，位置、形状、有效年龄、营养场和事件计数保持不变，兴奋度与速度归零。节律观察器没有驱动权限。

**结论限于模型和所选记录。** 在 3 个周期、7 个相对脉宽和 8 个种子组成的 168 次模拟里，高次谐波功率占比与长宽比振幅在各组内排序一致。脉宽和峰高同时变化。不能单独归因于频谱，也无法从这些记录推断高斯刺激是生物活动的底层驱动。

![Pulse shapes, spectral power and simulated deformation](paper/Fig1.png)

| 证据 | 读法 |
| --- | --- |
| [Lean 数学规范](formal/Pulse.lean) | 10 个定理，涵盖零输入任意时长保持、整数算子有界及双采样功率在时间反转下不唯一。规范与 [JS 数值实现](web/operator.js) 分别检验。 |
| [形态和钙信号预测](results/forecast.csv) | 6 段显微视频和 2 份钙记录。高斯核在 14 个留出比较中有 6 个优于短历史基线，2 个在全部候选中误差最小。 |
| [敏感性分析](results/ridge.csv) | 按训练集标准化并对回归系数作惩罚。MSC 第二段只有 14 个可预测转移，外推不稳定。 |
| [已知生成机制](results/recovery.csv) | 4 种滤波器各 100 次，恢复了 96 个高斯核和 300 个其他核。此结果只适用于所设信噪比和候选集。 |
| [63 篇索引文献](paper/literature.csv) | 包含主题、PMID 和 DOI，可通过 PubMed 或 Europe PMC 复核。 |

![Prediction errors on held-out records and the synthetic recovery control](paper/Fig3.png)

## 控制条件与时间顺序

在 20 步周期内比较相同的 8 个随机种子。形变幅度指最后 5 个周期内，群体平均长宽比的最大值减去最小值。下表取 8 个种子的中位数。

| 保持不变的量 | 相对脉宽 5% | 相对脉宽 20% | 同时发生的变化 |
| --- | ---: | ---: | --- |
| 每步平均输入约 0.105 | 0.05894 | 0.01040 | 脉冲展宽时峰值降低 |
| 峰值 0.419 | 0.02401 | 0.04207 | 脉冲展宽时总量增加，形变在 7.5% 处最低 |

![固定均值和固定峰值的对照](extensions/figures/Fig4.png)

将一个不对称双峰序列按时间反转，保持峰值、总量和功率谱相同。8 对模拟中，反序组形变都更大。逐对计算相对增幅后，中位数为 19.45%。快、慢通道和形变更新都读取历史。功率谱丢失了顺序信息，因此不能单靠它推断模型形变。

![相同功率谱下的顺序对照](extensions/figures/Fig5.png)

新增 80 次运行包括 56 次固定峰值扫描、16 次顺序对照和 8 次默认条件回放。回放用于跟踪完整细胞，不能作为额外的独立生物样本。[逐种子结果](extensions/results/response.csv) 和 [相位汇总](extensions/results/phase_medians.csv) 可直接检查。相位滞后按周期比例存储。

## Reproduction

Use Node.js 22 or newer, Python 3.12 and Lean via elan. From a local checkout run

```sh
node tests.cjs
lean formal/Pulse.lean
python -m pip install -r requirements.txt
python tracks.py
python sensitivity.py
node sweep.cjs
python spectral.py
python report_data.py
python figures.py
python -m unittest discover tests
```

The image archives total about 180 MB. The two calcium files and three image archives are fetched from their sources. Their SHA-256 digests are checked by [legacy/analyse.py](legacy/analyse.py) and [tracks.py](tracks.py). Local caches and raw source files are excluded. For the historical single-gain comparison run `node legacy/run.cjs` followed by `python legacy/analyse.py`.

The script `sensitivity.py` also executes the primary forecast. Only training data select the scale (1, 2 or 4 frames). Held-out rows are overlapping transitions. They must not be treated as independent donors. Each movie is held out once per outcome. Calcium files use separate histories before and after the midpoint. A positive gain means lower test RMSE than baseline. Morphology uses the history of centroid displacement, and calcium uses the history of fluorescence. Neither proxy is an observed Gaussian stimulus.

The 96 default simulations and 168 waveform runs share the same code as the interactive model. `spectral.py` verifies Parseval's identity, uses the final five cycles, and computes phase lags and power fractions. `report_data.py` rebuilds the offline values in the UI. `figures.py` rebuilds all three figures, including outlines from the original microscopy annotations. The Gaussian control in the historical comparison uses a different activity equation and a different order of averaging.

### Additional controls and offline guide

After the steps above, run these commands from the same directory.

```sh
python -m pip install -r extensions/requirements.txt
node extensions/controls.cjs
python extensions/analyse.py
python extensions/plots.py
npm install --no-save --package-lock=false --ignore-scripts d3@7.9.0
python extensions/guide.py
```

Open `cache/v3/gallery.html` offline to switch between the 14 precomputed conditions and browse five new figures. Matplotlib renders figures 4, 5 and 7. Vega-Lite renders figures 6 and 8. The page embeds D3, its license, input samples and plot images. The exports in `extensions/figures` include SVG and PDF versions. The optional `--d3` and `--out` arguments select the local D3 package directory and destination file.

## Scope and attribution

Exploratory study of externally gated cell dynamics. This is a numerical model, with no actuation of biological systems. The model requires an external signal by design. Its zero-input invariant cannot establish the cause of biological rhythms.

- Run `node tests.cjs` and `lean formal/Pulse.lean` to check the numerical cases and the mathematical specification.
- Run `python -m pip install -r requirements.txt`, `python tracks.py`, `python forecast.py`, `node sweep.cjs`, then `python spectral.py` to regenerate the results from the repository root. Data files are downloaded with checksum verification.
- The six movies come from the [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/), using silver segmentation and gold tracking annotations. See [Maška et al.](https://doi.org/10.1038/s41592-023-01879-y) for the benchmark. Calcium examples [A](https://github.com/jenniferkbriggs/Functional_and_Structural_Networks) and [B](https://github.com/jenniferkbriggs/Islet_Heterogeneity) are from Jennifer Briggs' public repositories. Their donor independence is unknown. Source data remain subject to their original terms.
- The earlier single-gain simulation in `legacy/` is kept for comparison. All exposure controls outside Gaussian mode are offline analyses.
