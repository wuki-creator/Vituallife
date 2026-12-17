# Vituallife

[![Formal and numerical checks](https://github.com/wuki-creator/Vituallife/actions/workflows/check.yml/badge.svg)](https://github.com/wuki-creator/Vituallife/actions/workflows/check.yml)

## 虚拟生命体的高斯驱动实验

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

## Scope and attribution

Exploratory study of externally gated cell dynamics. This is a numerical model, with no actuation of biological systems. The model requires an external signal by design. Its zero-input invariant cannot establish the cause of biological rhythms.

- Run `node tests.cjs` and `lean formal/Pulse.lean` to check the numerical cases and the mathematical specification.
- Run `python -m pip install -r requirements.txt`, `python tracks.py`, `python forecast.py`, `node sweep.cjs`, then `python spectral.py` to regenerate the results from the repository root. Data files are downloaded with checksum verification.
- The six movies come from the [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/), using silver segmentation and gold tracking annotations. See [Maška et al.](https://doi.org/10.1038/s41592-023-01879-y) for the benchmark. Calcium examples [A](https://github.com/jenniferkbriggs/Functional_and_Structural_Networks) and [B](https://github.com/jenniferkbriggs/Islet_Heterogeneity) are from Jennifer Briggs' public repositories. Their donor independence is unknown. Source data remain subject to their original terms.
- The earlier single-gain simulation in `legacy/` is kept for comparison. All exposure controls outside Gaussian mode are offline analyses.
