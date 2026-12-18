# MagAOP-Cell and spectral predictions of expression changes

We evaluated the [MagAOP-Cell manuscript and code](https://github.com/wuki-creator/AOPscientist/tree/2a2168ce461e9ec7c4500a995bb20ff4dcc2c73a/MagAOP-Cell) at revision `2a2168c`. This study predicts 512 expression changes per perturbation. The earlier [spatial MagCell and drug-response experiments](../joint/README.md) have different inputs and outcomes. No drug, time or cell lineage was inferred from the ordering of genes.

![Primary paired comparisons and transfer ablations](figures/Fig13.png)

## What changed

The upstream comparator is `precision_corsi`. We replayed the six fivefold runs, including 95 epochs and the upstream gate, with all test outcomes and log variance labels zeroed before fitting. SHA-256 checks cover five frozen modules, the scoring code, the driver and six public score archives. The largest absolute difference from the published perturbation-level metrics was below 2.6e-7. The reference file contains individual scores. We computed the mixtures from prediction vectors.

| Evaluation | Targets | MagAOP-Cell | Wave | Calibrated blend | Paired change, 95% interval |
|---|---:|---:|---:|---:|---:|
| Adamson | 87 | 0.33343 | 0.30660 | 0.32864 | −0.00479 [−0.01611, 0.00578] |
| Norman | 230 | 0.68925 | 0.63472 | 0.69104 | +0.00179 [−0.00620, 0.00941] |
| K562 | 1,835 | 0.22284 | 0.20721 | 0.22283 | −0.00001 [−0.00004, 0.00001] |
| RPE1 | 1,928 | 0.24223 | 0.21635 | 0.24229 | +0.00006 [−0.00081, 0.00088] |
| RPE1 shared | 1,628 | 0.25658 | 0.23273 | 0.25833 | +0.00175 [−0.00191, 0.00553] |
| K562 → RPE1 | 1,628 | 0.56741 | 0.53937 | 0.56842 | +0.00101 [−0.00074, 0.00283] |

Values are centred Pearson correlations (cPCC). The released evaluator subtracts the fitting-fold mean from both vectors before computing each masked correlation. The table reports a perturbation-weighted average. All six intervals for the primary blend include zero. The paired RPE1 rows share the same targets, outcomes, reference means and folds. The transfer run adds a 64-component encoding of the measured K562 response to the same perturbation. This raised MagAOP-Cell cPCC by 0.31083 [0.28550, 0.33824]. Both runs have labelled RPE1 training examples.

### Wave branch

The dose-domain model in the previous study regularized Fourier modes across nine dose ranks. We adapted its penalty to a signed graph of the readout genes. The graph uses only fitting-fold outcomes. Each gene joins its 24 strongest absolute correlations, retaining signs and taking the union of edges. Modes are eigenvectors of the signed normalized Laplacian. They have no physical time unit.

For mode j with eigenvalue ωⱼ, we predict the training-centred response using kernel ridge with penalty λ(1 + ωⱼ²). We select λ from powers of ten between 0.001 and 1,000 by generalized cross-validation within the fitting set. Four control-derived views contribute linear and Gaussian kernels. In the transfer arm the source representation contributes half the kernel. We reconstruct gene-space predictions and choose a single convex weight minimizing masked squared error on the two non-test calibration panels. These panels also inform the MagAOP-Cell gate. They are not independent validation samples.

### Controls and uncertainty

- `flat` omits frequency dependence. `scrambled` permutes the rows of the graph basis. `half` is an equal blend. On transfer the flat blend reached 0.56890, above the spectral blend by 0.00048.
- After seeing the first K562 result, we added exploratory calibration of residuals in four equal groups of ordered graph modes. `bands` uses both MagAOP deviations from the fitting mean and Wave minus MagAOP. `mag_bands` uses only the former. `duo` has two global coefficients. `bands_null` shuffles gene assignments for this calibration step. Each fit uses a diagonal ridge penalty of 10% of the design Gram diagonal.
- The transfer discrimination score (PDS) was 0.75715 for the original predictor, 0.76511 for MagAOP-only band calibration and 0.76582 for joint bands. The difference between joint and MagAOP-only calibration was 0.00071 [−0.00027, 0.00166]. A stable advantage specific to the graph penalty remains unproven.
- Intervals resample paired perturbation scores 5,000 times within fixed folds. They condition on fitted models and rank sets, do not adjust for shared genes or multiple comparisons, and do not represent independent replication across screens.

### Gene-disjoint comparison

![Calibration weights and changes in centred correlation across 15 held gene-group pairs](figures/Fig14.png)

The upstream Norman subgroup with zero available single-gene examples has 18 pairs. Each pair still has at least one gene occurring elsewhere in the non-test folds. We therefore ran a separate analysis. We hash-ordered individual gene names, assigned them round-robin to five groups and tested each unordered pair of groups including the diagonal. A split excludes every response involving either held group from fitting and calibration. Control-derived features remain available. Every one of 129 double perturbations is tested once across 15 splits.

Mean cPCC was 0.17765 for MagAOP-Cell, 0.12038 for Wave and 0.17084 for the blend. The paired blend change was −0.00681 [−0.01613, 0.00148]. Raw correlation rose by 0.00168. Eight splits assigned zero weight to Wave, exactly reproducing 87 of 129 predictions. Splits have 2–17 test pairs and 73–132 fitting examples. The stricter protocol changes both the fitting set and the test population. A comparison of its absolute scores with the 18 upstream cases would confound those differences.

## Reproduction

Use Python with NumPy, SciPy, pandas, PyTorch and Matplotlib. The model runs used Python 3.8, NumPy 1.24.4, SciPy 1.10.1, pandas 2.0.3 and PyTorch 2.2.2 with CUDA. Use trusted input archives only. Some upstream gene identifiers are NumPy object arrays.

1. Check out the upstream revision above using LF line endings. Prepare the four target and feature archives with its [dataset scripts](https://github.com/wuki-creator/AOPscientist/tree/2a2168ce461e9ec7c4500a995bb20ff4dcc2c73a/MagAOP-Cell/scripts) and generate `k562_effect_field.npz` with `make_transfer_field.py`. Prepared data and vector predictions are excluded here. The source for the external matrices is [scPerturb](https://doi.org/10.1038/s41592-023-02144-y). Exact numeric reproduction requires matching the upstream preprocessing, archived features and row order.
2. Point `MAG_CODE` to the pinned MagAOP-Cell directory, `MAG_SCORES` to its `results/external`, and `MAG_DATA` to a directory containing `{adamson,norman,rpe1,k562}_{features,targets}.npz` and the transfer field. Optionally set `MAG_K562` to a directory containing the legacy `k562_rich_features_v2.npz` and `k562_v4b_multiscale_id.npz` instead of the two canonical K562 files.
3. Run the following from the Vituallife root. Set `MAG_DEVICE=cpu` for CPU execution. A different numerical environment may change gate decisions. Evaluation checks all seven replayed means against the reference.

```sh
python fusion/replay.py
python fusion/evaluate.py
python fusion/compare.py
python fusion/strict.py
python fusion/strict.py score
python fusion/figure.py
python -m unittest discover fusion
python -m unittest discover tests
```

See [means](results/summary.csv), [paired comparisons](results/paired.csv), [folds](results/folds.csv), [blend weights](results/weights.csv), [exploratory coefficients](results/coefficients.csv) and [replay audit](results/verification.csv). The strict comparison has separate [means](results/strict_summary.csv), [pairs](results/strict_paired.csv), [folds](results/strict_folds.csv) and [split sizes](results/strict_weights.csv).
