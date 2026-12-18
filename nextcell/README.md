# Predicting genetic perturbations with a shared response operator

The new model uses the [common readout space](../formal/SharedGeometry.zh.md) of the Wave and MagAOP-Cell predictors. It corrects frozen predictions on a measured gene panel. A second operator uses control correlations to transfer responses to a cell line without its perturbation labels. This is a static response predictor. Temporal dynamics and cell fates are outside these assays.

## Matched tests

![Replayed splits and paired differences from comparators](figures/Fig15.png)

| Test | n | MagAOP | Wave | Convex blend | Previous bands | Shared |
|---|---:|---:|---:|---:|---:|---:|
| Adamson | 87 | .33343 | .30660 | .32864 | .30149 | .33375 |
| Norman | 230 | .68925 | .63472 | .69104 | .67292 | .67509 |
| K562 | 1,835 | .22284 | .20721 | .22283 | .22162 | .21849 |
| RPE1 | 1,928 | .24223 | .21635 | .24229 | .24287 | .24407 |
| RPE1 shared targets | 1,628 | .25658 | .23273 | .25833 | .25874 | .25234 |
| K562 → RPE1 with labelled RPE1 training data | 1,628 | .56741 | .53937 | .56842 | .56868 | .56938 |
| Norman, both genes withheld | 129 | .17765 | .12038 | .17084 | .15666 | .17311 |
| Norman, trained on singles | 129 | .54253 | .39593 | .53938 | .51910 | .54904 |

These are mean cis-masked cPCC scores relative to the fitting-fold mean. The first six rows reproduce the earlier fivefold outer splits. The two Norman pair protocols score the same 129 combinations under different training conditions. The former removes both genes from every labelled fitting and calibration example across 15 splits. The latter fits 77 single perturbations, calibrates on 24 other singles and scores every double perturbation once. With all 101 singles available, adding the two observed effects reached .83770, well above the learned estimators. The arithmetic mean reached .75752. The additive baseline has no measured constituents under the stricter split.

With source responses and target training labels, the new operator improved PDS over MagAOP-Cell by .01354 [.01166, .01542]. The cPCC difference was .00197 [−.00055, .00450]. On K562 alone cPCC decreased by .00434. The previous bands predictor uses four blocks of graph modes. The new operator uses response singular directions and graph smoothing jointly. The splits have been used in model development and these comparisons are exploratory.

## Operator

Let $m,w$ denote MagAOP and Wave predictions, $\mu$ the training mean and $h$ a local estimate. The latter averages training deviations with positive fourth-power cosine similarities and a unit-mass training mean. Cosines use seven control-derived views centred on the training rows. When available, the K562 source field receives half the similarity weight.

Let $P_b$ project onto right singular directions of centred training responses grouped by ranks 1, 2–8, 9–32 and 33–512. Let $S=W\,\mathrm{diag}((1+\omega_j^2)^{-1})W^\top$ use the training graph basis. For each of $u=m-\mu,w-m,h-m$, form columns $P_bu$ and $SP_bu$ in the same readout space. Stack the valid calibration positions as rows of $X$, with residual $r=y-m$. This produces 24 coefficients.

$$
D=(0.05+32/n_{\rm cal})\,\mathrm{diag}\big((X^\top X)_{jj}+10^{-10}\big),\qquad
\beta=(X^\top X+D)^{-1}X^\top r,\qquad
\hat y=m+X_{\rm query}\beta .
$$

The diagonal penalty is strictly positive. The normal equation gives a decrease of $\beta^\top X^\top r$ relative to the zero correction on the penalized calibration objective. This algebra gives no guarantee on a new test example. The two ablations use only the three input directions or their twelve SVD projections. The upstream gate and this model share calibration panels. Performance comes only from the outer tests.

## Zero destination labels

![Transfer across the two cell lines and mapping controls](figures/Fig16.png)

The 512-gene panels overlap on 156 unique symbols. We align columns by name and match 1,628 common perturbations. For each line stack the two control correlation views into $C_s,C_t$ with 3,256 rows, setting self-correlations to zero. For row-vector predictions, use

$$
B=I+(C_s^\top C_s+\lambda I)^{-1}C_s^\top(C_t-C_s),\qquad
\lambda=\mathrm{tr}(C_s^\top C_s)/156,\qquad \hat y_t=\hat y_s B.
$$

This minimizes $\|C_s B-C_t\|_F^2+\lambda\|B-I\|_F^2$. We suppress direct target coordinates before mixing and mask them in scoring. Target control features and gene identities are available. There are zero destination perturbation labels in fitting. The main map uses all matched control rows. A sensitivity analysis excludes test anchor rows for each fold. Another drops all 54 targets that need a cis mask, leaving 1,574. A fixed permutation breaks the control correspondences.

| Direction | Direct MagAOP | Mapped MagAOP | Direct shared | Mapped shared | Shared, test anchors excluded |
|---|---:|---:|---:|---:|---:|
| K562 → RPE1 | .08483 | .10559 | .08374 | .10336 | .10290 |
| RPE1 → K562 | .10608 | .13644 | .10722 | .13778 | .13752 |

For these rows the source predictor also holds out the test perturbation. The score is a **fold-centred contrast correlation**. Predictions and measurements each lose their own per-gene test-fold mean at scoring time, excluding the direct target entries. This score differs from 512-gene cPCC. No destination labels enter the predictions. Giving both predictors the map leaves changes of −.00223 and +.00135, both with intervals spanning zero. In the easier protocol where the same perturbation was measured in the source, mapping its measured response raised contrast from .23991 to .27695 and from .23943 to .28102.

## Reproduction

Use the [pinned source and data instructions](../fusion/README.md) and the same software environment. Retain the fold-level predictions generated by the fusion replay, the strict replay and the previous summary CSVs. K562 also needs the ordered panel symbols in the targets archive or a matching k562_top512_symbols.npy file. Only use trusted upstream archives. Run from the repository root.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python nextcell/run_panel.py
python nextcell/pair.py
python nextcell/zero.py
python nextcell/summarize.py
python nextcell/figures.py
python -m unittest discover nextcell
python -m unittest discover tests
~~~

[Summary](results/summary.csv) · [folds](results/folds.csv) · [paired differences](results/paired.csv) · [gene sensitivity](results/gene_intervals.csv) · [operator fits](results/audit.csv) · [replay audit](results/check.csv) · [control maps](results/transport.csv)

The tables pool perturbation scores with equal weight. A blank measure denotes a different scoring protocol. Intervals use 5,000 paired within-fold resamples of fixed scores. They omit refitting, re-centring, re-ranking and correction for multiple comparisons. Gene sensitivity uses products of exponential weights for the two constituents of each pair. There are only two cell lines in the directional comparison. These estimates cannot quantify variation across a population of new cell lines. Individual expression profiles, model matrices and training caches are excluded.
