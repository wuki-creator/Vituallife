# Joint models of histories and fields

The synthetic generator provides pulse schedules, past states and spatial positions together. The movies provide histories and coordinates. The growth screen provides concentration curves and annotations. The three implementations test related ideas with different inputs. They do not validate drug-induced waveform mediation in a single population.

## What changed

- [dynamics.py](dynamics.py) uses a bounded phase-difference field. A synthetic positive control has an explicit pulse gate. The imaging predictor uses eight frames of measured history, a neighbourhood term and its products with the temporal coordinates. Prediction is one step ahead.
- [transfer.py](transfer.py) fits the original spectral ridge curve B, then corrects its error with similar reference profiles. The prediction for query q is B(q) + α Σ w(q,j)[Y(j) − B(j)]. We use α = 0.5 as the primary comparison. All reference observations belong to the outer training set. A Gaussian kernel uses the same descriptors as the prior comparison. The reference field is an adaptation of [MagCell](https://github.com/wuki-creator/magcell/tree/27a8a1b21787a1ef7ad5ed961881eeef7103348e). It uses no measured tissue coordinates.
- [nested.py](nested.py) fits α separately for each endpoint using a second grouped split inside each training set. It clips the least-squares estimate to [0,1]. A double holdout excludes both axes on both levels. The train-only estimate is a secondary analysis.
- [figures.py](figures.py) generates figures 9–12 as 400 dpi PNG, SVG and PDF files. Figure 9 uses the earlier threshold-lineage simulations, and figure 10 includes the original MagCell recovery experiment.

## Held-out results

Lower macro RMSE is better. Each entry averages five assignments, with the same 5,300 profiles, 104 drug names and 71 lines reused. We hold out names, not chemical scaffolds. Concentration rank is the spectral axis for this assay.

| GR estimator | New drug | New line | Both |
| --- | ---: | ---: | ---: |
| Spectral ridge | 0.47097 | 0.30890 | 0.47477 |
| Field adapter | 0.47340 | 0.30859 | 0.48097 |
| Ordinary ridge | 0.47203 | 0.30644 | 0.47567 |
| Joint, α = 0.5 | 0.46890 | 0.30460 | 0.47457 |
| Joint, α = 1 | 0.46800 | 0.30281 | 0.47445 |
| Joint, train-only α | 0.46901 | 0.30291 | 0.47476 |

![Primary comparisons](figures/Fig12.png)

The fixed full correction is a sensitivity arm. Claiming it as an independently selected best model would require a fresh test. In [paired.csv](results/paired.csv), differences are primary minus comparator for assignment 614. Intervals use 5,000 paired resamples over held-out groups and resample both axes on the crossed task. Each of the three intervals against the field adapter includes zero. The observed improvement over spectral ridge is concentrated in the line holdout. At the same correction weight, ordinary ridge also consistently competes with spectral ridge.

In the imaging data the joint model yielded 0.09990 for held-out datasets and 0.11853 for held-out movies, compared with 0.09812 and 0.10540 for predicting no change. The simulated gain, from 0.01722 to 0.00916 under genuine coupling, is a test of the known generator.

## Reproduction

Run the [earlier analyses](../wave/README.md) first to obtain the verified MagCell checkout, the compact screen, the tracked masks and the original model summaries. Then run the following commands from the checkout root.

```sh
python joint/transfer.py
python joint/nested.py
python joint/dynamics.py
python joint/figures.py
python -m unittest discover tests
```

The three fit scripts were run with Python 3.8.10, NumPy 1.24.4, pandas 2.0.3 and scikit-learn 1.3.2. The plots were exported separately. The fit checks reproduce 90 previous group summaries and 36 microscopy outcomes to numerical tolerance. The synthetic controls hold out tissues and pulse schedules simultaneously. The interval estimates are conditional on fitted predictions. They do not measure independent laboratory replication.

## Audit files

- [Transfer](results/transfer.csv) and [nested estimates](results/nested.csv) report macro and pooled errors for both outcomes. The second output, relative count, is correlated with the growth-rate metric.
- [Gains](results/gains.csv) lists training-only weights for each outer fold. The first split contributes paired test groups in [primary groups](results/primary_groups.csv) and [nested groups](results/nested_groups.csv). [Average groups](results/average_groups.csv) summarizes split variation at the group level.
- [Image results](results/images.csv) and [simulation scores](results/simulation.csv) keep individual held-out scores. The CTC datasets differ in imaging modality and mask type.
- Sources include [HMS LINCS 20268](https://lincs.hms.harvard.edu/explore/hafner-natmethods-2016/index.html), [the growth-rate metric](https://doi.org/10.1038/nmeth.3853), and the [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/).
