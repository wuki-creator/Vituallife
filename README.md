# Vituallife

Exploratory study of externally gated cell dynamics. This is a numerical model, with no actuation of biological systems. The model requires an external signal by design. Its zero-input invariant cannot establish the cause of biological rhythms.

- Run `node tests.cjs` and `lean formal/Pulse.lean` to check the numerical cases and the mathematical specification.
- Run `python -m pip install -r requirements.txt`, `python tracks.py`, `python forecast.py`, `node sweep.cjs`, then `python spectral.py` to regenerate the results from the repository root. Data files are downloaded with checksum verification.
- The six movies come from the [Cell Tracking Challenge](https://celltrackingchallenge.net/2d-datasets/), using silver segmentation and gold tracking annotations. See [Maška et al.](https://doi.org/10.1038/s41592-023-01879-y) for the benchmark. Calcium examples [A](https://github.com/jenniferkbriggs/Functional_and_Structural_Networks) and [B](https://github.com/jenniferkbriggs/Islet_Heterogeneity) are from Jennifer Briggs' public repositories. Their donor independence is unknown. Source data remain subject to their original terms.
- The earlier single-gain simulation in `legacy/` is kept for comparison. All exposure controls outside Gaussian mode are offline analyses.
