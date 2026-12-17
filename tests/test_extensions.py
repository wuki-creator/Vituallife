"""Regression checks on the small, committed paired summaries."""
import csv
from pathlib import Path
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT/path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = read("extensions/results/response.csv")
        cls.index = {(r["arm"], int(r["seed"]), float(r["width"])): r for r in rows}
        cls.seeds = range(41386, 41394)
        cls.widths = [i / 40 for i in range(2, 9)]
        if len(rows) != 128 or len(cls.index) != len(rows):
            raise ValueError("Expected one row for each of 128 arm/width/seed settings")

    def test_constraints_and_crossover(self):
        for seed in self.seeds:
            for w in self.widths:
                avg = self.index["FixedMean", seed, w]
                peak = self.index["FixedPeak", seed, w]
                self.assertAlmostEqual(float(avg["dose"]), .105, delta=.0003)
                self.assertEqual(float(peak["peak"]), .419)
                if w == .1:
                    for key in ("dose", "peak", "harmonic", "aspect_range", "activity_lag"):
                        self.assertAlmostEqual(float(avg[key]), float(peak[key]))

    def test_excursions(self):
        def curve(arm):
            return [median(float(self.index[arm, s, w]["aspect_range"]) for s in self.seeds)
                    for w in self.widths]
        mean, peak = curve("FixedMean"), curve("FixedPeak")
        self.assertEqual(mean, sorted(mean, reverse=True))
        self.assertLess(peak[0], peak[-1])
        self.assertEqual(self.widths[peak.index(min(peak))], .075)

    def test_paired_order(self):
        gains = []
        for seed in self.seeds:
            f, b = (self.index[a, seed, 0.] for a in ("Forward", "Reverse"))
            for key in ("peak", "dose", "harmonic"):
                self.assertAlmostEqual(float(f[key]), float(b[key]))
            gains.append(100 * (float(b["aspect_range"]) / float(f["aspect_range"]) - 1))
        self.assertGreater(min(gains), 0)
        self.assertAlmostEqual(median(gains), 19.45, delta=.005)

    def test_phase_matches_original_sweep(self):
        sweep = read("results/sweep.csv")
        phase = read("extensions/results/phase_medians.csv")
        self.assertEqual(len({(r["period"], r["width"]) for r in phase}), 21)
        for row in phase:
            block = [r for r in sweep if r["period"] == row["period"]
                     and float(r["width"]) == float(row["width"])]
            self.assertEqual(len(block), 8)
            for k in ("activity_lag", "aspect_lag"):
                self.assertAlmostEqual(float(row[k]), median(float(r[k]) for r in block))
