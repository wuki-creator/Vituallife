"""Validate aggregate release files without requiring protected or large matrices."""
from pathlib import Path
import csv
import unittest

ROOT = Path(__file__).resolve().parents[1] / 'fusion' / 'results'
SIZES = dict(adamson=87, norman=230, k562=1835, rpe1=1928,
             rpe1_shared=1628, rpe1_transfer=1628)


def read(file):
    with (ROOT / (file+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


class FusionResults(unittest.TestCase):
    def test_gene_disjoint(self):
        splits = read('strict_weights')
        self.assertEqual(len(splits), 15)
        self.assertEqual(sum(int(r['n_test']) for r in splits), 129)
        by_fold = {int(r['fold']): int(r['n_test']) for r in splits}
        for s in read('strict_summary'):
            scores = [r for r in read('strict_folds') if r['method'] == s['method']]
            self.assertEqual(len(scores), len(splits))
            for key in ('centered_pearson','pearson_delta','pds','mse'):
                avg = sum(by_fold[int(r['fold'])]*float(r[key]) for r in scores)/129
                self.assertAlmostEqual(float(s[key]), avg, places=9)

    def test_coverage(self):
        audit = read('weights')
        self.assertEqual(len(audit), 30)
        checks = read('verification')
        self.assertEqual(len(checks), 42)
        for row in checks:
            self.assertLess(abs(float(row['published'])-float(row['replay'])), 5e-5)
        for case, n in SIZES.items():
            rows = [r for r in audit if r['case'] == case]
            self.assertEqual({int(r['fold']) for r in rows}, set(range(5)))
            self.assertEqual(sum(int(r['n_test']) for r in rows), n)
            for r in rows:
                self.assertEqual(sum(int(r[k]) for k in ('n_fit','n_cal','n_test')), n)
                self.assertTrue(0 <= float(r['weight_wave']) <= 1)

    def test_pairs(self):
        data = {(r['case'], r['method']): r for r in read('summary')}
        folds = read('folds')
        for case, n in SIZES.items():
            for model in ('mag','fusion','wave','bands','fusion_flat'):
                rows = [r for r in folds if (r['case'],r['method']) == (case,model)]
                self.assertEqual(len(rows), 5)
                avg = sum(int(r['n'])*float(r['centered_pearson']) for r in rows)/n
                self.assertAlmostEqual(float(data[case,model]['centered_pearson']), avg, places=9)
        for r in read('paired'):
            if r['case'] == 'source_effect':
                a, b = ('rpe1_transfer',r['method']), ('rpe1_shared',r['method'])
            else:
                a, b = (r['case'],r['method']), (r['case'],r['reference'])
            metric = r['metric']
            self.assertAlmostEqual(float(data[a][metric])-float(data[b][metric]), float(r['delta']), places=9)
            self.assertLessEqual(float(r['low']), float(r['high']))
            self.assertLessEqual(int(r['better'])+int(r['tied']), int(r['n']))
