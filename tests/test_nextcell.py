"""Consistency checks on the public aggregate tables, using only stdlib."""
from pathlib import Path
import csv
import unittest

D = Path(__file__).resolve().parents[1]/'nextcell'/'results'


def load(x):
    with (D/(x+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


class Results(unittest.TestCase):
    def test_preserved_and_coverage(self):
        checks = load('check')
        self.assertEqual(len(checks),27)
        self.assertLess(max(float(a['max_difference']) for a in checks),1.e-7)
        audit = load('audit')
        self.assertEqual(len(audit),3*46)
        for model,width in [('shared',24),('svd_only',12),('scalar',3)]:
            rows = [r for r in audit if r['model']==model]
            self.assertEqual(len(rows),46)
            self.assertEqual({int(r['width']) for r in rows},{width})
            self.assertTrue(all(float(r['calibration_objective_drop'])>=-1.e-7 for r in rows))
            for case,count in [('single_pair',1),('norman_strict',15)]:
                held = [r for r in rows if r['case']==case]
                self.assertEqual(len(held),count)
                self.assertEqual(sum(int(r['test']) for r in held),129)
        for r in load('transport'):
            self.assertEqual(int(r['target_labels_used']),0)
            self.assertEqual((int(r['common_genes']),int(r['common_targets'])),(156,1628))
            self.assertEqual(int(r['cis_masked']),54)

    def test_contrasts(self):
        means = {(r['case'],r['method']):r for r in load('summary')}
        blocks = {}
        for r in load('folds'):
            blocks.setdefault((r['case'],r['method']),[]).append(r)
        self.assertEqual(set(blocks),set(means))
        for key,row in means.items():
            n = int(row['n'])
            self.assertEqual(n,sum(int(r['n']) for r in blocks[key]))
            for metric in ['centered_pearson','contrast','pds','mse','pearson_delta']:
                if row[metric]:
                    val = sum(float(r[metric])*int(r['n']) for r in blocks[key])/n
                    self.assertAlmostEqual(float(row[metric]),val,places=9)
        for r in load('paired')+load('gene_intervals'):
            a,b = means[r['case'],r['method']], means[r['case'],r['reference']]
            self.assertAlmostEqual(float(a[r['metric']])-float(b[r['metric']]),float(r['delta']),places=9)
            self.assertLessEqual(float(r['low']),float(r['high']))
