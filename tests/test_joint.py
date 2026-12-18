"""Independent checks of the small summary tables without third-party libraries."""
import csv
import unittest
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]
def read(f):
    with (root/f).open(encoding='utf8',newline='') as data:
        return list(csv.DictReader(data))

class Joint(unittest.TestCase):
    def test_matched_controls(self):
        old=read('wave/results/repeat.csv')
        new=read('joint/results/transfer.csv')
        def key(row):
            return tuple(row[f] for f in ('task','seed','model','endpoint'))
        lookup={key(r):float(r['macro']) for r in new}
        self.assertEqual(len(lookup),240)
        for r in old:
            self.assertAlmostEqual(lookup[key(r)],float(r['macro']),places=9)
        for r in read('joint/results/paired.csv'):
            k=(r['task'],'614','joint',r['endpoint'])
            ref=(r['task'],'614',r['reference'],r['endpoint'])
            self.assertAlmostEqual(lookup[k]-lookup[ref],float(r['delta']),places=9)
            self.assertLessEqual(float(r['lo']),float(r['hi']))
    def test_inner_validation(self):
        g=read('joint/results/gains.csv')
        self.assertEqual(len(g),175)
        self.assertTrue(all(0<=float(r[k])<=1 for r in g for k in ['GR','count']))
        for seed in range(614,619):
            for task in ('line','drug','both'):
                self.assertEqual(sum(int(r['n']) for r in g if int(r['seed'])==seed and r['task']==task),5300)
        nested=read("joint/results/nested.csv")
        primary=read("joint/results/nested_groups.csv")
        self.assertEqual(len(nested),30)
        for r in nested:
            if r['seed']=='614':
                vals=[float(d['rmse']) for d in primary if (r['task'],r['endpoint'])==(d['task'],d['endpoint'])]
                self.assertAlmostEqual(mean(vals),float(r['macro']))
    def test_imaging_and_positive_control(self):
        a=read('joint/results/images.csv')
        self.assertEqual(len(a),63)
        for protocol in ['line','movie']:
            self.assertEqual(sum(int(r['n']) for r in a if r['protocol']==protocol and r['model']=='joint'),5041)
        sims=read('joint/results/simulation.csv')
        self.assertEqual(len(sims),80)
        def avg(world,name):
            return mean(float(r['rmse']) for r in sims if r['coupling']==world and r['model']==name)
        self.assertLess(avg('1','joint'),avg('1','no_field'))
        self.assertLess(abs(avg('0','joint')-avg('0','no_field')),1.e-4)
