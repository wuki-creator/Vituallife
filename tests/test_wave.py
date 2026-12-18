"""Audit server summaries with the standard library only."""
import csv
import unittest
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parents[1]/"wave/results"
def rows(name):
    with (root/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

class WaveResults(unittest.TestCase):
    def test_magcell(self):
        x=rows('native')
        self.assertEqual(len(x),16)
        self.assertLess(max(float(r['phasor_error']) for r in x),1e-10)
        self.assertAlmostEqual(mean(float(r['MagCell_auc']) for r in x if r['hostile']=='False'),.8)

    def test_summary(self):
        data=rows("drug_scores")
        self.assertEqual(len(data),48)
        for r in data:
            self.assertEqual(int(r['n']),5300)
            self.assertEqual(int(r['groups']),71 if r['task']=='line' else 104)
            self.assertLess(float(r['max_eq_gap']),1e-10)
            self.assertGreater(float(r['macro']),0)
        ref={(r['task'],r['endpoint'],r['model']):float(r['macro']) for r in data}
        for r in rows("drug_paired"):
            x,y=r["task"],r["endpoint"]
            self.assertAlmostEqual(float(r["delta"]),ref[x,y,r["model"]]-ref[x,y,r["reference"]])
        self.assertEqual(len(rows("repeat")),90)
        for r in rows("repeat"):
            if r['seed']=='614':
                self.assertAlmostEqual(float(r['macro']),ref[r['task'],'GR' if r['endpoint']=='GR' else 'RelativeCount',r['model']])

    def test_motion_and_pulses(self):
        data=rows('motion')
        self.assertEqual(len(data),54)
        self.assertEqual(sum(int(r['n']) for r in data if r['model']=='phase' and r['protocol']=='line'),5041)
        self.assertLess(max(float(r["err"]) for r in data),1e-10)
        self.assertEqual(len(rows('virtual')),40)
        self.assertEqual(len(rows('population')),56)
        self.assertTrue(all(float(r['fraction_changed'])==0 for r in rows('virtual') if r["action"]=='untouched'))

    def test_absorbing_lineages(self):
        data=rows('commitment')
        self.assertEqual(len(data),120)
        for r in data:
            for p in ('','sim'):
                self.assertAlmostEqual(float(r[p+'U'])+float(r[p+'C']),128+float(r[p+'V']))
                self.assertGreaterEqual(float(r[p+'C']),0)
