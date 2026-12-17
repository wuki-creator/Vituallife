import csv, unittest
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def read(path):
    with open(root / path, encoding="utf-8") as f:
        return list(csv.DictReader(f))
class Results(unittest.TestCase):
    def test_reference_ids(self):
        papers = read("paper/literature.csv")
        self.assertEqual(len(papers),len({p["doi"] for p in papers}))
        self.assertGreaterEqual(len(papers),51)
        self.assertTrue(all(p["pmid"].isdigit() and p["doi"].startswith('10.') for p in papers))

    def test_folds(self):
        data=read("results/forecast.csv")
        self.assertEqual(len(data),70)
        self.assertEqual(len({(r["dataset"],r["heldout"],r["endpoint"]) for r in data}),14)
        for r in data:
            self.assertTrue(float(r['rmse'])>0)
            if r['kernel']=='AR+current':
                self.assertAlmostEqual(float(r['gain']),0)
    def test_proof_sources(self):
        src=(root/'formal/Pulse.lean').read_text(encoding="utf-8")
        for bad in ['sorry','admit','unsafe','axiom ']:
            self.assertFalse(any(l.strip().startswith(bad) for l in src.splitlines()))

    def test_spectral_grid(self):
        sweep=read("results/sweep.csv")
        self.assertEqual(len(sweep),168)
        self.assertEqual(len({(s['seed'],s['period'],s['width']) for s in sweep}),168)
        for s in sweep:
            self.assertLess(abs(float(s['dose'])-.105),.0003)
            self.assertTrue(0<=float(s['harmonic'])<=1)
        power={}
        for r in read("results/spectrum.csv"):
            key=(r['seed'],r['period'],r['width'])
            power[key]=power.get(key,0.)+float(r['input'])
        self.assertEqual(len(power),168)
        for total in power.values():self.assertAlmostEqual(total,1.,places=9)

    def test_controls(self):
        rows=read('results/recovery.csv')
        self.assertEqual(len(rows),400)
        self.assertEqual(sum(v['winner']==v['known']=='Gaussian' for v in rows),96)
        self.assertEqual(sum(v['winner']==v['known'] for v in rows),396)
        self.assertEqual(sum(int(v['length']) for v in read('results/segments.csv')),5646)
if __name__=="__main__":
    unittest.main()
