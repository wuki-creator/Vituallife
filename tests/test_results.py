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
if __name__=="__main__":
    unittest.main()
