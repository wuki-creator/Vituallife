"""Bundle D3, the actual sampled inputs and five figures into one local page."""
from argparse import ArgumentParser
from base64 import b64encode
import csv
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def responses(arm):
    fixed_mean = arm == "FixedMean"
    raw = ROOT/"results/dynamics.csv" if fixed_mean else HERE/"results/controls.csv"
    samples = {}
    for row in read_rows(raw):
        if (row["arm"] != ("Sweep" if fixed_mean else arm)
                or int(row.get("period", 20)) != 20 or int(row["seed"]) != 41386
                or int(row["tick"]) <= 220):
            continue
        samples.setdefault(float(row["width"]), {})[int(row["tick"])] = float(row["u"])
    summary = list(read_rows(HERE/"results/response.csv"))
    result = []
    for width, cycle in sorted(samples.items()):
        u = [cycle[t] for t in range(221, 241)]
        group = [r for r in summary if r["arm"] == arm and float(r["width"]) == width]
        assert len({r["seed"] for r in group}) == len(group) == 8
        assert all(max(u) == float(r["peak"]) and
                   math.isclose(sum(u)/len(u), float(r["dose"])) for r in group)
        y = [float(r["aspect_range"]) for r in group]
        result.append(dict(w=round(100*width, 1), peak=max(u), mean=sum(u)/len(u),
                           H=float(group[0]["harmonic"]), u=u,
                           lo=min(y), mid=median(y), hi=max(y)))
    assert len(result) == 7
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--d3", type=Path, default=ROOT/"node_modules/d3")
    parser.add_argument("--out", type=Path, default=ROOT/"cache/v3/gallery.html")
    args = parser.parse_args()
    runs = {a: responses(a) for a in ("FixedMean", "FixedPeak")}
    assert runs["FixedMean"][2]["u"] == runs["FixedPeak"][2]["u"]
    images = ["data:image/png;base64," +
              b64encode((HERE/f"figures/Fig{i}.png").read_bytes()).decode("ascii")
              for i in range(4, 9)]
    lib = (args.d3/"dist/d3.min.js").read_text(encoding="utf-8")
    license_text = (args.d3/"LICENSE").read_text(encoding="utf-8")
    assert "</script" not in lib.lower()
    html = (HERE/"guide.template.html").read_text(encoding="utf-8")
    html = html.replace("/*RUNS*/", json.dumps(runs, allow_nan=False))
    html = html.replace("/*IMAGES*/", json.dumps(images))
    html = html.replace("/*D3LIB*/", f"\n/*{license_text}*/\n{lib}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"Saved {args.out} with {len(images)} embedded figures")


if __name__ == "__main__":
    main()
