#!/usr/bin/env python3
"""Sum the sumw values of coffea output pickles and count parquet skim files, per sample.
 
Give one directory per sample: either the sample directory itself or its "pickles"
subdirectory (both .../2024/QCD_HT-600to800 and .../2024/QCD_HT-600to800/pickles work).
For each sample:
  - sumw      : sum of "sumw" over every <sample>/pickles/*.pkl (0 if there are none, e.g. data)
  - n_files   : number of parquet files in <sample>/parquet/nominal/<region>/
                and <sample>/*/parquet/nominal/<region>/
  - n_pickles : number of pickle files (for MC this should equal n_files)
 
A table is printed, and the result is written to a JSON file as
{sample: {"sumw": ..., "n_files": ..., "n_pickles": ...}}.
 
Usage: python print_sumw.py /path/to/2024/* [-o sumw.json] [-r ttbar] [-v]
"""
 
import argparse
import json
import pickle
from pathlib import Path
 
 
def find_sumw(obj):
    """Yield every "sumw" dict found anywhere in nested dicts."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key == "sumw" and isinstance(val, dict):
                yield val
            else:
                yield from find_sumw(val)
 
 
def sample_dir(path):
    """Return the sample directory, skipping a trailing "pickles" subdirectory.
 
    .../2024/QCD_HT-600to800/pickles -> .../2024/QCD_HT-600to800
    .../2024/QCD_HT-600to800         -> .../2024/QCD_HT-600to800
    """
    path = Path(path).resolve()
    if path.name == "pickles":
        path = path.parent
    return path
 
 
def count_parquet(sdir, region):
    """Number of parquet files for this sample and region."""
    patterns = [f"parquet/nominal/{region}/*.parquet", f"*/parquet/nominal/{region}/*.parquet"]
    files = set()
    for pattern in patterns:
        files.update(sdir.glob(pattern))
    return len(files)
 
 
def sum_pickles(sdir, verbose=False):
    """Return (total sumw, number of pickle files, files without sumw, dataset keys seen)."""
    files = sorted((sdir / "pickles").glob("*.pkl"))
    total = 0.0
    no_sumw = []
    datasets = set()
 
    for fname in files:
        with open(fname, "rb") as f:
            out = pickle.load(f)
 
        file_total = 0.0
        found = False
        for sumw in find_sumw(out):
            for dataset, val in sumw.items():
                found = True
                datasets.add(dataset)
                file_total += float(val)
 
        if not found:
            no_sumw.append(fname)
        total += file_total
        if verbose:
            print(f"  {fname}: sumw = {file_total:.6g}")
 
    return total, len(files), no_sumw, datasets
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="+", help="sample directories (or their pickles subdirectories)")
    parser.add_argument("-o", "--output", default="sumw.json", help="output JSON file (default: sumw.json)")
    parser.add_argument("-r", "--region", default="ttbar", help="skim region whose parquet files are counted (default: ttbar)")
    parser.add_argument("-v", "--verbose", action="store_true", help="also print each pickle file's sumw")
    args = parser.parse_args()
 
    rows = []
    warnings = []
    seen_names = set()
    for d in args.dirs:
        sdir = sample_dir(d)
        name = sdir.name
        if not sdir.is_dir():
            warnings.append(f"{d}: not a directory, skipped")
            continue
        if name in seen_names:
            warnings.append(f"{name}: sample name used by more than one directory; "
                            f"using full path {sdir} for this one")
            name = str(sdir)
        seen_names.add(name)
 
        total, npickles, no_sumw, datasets = sum_pickles(sdir, args.verbose)
        nparquet = count_parquet(sdir, args.region)
        rows.append((name, total, nparquet, npickles))
 
        if nparquet == 0:
            warnings.append(f"{name}: no parquet files found in parquet/nominal/{args.region}/")
        if npickles > 0 and npickles != nparquet:
            warnings.append(f"{name}: {npickles} pickle file(s) but {nparquet} parquet file(s)")
        if no_sumw:
            warnings.append(f"{name}: {len(no_sumw)} of {npickles} pickle file(s) had no sumw: "
                            + ", ".join(f.name for f in no_sumw))
        if len(datasets) > 1:
            warnings.append(f"{name}: sumw from more than one dataset was added together: "
                            + ", ".join(sorted(datasets)))
 
    width = max([len(r[0]) for r in rows] + [len("sample")])
    print(f"{'sample':<{width}}  {'sum_w':>14}  {'n_files':>7}  {'n_pickles':>9}")
    for name, total, nparquet, npickles in rows:
        print(f"{name:<{width}}  {total:>14.6g}  {nparquet:>7d}  {npickles:>9d}")
    print()
 
    result = {name: {"sumw": total, "n_files": nparquet, "n_pickles": npickles}
              for name, total, nparquet, npickles in rows}
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {len(result)} sample(s) to {args.output}")
 
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  {w}")
 
 
if __name__ == "__main__":
    main()
 