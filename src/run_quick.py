"""
Fast, local test run of the categorizer on one (or a few) files.

Separate from run.py on purpose: run.py is what condor jobs use. This script
is for checking a fix in minutes before submitting anything.

Differences from run.py:
  * --max-chunks limits how many chunks per file are processed (default 2)
  * --step-size controls chunk size (default 20k events, same as run.py)
  * all outputs go to --outdir (default ./quicktest), not the repo root
  * synchronous dask scheduler by default, so tracebacks are complete
  * prints a summary of each skimmed region (rows x columns) at the end
  * exits non-zero on any failure, so scripts and agents can rely on the exit code

Must be run from the repo root: the categorizer opens src/hbb/*.json by relative path.

Example:
  python -u -W ignore src/run_quick.py --year 2024 --nano-version v15 \
      --files root://.../file.root --files-name QCD-4Jets_Bin-HT-100to200
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

DEFAULT_FILE = (
    "root://cmsdcadisk.fnal.gov//dcache/uscmsdisk/store/mc/RunIII2024Summer24NanoAODv15/"
    "QCD-4Jets_Bin-HT-100to200_TuneCP5_13p6TeV_madgraphMLM-pythia8/NANOAODSIM/"
    "150X_mcRun3_2024_realistic_v2-v2/100000/0111504c-5866-4a4f-bd5f-58515a9a5a77.root"
)
DEFAULT_NAME = "QCD-4Jets_Bin-HT-100to200"


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--year", default="2024", choices=["2022", "2022EE", "2023", "2023BPix", "2024"]
    )
    parser.add_argument(
        "--nano-version",
        default="v15",
        choices=["v12", "v12v2_private", "v14_private", "v15"],
    )
    parser.add_argument("--files", nargs="+", default=[DEFAULT_FILE], help="input NanoAOD files")
    parser.add_argument(
        "--files-name",
        default=DEFAULT_NAME,
        help="dataset name (use the xsecs.py name to get proper normalization)",
    )
    parser.add_argument(
        "--mode",
        default="save-skim",
        choices=["save-skim", "save-skim-nosysts", "btag-eff"],
        help="save-skim runs all systematic shifts; save-skim-nosysts is nominal only (faster)",
    )
    parser.add_argument(
        "--max-chunks", type=int, default=2, help="chunks per file to process (<=0 means all)"
    )
    parser.add_argument("--step-size", type=int, default=20_000, help="events per chunk")
    parser.add_argument("--outdir", default="quicktest", help="where all outputs are written")
    parser.add_argument("--BDT", action="store_true", help="evaluate BDT scores")
    parser.add_argument(
        "--scheduler",
        default="sync",
        choices=["sync", "threads"],
        help="sync gives complete tracebacks; threads is faster",
    )
    parser.add_argument(
        "--keep-chunks", action="store_true", help="keep the per-chunk parquet folders"
    )
    return parser.parse_args()


def check_cwd():
    if not Path("src/hbb/triggers.json").is_file():
        sys.exit(
            "ERROR: run this from the hbb-run3 repo root "
            "(the categorizer opens src/hbb/*.json by relative path)."
        )


def build_processor(args, skim_dir: Path):
    from hbb.processors import categorizer
    from hbb.xsecs import xsecs

    return categorizer(
        xsecs=xsecs,
        year=args.year,
        nano_version=args.nano_version,
        save_skim=args.mode == "save-skim",
        save_skim_nosysts=args.mode == "save-skim-nosysts",
        btag_eff=args.mode == "btag-eff",
        evaluate_BDT=args.BDT,
        skim_outpath=str(skim_dir),
    )


def summarize_skims(skim_dir: Path, outdir: Path, keep_chunks: bool) -> bool:
    """Combine each shift/region folder into one parquet and print a summary."""
    import pandas as pd

    folders = sorted({p.parent for p in skim_dir.rglob("*.parquet")})
    if not folders:
        print("WARNING: no skim parquet files were written.")
        return False

    print("\n=== Skim summary (shift / region: rows x columns) ===")
    for folder in folders:
        shift = folder.relative_to(skim_dir).parts[0]
        region = folder.name
        df = pd.read_parquet(folder)
        out_file = outdir / f"{shift}_{region}.parquet"
        df.to_parquet(out_file)
        print(f"{shift:>20} / {region:<15} {len(df):>8} x {df.shape[1]:<4} -> {out_file.name}")

    if not keep_chunks:
        shutil.rmtree(skim_dir)
    return True


def main() -> int:
    args = parse_args()
    check_cwd()

    import dask
    import uproot
    from coffea import nanoevents
    from coffea.dataset_tools import apply_to_fileset, max_chunks, preprocess

    from hbb.run_utils import get_dataset_spec

    outdir = Path(args.outdir).resolve()
    if outdir.exists():
        shutil.rmtree(outdir)
    skim_dir = outdir / "outparquet"
    skim_dir.mkdir(parents=True)

    dask.config.set(scheduler="synchronous" if args.scheduler == "sync" else "threads")
    xrootd = uproot.source.xrootd.MultithreadedXRootDSource
    uproot.open.defaults["xrootd_handler"] = xrootd

    tic = time.time()
    fileset = {f"{args.year}_{args.files_name}": args.files}
    print(f"Dataset: {args.year}_{args.files_name}  ({len(args.files)} file(s))")

    available, total = preprocess(
        get_dataset_spec(fileset),
        align_clusters=True,
        skip_bad_files=True,
        recalculate_steps=False,
        files_per_batch=1,
        file_exceptions=(OSError,),
        step_size=args.step_size,
        save_form=False,
        uproot_options={"xrootd_handler": xrootd, "allow_read_errors_with_report": True},
        step_size_safety_factor=0.5,
    )
    n_ok = sum(len(d["files"]) for d in available.values())
    n_all = sum(len(d["files"]) for d in total.values())
    print(f"Files preprocessed: {n_ok} / {n_all}")
    if n_ok == 0:
        sys.exit("ERROR: no files could be opened (check the path and your grid proxy).")

    if args.max_chunks > 0:
        available = max_chunks(available, args.max_chunks)
        print(f"Limiting to {args.max_chunks} chunk(s) of up to {args.step_size} events per file")

    processor = build_processor(args, skim_dir)
    full_tg, report = apply_to_fileset(
        data_manipulation=processor,
        fileset=available,
        schemaclass=nanoevents.NanoAODSchema,
        uproot_options={
            "allow_read_errors_with_report": (OSError, KeyError),
            "xrootd_handler": xrootd,
            "timeout": 1800,
        },
    )
    print(f"Graph built in {time.time() - tic:.1f} s; computing ({args.scheduler} scheduler)...")

    output, report = dask.compute(full_tg, report)

    with (outdir / "output.pkl").open("wb") as f:
        pickle.dump({"output": output, "report": report}, f)

    ok = True
    if args.mode != "btag-eff":
        ok = summarize_skims(skim_dir, outdir, args.keep_chunks)

    print(f"\nOutputs in {outdir}")
    print(f"Total time: {time.time() - tic:.1f} s")
    print("QUICKTEST PASSED" if ok else "QUICKTEST FINISHED WITH WARNINGS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
