# hbb-run3

CMS Run 3 boosted H→bb analysis. A coffea processor (`categorizer`) reads NanoAOD,
applies corrections and selections, and writes flat parquet skims per region and
per systematic shift. Jobs run on LPC condor.

## Repository layout

- `src/hbb/processors/categorizer.py`: the processor. `process()` loops over shifts;
  `process_shift()` builds objects, weights, selections, regions and skims.
- `src/hbb/corrections.py`: JERC (`apply_jerc`), MET, muon and pileup corrections,
  weights. Contains a patch of coffea's `rand_gauss` (see Known issues).
- `src/hbb/objects.py`: object definitions (`good_ak4jets`, `good_ak8jets`, muons, ...).
- `src/hbb/run_utils.py`, `src/hbb/xsecs.py`: filesets and cross sections.
- `src/run.py`: entry point used by condor jobs. **Do not modify it for testing.**
- `src/run_quick.py`: fast local test runner. Use this to test changes.
- `src/condor/submit_from_yaml.py`, `src/submit_configs/*.yaml`: job submission.
- `scripts/test_one.sh`: runs `run_quick.py` and saves `quicktest.log`.
- `scripts/collect_errors.py`: groups condor `.err` files by distinct error.

## How things run

- Run everything from the repo root: the categorizer opens `src/hbb/*.json` by
  relative path.
- Local environment: micromamba env `hbb`. Condor jobs use a container with a
  different coffea version, so line numbers inside coffea differ between the two.
- Condor jobs **clone the git branch given by `--git-branch`** (currently `ttbar`).
  Local edits have no effect on condor until they are committed and pushed.
- Reading files over xrootd needs a grid proxy (`voms-proxy-init --voms cms`).
- Condor outputs: `/eos/uscms/store/user/kkrzyzan/<tag>_<nano>/<year>/<sample>/`
  with `parquet/<shift>/<region>/` and `pickles/`.

## coffea / dask facts (these have caused bugs before)

- Arrays are **lazy** `dask_awkward` arrays. Never use them where Python needs a
  concrete value: `if arr`, `if ak.num(x) == 0`, `bool()`, `len()`, `int()`.
  That raises `ConcretizationTypeError` while the graph is being built.
- Code inside `process_shift` only builds a graph. Errors from the actual data
  (empty arrays, out-of-range values) appear later, inside `dask.compute`, and
  happen **per partition (chunk)**. A per-partition problem needs a per-partition
  fix (inside `map_partitions` or the function it calls), not a Python `if`.
- A computation only runs if a returned output depends on it. Enabling a new skim
  or histogram can expose old bugs in code that was never actually computed.
- Partitions can legitimately contain zero jets or zero FatJets (NanoAOD only
  stores FatJets above a pT threshold), especially in low-HT samples.
- To patch a coffea module function, get the module with
  `importlib.import_module("coffea.jetmet_tools.CorrectedJetsFactory")`.
  `import coffea.jetmet_tools.CorrectedJetsFactory as m` returns the **class** of the
  same name, because the package's `__init__.py` re-exports it.

## Debugging procedure

1. For condor failures, run `python scripts/collect_errors.py <log dir>` first.
   Do not open individual `.err` files unless a group needs more detail.
2. Before editing, write down: the exact failing line, the object involved, a
   hypothesis, and the evidence for it. If the user named a suspected cause,
   check that first and say whether it is the cause.
3. Reproduce locally with `scripts/test_one.sh` (fast:
   `scripts/test_one.sh --mode save-skim-nosysts --max-chunks 1`). Use
   `--files <path> --files-name <name>` to test the file that failed on condor.
4. Make the smallest change that fixes the reproduced error.
5. Run `/verify`. A fix is only done when `scripts/test_one.sh` exits 0.

## Working rules

- Do not claim a fix works without showing the test output.
- If you have read the same file twice without learning anything new, or two fix
  attempts have failed, stop. Summarize your hypotheses and ask the user.
- Keep each change limited to the problem at hand. Do not reformat or refactor
  unrelated code.
- Never submit condor jobs, push, or delete outputs unless the user asks.

## Known issues

- **coffea `rand_gauss` crashes on partitions with no jets** (`IndexError: index 0
  is out of bounds for axis 0 with size 0`). `corrections.py` replaces it with a
  backport of coffea's upstream fix. Keep this patch until coffea is upgraded.
- `process()` sets `self._mupt_type` during muon shifts and never resets it, so
  later datasets in the same job would use the shifted muon pT.
- The `ttbar` / `ttbar-extra` regions (muon trigger + one muon) for MC: check with
  the user which weights dict (`weights_dict` or `weights_dict_mu`) is intended
  before changing it.
- "Dataset name not found in xsecs.py" is only a warning (weights not normalized).
  It appears when `--files-name` doesn't match an `xsecs.py` key.
