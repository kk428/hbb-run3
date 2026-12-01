#!/usr/bin/env bash
# Quick local check of the processor. Any extra arguments go to src/run_quick.py,
# e.g.  scripts/test_one.sh --mode save-skim-nosysts --max-chunks 1
#       scripts/test_one.sh --files root://.../other.root --files-name OtherSample
#
# Exit code is 0 only if the run finished and wrote skims.
# The full log is saved to quicktest.log in the repo root.

set -o pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1

if ! voms-proxy-info --exists --valid 0:30 &>/dev/null; then
    echo "ERROR: no valid grid proxy. Run: voms-proxy-init --voms cms" >&2
    exit 1
fi

python -u -W ignore src/run_quick.py "$@" 2>&1 | tee quicktest.log
status=$?

echo
if [[ $status -eq 0 ]]; then
    echo "test_one.sh: PASSED (log: quicktest.log)"
else
    echo "test_one.sh: FAILED with exit code $status (log: quicktest.log)"
    echo "--- last 30 lines ---"
    tail -n 30 quicktest.log
fi
exit $status
