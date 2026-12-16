---
description: Check the current code changes with evidence (diff review + quick test run)
---

Verify the changes made so far. Extra context from the user: $ARGUMENTS

Do every step below in order. Do not skip steps, and do not say the fix works
unless step 4 passed.

1. **Show the diff.** Run `git diff` (and `git status` for new files). List each
   changed file and, in one line each, what changed.

2. **Explain each change against the original error.** For every hunk, state:
   - which line of the original traceback or symptom it addresses;
   - why it fixes that, in one or two sentences.
   If a hunk does not address the reported problem, say so and propose removing it.

3. **Check for these known traps.** Answer each with yes/no and the line number:
   - Is a lazy dask_awkward array used in a Python `if`, `bool()`, `len()`, `int()`,
     `float()`, or comparison whose result Python must decide? (Not allowed.)
   - Does the fix assume something about one event or one chunk that is only true
     for the whole dataset (or the reverse)? Remember that errors inside
     `dask.compute` run once per partition.
   - Does any new code depend on outputs that are never computed? Code only runs if
     a returned output depends on it.
   - Were MC-only and data-only paths (`isRealData`) both considered?
   - If a library function is patched, is the patch applied to the module object
     (via `importlib.import_module`), not to a class with the same name?
   - Are there edits in files unrelated to the problem?

4. **Run the quick test.** Run `scripts/test_one.sh` (add `--mode save-skim-nosysts`
   first for a faster check, then the default mode). Paste:
   - the exit code;
   - the "Skim summary" table, or the full traceback if it failed.
   If it fails, stop here and report the new error. Do not start another fix
   without asking the user.

5. **Report.** End with exactly one of:
   - `VERIFIED`: test passed, every hunk is explained, no traps found.
   - `NOT VERIFIED: <reason>`: anything else.
