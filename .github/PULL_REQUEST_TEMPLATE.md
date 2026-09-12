## What this changes

<!-- One or two sentences. Link the issue if there is one. -->

## Why

<!-- The problem being solved, not a restatement of the diff. -->

## Checklist

- [ ] `python3 -m py_compile manager.py tools/check-i18n.py` passes
- [ ] `bash -n install.sh` passes
- [ ] `python3 tools/check-i18n.py` passes
- [ ] New or changed UI strings have a matching entry in `i18n/en.json`
- [ ] No string literal in `manager.py` was translated without updating `i18n/en.json`
- [ ] Comments, docstrings and documentation are in English
- [ ] Documentation updated if behaviour changed
- [ ] `CHANGELOG.md` updated for anything user-visible

## Tested on

<!-- GPU model, driver version, vLLM image tag — or "not tested on hardware". -->
