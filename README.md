# V4: carrier-phase structure from motion (simulation only)

Everything here is simulation or proof. Nothing is measured on hardware.

## Run (documented entry point)

```
.venv\Scripts\python run.py all quick      # minutes
.venv\Scripts\python run.py all full       # paper-grade Monte Carlo
.venv\Scripts\python run.py wp3 quick      # WP3 stage 1; "all" excludes wp3
.venv\Scripts\python -m pytest -q          # regression, WP2 and WP3 tests
```

`run.py` also takes `step0`, `wp1` or `wp2` in place of `all`. A `Makefile` with the same targets is kept, but `make` is not installed on this machine.

## Setup

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

CuPy needs the CUDA 12.x toolkit libraries.

## Devices

`run.py` uses the GPU by default (`CPSFM_DEVICE=cpu|gpu` overrides it). One exception: the WP2 rank Monte Carlo switches to CPU threads, because it solves many tiny matrices and the GPU was far slower at that.

WP2 saves each finished case to `results/wp2/<mode>_cases.jsonl` and skips it on the next run. Delete that file to recompute everything.

## Layout

| Path | Contents |
|---|---|
| `backend.py`, `cpsfm/` | Array backend and package |
| `config/` | One YAML per experiment, with seeds |
| `results/` | JSON and figures; `FINDINGS.md` |
| `docs/` | `proof.md`, `check_proof.py`, `precision.md`, `plan.md`, `wp3_design.md`, `bound_fixes.md` |
| `tools/` | Benchmarks, document generators and the stage-1 side studies (bound check, far field, lab and outdoor ranges) |
| `*.py` in the root (`fim*.py`, `sigsim.py`, ...) | Original stage-A scripts, left unchanged. `fim.py` to `fim4.py` are not ported |
