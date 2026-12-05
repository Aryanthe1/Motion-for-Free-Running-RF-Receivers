PY ?= .venv/Scripts/python
export CPSFM_DEVICE ?= gpu
quick:
	$(PY) run.py all quick
full:
	$(PY) run.py all full
test:
	$(PY) -m pytest -q
