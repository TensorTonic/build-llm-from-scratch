PYTHON ?= python3

.PHONY: check list selftest

check:
	$(PYTHON) check.py

list:
	$(PYTHON) check.py list

selftest:
	$(PYTHON) check.py --solutions
