dashboard:
	PYTHONPATH=. .venv/bin/python scripts/dashboard.py

dev:
	PYTHONPATH=. nice .venv/bin/python scripts/bench_dev.py --seeds 12

test:
	PYTHONPATH=. .venv/bin/python -m pytest -q -p no:cacheprovider tests/cap tests/exec

# full suite (~17 min on 4 workers; needs pytest-xdist, pytest-timeout)
test-all:
	TMPDIR=$(CURDIR)/.tmp PYTHONPATH=. nice .venv/bin/python -m pytest -q -p no:cacheprovider -n 4 --timeout 600 tests
