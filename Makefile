PY ?= /local/MQICHU/envs/l2606_simplemask_refact/bin/python

.PHONY: test lint

# There is no `ui` target: src/pysimplemask/gui/view/ui_mask.py is written by
# hand and is the source of the layout. mask.ui beside it is a backup.

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check src tests
