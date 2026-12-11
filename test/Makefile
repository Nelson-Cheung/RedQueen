ROOT := $(abspath ..)
PY ?= $(ROOT)/.tools/python/bin/python3

.PHONY: all test

all: test

test:
	PYTHONDONTWRITEBYTECODE=1 $(PY) $(ROOT)/test/test_model.py
