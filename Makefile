PYTHON ?= python3

.PHONY: install run clean

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) -m src.main

clean:
	rm -rf src/__pycache__ __pycache__
