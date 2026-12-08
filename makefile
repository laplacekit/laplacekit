# Everything runs through uv, so the tools come from the project's venv.
# Quarto too: the `quarto-cli` package in the docs group ships the binary.
UV ?= uv run
QUARTO ?= $(UV) --group docs quarto
export QUARTO_PYTHON ?= $(CURDIR)/.venv/bin/python

TESTS ?= tests plugins/transformers/tests plugins/diffusers/tests plugins/subnet/tests plugins/heteroscedastic/tests plugins/reward/tests plugins/gp/tests plugins/marglik/tests
ARGS ?=
# Port for `make docs-serve`; override with `make docs-serve PORT=...`.
PORT ?= 4200

# The words after `make version` are a package and its new version, not targets.
ifeq (version,$(firstword $(MAKECMDGOALS)))
PACKAGE := $(word 2,$(MAKECMDGOALS))
NEW_VERSION := $(word 3,$(MAKECMDGOALS))
$(eval $(PACKAGE) $(NEW_VERSION):;@:)
endif

# laplacekit and each plugin release on their own, each with its own version.
PACKAGES = laplacekit $(patsubst plugins/%/pyproject.toml,laplacekit-%,$(wildcard plugins/*/pyproject.toml))

.PHONY: sync version test lint fix typecheck imports check docs-reference docs docs-full docs-serve docs-pages clean

sync:
	uv sync --group docs

# `make version` prints each package's version, `make version laplacekit-gp` one package's,
# and `make version laplacekit-gp 1.2.0` sets it, then updates uv.lock (`uv version`).
version:
ifeq ($(PACKAGE),)
	@for p in $(PACKAGES); do printf '%s ' $$p; uv version --package $$p --short; done
else ifeq ($(NEW_VERSION),)
	@uv version --package '$(PACKAGE)' --short
else
	@echo '$(NEW_VERSION)' | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$$' || { echo 'usage: make version [package [x.y.z]]'; exit 2; }
	uv version --package '$(PACKAGE)' '$(NEW_VERSION)'
endif

# Examples:
#   make test
#   make test TESTS=tests/test_front.py ARGS='-k tune'
# The tests run in parallel, one worker per CPU (pytest-xdist); `ARGS='-n 0'` runs them serially.
test:
	$(UV) pytest $(TESTS) -q -n auto $(ARGS)

lint:
	$(UV) ruff check
	$(UV) ruff format --check

# Fix lint warnings, then format (order matters).
fix:
	-$(UV) ruff check --fix
	$(UV) ruff format

typecheck:
	$(UV) ty check

imports:
	$(UV) lint-imports

# The same gate CI runs.
check: lint typecheck imports test

# torch warns that torch.jit.script is unsupported on Python 3.14+ when its own
# code calls it. Not ours, so the docs kernels ignore that one message (pytest
# does the same in pyproject.toml).
docs-reference docs docs-serve: export PYTHONWARNINGS = ignore:`torch.jit.script` is not supported:FutureWarning:torch.jit._script
# The docs kernels run docs/ipython/profile_default/startup/ first, which sets the figures'
# font to the Inter Display shipped in docs/assets/fonts.
docs-reference docs docs-serve: export IPYTHONDIR = $(CURDIR)/docs/ipython

docs-reference:
	$(UV) --group docs python docs/quartodoc_build.py build --config docs/_quarto.yml

# Shiki, for the post-render highlighting step, pinned by docs/package-lock.json.
docs/node_modules/.package-lock.json: docs/package-lock.json
	npm ci --prefix docs --no-audit --no-fund

# Pages are frozen (`freeze: auto` in docs/_quarto.yml): a page re-executes only
# when its source changed; the others reuse their outputs in docs/_freeze/.
docs: docs-reference docs/node_modules/.package-lock.json
	$(QUARTO) render docs
	$(UV) --group docs python docs/llms_txt.py

# Drops the frozen outputs, so every page re-executes (milestone ends).
docs-full:
	rm -rf docs/_freeze
	$(MAKE) docs

# Cloudflare Pages' build for PR previews (`pip install uv && make docs-pages`). Pages render
# from docs/_freeze/, so nothing executes: only the docs-site group is installed, without
# torch or the plugins, whose sources quartodoc reads from PYTHONPATH. It gets its own venv,
# so a local run leaves .venv alone. laplacekit.org itself deploys from docs.yml.
docs-pages: export UV_PROJECT_ENVIRONMENT = $(CURDIR)/.venv-docs
docs-pages:
	uv sync --only-group docs-site --no-install-project
	PYTHONPATH="$$(echo src plugins/*/src | tr ' ' :)" $(MAKE) docs \
		UV="uv run --no-sync" QUARTO="uv run --no-sync quarto" \
		QUARTO_PYTHON=$(CURDIR)/.venv-docs/bin/python

# Live preview with reload, at http://localhost:$(PORT).
docs-serve: docs-reference docs/node_modules/.package-lock.json
	$(QUARTO) preview docs --port $(PORT)

clean:
	rm -rf .venv-docs docs/_site docs/reference docs/objects.json docs/.quarto docs/node_modules .pytest_cache .ruff_cache
