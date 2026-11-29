set shell := ["bash", "-uc"]

default:
  @just --list

finops-matrix QUANT="fp8":
  python3 finops/cost-per-token-calculator.py --compare-all --include-next-gen --quant {{QUANT}}

lint:
  uv run --no-project --with pyyaml --with ruff ruff check .

test:
  uv run --no-project --with pytest pytest -v tests/
