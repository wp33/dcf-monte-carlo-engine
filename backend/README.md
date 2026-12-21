# dcf-engine

The Python package behind the DCF Monte Carlo engine. `dcf_engine.core` is pure
math: it has no network, database or web dependencies.

```bash
uv sync                          # create the environment
uv run pytest --cov              # tests with coverage
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run python -m benchmarks.simulation
```
