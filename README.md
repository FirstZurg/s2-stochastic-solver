# s2-stochastic-solver

Norm-preserving Python solver for deterministic Bloch relaxation on $\mathbb{B}^3$ and Stratonovich stochastic spin dynamics on the unit sphere $S^2$ (NV-center magnetometry and perpendicular STT-MRAM switching).

## Requirements

- Python 3.9+
- `numpy`, `scipy`, `pytest`

## Usage

Run all analytical and device benchmarks:

```bash
python s2_stochastic_solver.py
```

Run the automated test suite:

```bash
pytest -v
```

## License

MIT License.
