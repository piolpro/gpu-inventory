# gpu-inventory

Inventory local GPUs, CUDA capability, memory, drivers and framework visibility for AI workloads.

![CI](https://github.com/piolpro/gpu-inventory/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

`gpu-inventory` produces a concise machine-readable report of what local AI frameworks can actually see. It combines `nvidia-smi` data with PyTorch visibility when installed and clearly separates missing hardware, missing drivers and missing framework bindings.

## Features

- Parses `nvidia-smi` CSV output
- Reports GPU model, memory, driver and CUDA version
- Checks PyTorch CUDA visibility without requiring PyTorch
- Classifies VRAM suitability tiers for local LLMs
- JSON output suitable for benchmark metadata

## Install

```bash
pip install .
```

For development, clone the repository and run it directly:

```bash
python -m pip install -e .
```

## Quick start

```bash
gpu-inventory report --json gpu-report.json
gpu-inventory report
```

## Test

```bash
python -m unittest discover -s tests -v
```

The core library uses only the Python standard library unless explicitly documented otherwise.

## License

MIT. See [LICENSE](LICENSE).
