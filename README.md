# HDF5 Reader Project

Minimal Python project to inspect HDF5 files and print groups/datasets with shape and dtype.

## Prerequisites

- Python 3.10+

## Setup

1. Create a virtual environment.
2. Install dependencies from `requirements.txt`.

## Usage

Run the CLI with a path to an HDF5 file:

```powershell
python -m src.h5_reader.cli path\to\file.h5
```

Expected output includes:

- Group paths
- Dataset paths
- Dataset shape
- Dataset dtype
