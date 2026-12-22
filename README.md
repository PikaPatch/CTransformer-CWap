# CTransformer-CWap

This repository contains the CTransformer code used by the CWap web server. CWap's Capp backend calls it to segment uploaded embryo images and produce cell segmentation results for downstream analysis.

This fork includes changes needed by CWap. It is a backend component and does not include the CWap website or server setup. Model checkpoints and user data are stored separately and are not included here.

## Runtime support

The CWap inference path in `3_run_segmentation.py` uses Apple MPS when it is available and falls back to the CPU. Linux and NVIDIA CUDA inference are also supported. The training workflows remain oriented toward Linux and CUDA.

For Apple Silicon setup, see [`README-macos.md`](./README-macos.md) and use `requirements-macos.txt`.

## Upstream project

The original project is maintained at [chiellini/CTransformer](https://github.com/chiellini/CTransformer). The CTransformer data and software package is described at [Figshare](https://doi.org/10.6084/m9.figshare.27085657).
