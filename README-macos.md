# macOS setup

The upstream `environment.yml` is a Linux/CUDA environment. This Apple Silicon Mac uses the separate `requirements-macos.txt` file and PyTorch's macOS build. The `3_run_segmentation.py` inference entry point now selects Apple MPS when available and falls back to CPU. CUDA retains its existing single- and multi-GPU paths.

The local environment uses Python 3.9.6. The requirements retain NumPy 1.23 because several upstream scripts still call removed aliases such as `np.float` and `np.int`.

Create or update the local environment with:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-macos.txt
```

Check the core imports and available accelerator with:

```sh
.venv/bin/python -c 'import torch, monai, networks; print("torch", torch.__version__); print("MONAI", monai.__version__); print("MPS", torch.backends.mps.is_available())'
```

Inference requires a configured dataset and a matching trained checkpoint, supplied separately. The included training recipes target Linux with NVIDIA CUDA. On Apple Silicon, inference selects MPS when available and falls back to CPU.

## CWap compatibility

This fork includes inference fixes used by CWap for Apple Silicon and CPU execution, checkpoint loading, embryo names containing underscores, and reusable contact-mask caching. Capp supplies the input data and checkpoint paths when it runs CTransformer. Deployment-specific dependencies should be installed for the target platform.
