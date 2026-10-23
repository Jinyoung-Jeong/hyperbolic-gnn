# Reported experiment environment

The reported training and evaluation runs used Python 3.11.15, NumPy 2.4.2,
PyTorch 2.10.0+cu128, and CUDA 12.8. GPU runs were executed on NVIDIA RTX PRO
6000 Blackwell Max-Q and NVIDIA RTX A6000 devices. The code also supports CPU
execution for smoke tests and evaluation.

The exact CUDA-enabled PyTorch installation command depends on the target
machine. Install the appropriate PyTorch wheel first, then install this package.
