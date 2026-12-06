# Recorded execution environment

The final local GeoGroupS2S run used:

- Python 3.11.15
- PyTorch 2.11.0+cu128
- CUDA runtime 12.8
- cuDNN 9.19.0.56
- Lightning 2.0.9
- one NVIDIA RTX 5080 GPU with 16,303 MiB reported memory
- Windows 11 and 31.2 GB system RAM

The currently observed display-driver version is 595.97. The exact
training-time driver version was not preserved, so it must not be inferred
from this record. cuDNN benchmarking was enabled and deterministic algorithms
were not forced.

`requirements.txt` records the principal Python packages. A compatible
CUDA-enabled PyTorch wheel must be installed using the instructions for the
reviewer's platform.
