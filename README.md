# GeoGroupS2S

Source code for subseasonal forecasting with a shared geographic representation and grouped forecast corrections.

## Setup and data

Create a Python 3.11 environment with a CUDA-compatible PyTorch build and install the remaining dependencies.

```sh
pip install -r requirements.txt
```

[DATA.md](DATA.md) describes the public ERA5 input, preprocessing commands, and dataset layout. [ENVIRONMENT.md](ENVIRONMENT.md) records the software environment. The repository provides the preprocessing code. The processed ERA5 arrays and trained model weights are separate artifacts.

## Forecasting code

The original SlowClimate configuration and the local CirT and STELLA-S2S comparison implementations are available under [configs](configs) and [geogroups2s/models](geogroups2s/models).

```sh
python train.py --config_filepath configs/geogroups2s_slowclimate.yaml
```

[CHECKPOINTS.md](CHECKPOINTS.md) records the archived checkpoint identity and comparison settings for this configuration.

The [temperature-calibration](temperature-calibration) directory contains the later model snapshot and six configuration files for the Restricted and BothStatic temperature-calibration experiments. The files preserve the two routing settings and seeds 42, 2026, and 2027. Set the data paths relative to the directory from which you run the code. The archived runs used checkpoint initialization and a separate training and resumption pipeline. The snapshots and configurations document the model and settings for those runs.

See [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt) for the upstream CirT license.
