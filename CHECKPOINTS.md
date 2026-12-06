# Checkpoint manifest

Trained weights are not bundled in this representative review archive because
the final GeoGroupS2S checkpoint alone is 530,423,427 bytes before ZIP
compression.

Final main-table GeoGroupS2S artifact:

- configuration:
  `configs/geogroups2s_slowclimate.yaml`
- logical checkpoint name:
  `GeoGroupS2S_SlowClimate/epoch=2-step=3453.ckpt`
- file size: 530,423,427 bytes
- SHA-256:
  `2DF8FBB144B3F28FC7F6C9A9B7D7C6399068ACAD32E9241B51BAC160766C2A77`
- train seed: 42 (the default in `train.py`)
- completed checkpoint epoch: 2 (three zero-indexed epochs)

The review configuration retains the numerical settings and configured
maximum of 12 epochs; only package paths and the architecture alias were
standardized. The reported artifact
was selected after three completed epochs; therefore, continuing the same run
to the configured maximum is not claimed to reproduce the submitted numbers.

The two local baselines in the result CSV were trained with their own configs:

- `configs/cirt_baseline.yaml`
- `configs/stella_s2s_baseline.yaml`

They do not use the SlowClimate 81-channel input construction. The result CSV
only aligns their test dates, target grid, variables, windows, and metric
implementation.
