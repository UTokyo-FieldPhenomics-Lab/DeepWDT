# Changelog

## v1.0.0

### Added
- Pretrained YOWOv2 nano and tiny checkpoints (32-frame clips, trained on the Bengaluru dataset), released as GitHub Release assets with SHA-256 checksums.
- Ready-to-use configurations for these checkpoints in `src/config/pretrained/`.
- `requirements.txt` (referenced in the README but previously missing).
- `CITATION.cff`, citation section in the README, dataset table, annotation format and known issues.
- `src/dataset/unpack.py` now accepts the single `annotations.txt` distributed with the datasets and writes `train.csv` / `val.csv` / `test.csv` itself; `--check` option for annotated preview videos.

### Fixed
- `src/config/infer.yaml` and `infer_big_model.yaml` failed to load (`duration_measurement_method` renamed to `track_duration_measurement_method`).
- `src/config/map.yaml` was missing the required `duration_threshold`.
- Checkpoints failed to load with PyTorch >= 2.6 (`weights_only=True` by default). Checkpoints are now saved with a plain-dict configuration, and older checkpoints are still loaded.
- `src/infer.py` ran the model in training mode (batch-norm batch statistics); it now uses evaluation mode.
- Frames were extracted starting at 00001.jpg while labels start at frame 0, shifting labels by one frame. Frames are now 0-based, and the data loader handles datasets unpacked with either numbering.
- Tracking failed with pandas >= 3.0 (`KeyError: 'run_id'`, `groupby().apply()` drops the grouping column), which broke evaluation and inference.
- Training with `mlflow: false` failed (`'NoOpMLflow' object has no attribute 'log_metric'`).
- The evaluation run at the end of each training epoch failed (`track_duration_measurement_method` is not an evaluation setting).
- Evaluation failed at the very end when plotly image export (kaleido) was unavailable; graphs are now saved as html in that case.
- Wrong command-line option and configuration file names in the README.

### Verified
- Released checkpoints on the Bengaluru test split (31 clips), on CPU with the v1.0.0 code:
  nano K32: detected runs 100 %, precision 0.94, recall 1.00, angle RMSE 0.31 rad, duration RMSE 3.23 frames;
  tiny K32: detected runs 100 %, precision 0.91, recall 1.00, angle RMSE 0.19 rad, duration RMSE 2.15 frames.

### Removed
- `unziup.py` (unrelated TIFF extraction utility) and `src/config/perso/` (personal configurations with local paths).
