# Model evaluation

`src/evaluation/` contains the reusable code for evaluating Urban Disaster Monitor models, reading saved results, and generating figures. The [notebook guide](../../notebooks/README.md) covers interactive workflows and environment setup.

## Package layout

- [`paths.py`](paths.py) resolves the repository root and shared input and output paths. Set `UDM_PROJECT_ROOT` to use artifacts from another checkout when running a module.
- [`results.py`](results.py) selects the epoch with the highest validation mAP@0.5 from the current Kaggle training logs and reads training durations from the run records.
- [`checkpoint_validation.py`](checkpoint_validation.py) evaluates the eight current YOLO checkpoints and stores per-class AP and checkpoint hashes.
- [`rfdetr_confusion.py`](rfdetr_confusion.py) produces the RF-DETR validation confusion matrices at confidence 0.25 and matching IoU 0.50.
- [`coco_comparison.py`](coco_comparison.py) evaluates the COCO-pretrained and custom YOLO26m checkpoints on the same images and five categories. Both models use the same scoring and postprocessing protocol. The evaluation combines civilians and rescuers into the `person` category.
- [`external_inference.py`](external_inference.py) measures inference latency and records detections for the external image and rescue video. The video benchmark uses `ffprobe` to read stream metadata.

### Figures

- [`plotting/style.py`](plotting/style.py) contains shared Matplotlib settings, palettes, number and axis formatting, and figure export helpers.
- [`plotting/comparison_figures.py`](plotting/comparison_figures.py) generates model comparison charts. It also provides the notebook functions for plotting global and per-class mAP and comparing YOLOv11 with YOLOv26.
- [`plotting/timing_figures.py`](plotting/timing_figures.py) plots YOLOv26 training durations and measured inference latencies. It checks the benchmark summary against the saved raw samples. The [Kaggle inference job](../../scripts/kaggle/README.md#evaluate-the-saved-models-on-kaggle) produces the latency, COCO comparison, mosaic and external inference reports.
- [`plotting/yolo_curves.py`](plotting/yolo_curves.py) and [`plotting/rfdetr_curves.py`](plotting/rfdetr_curves.py) plot validation mAP across the recorded epochs.
- [`plotting/detection_figures.py`](plotting/detection_figures.py) previews validation images, runs YOLO26m inference, and exports original and annotated mosaics, an external image example, and video frame examples.

## Regenerate charts from saved results

Set up the environment using the notebook guide, then run any of these commands from the repository root. These commands read the current CSV logs, run records, and evaluation JSON files.

```bash
PYTHONPATH=src .venv/bin/python -m evaluation.plotting.comparison_figures
PYTHONPATH=src .venv/bin/python -m evaluation.plotting.timing_figures
PYTHONPATH=src .venv/bin/python -m evaluation.plotting.yolo_curves
PYTHONPATH=src .venv/bin/python -m evaluation.plotting.rfdetr_curves
```

Figures are written to `notebooks/generated/figures/` by default. To export elsewhere, pass an output directory to the module's `generate()` function.

Pass `--device gpu` to `evaluation.plotting.timing_figures` to regenerate the thesis latency chart from the [Tesla T4 timings](../../models/comparisons/model-inference-times-gpu.json). The matching [external media report](../../models/comparisons/external-inference-gpu.json) and [COCO test report](../../models/comparisons/coco-vs-custom-yolo26m-common-test-gpu.json) also record the dataset or input fingerprints and checkpoint hashes. The earlier CPU reports remain available under their original filenames.

## Run an evaluation

Use the validation split during development. Use the test split once the checkpoints and protocol are fixed. The following command runs inference and writes `models/comparisons/coco-vs-custom-yolo26m-common-test.json`.

```bash
PYTHONPATH=src .venv/bin/python -m evaluation.coco_comparison --split test --batch 8
```

The shared five-class results measure person detection across both civilian and rescuer roles. The per-class checkpoint cache uses the project's six-class labels for its custom YOLO models. Use the shared protocol JSON for comparisons with the COCO-pretrained model.

[Kaggle run records](../../models/comparisons/kaggle-training-runs.json) link the ten training jobs, dataset fingerprint, and selected checkpoint hashes. Restore the RF-DETR checkpoint from its run to `notebooks/generated/weights/rfdetrnano.pth` or `rfdetrmedium.pth` to reproduce the local benchmarks.

The [detection examples notebook](../../notebooks/evaluation/qualitative/detection-examples.ipynb) provides a model-free preview before you run inference. The thesis mosaics compare the four original photos in GPU runs with [RF-DETR Medium](../../models/comparisons/qualitative-mosaic-gpu.json) and [YOLO26m](../../models/comparisons/qualitative-mosaic-yolo26m-gpu.json). Their reports record the selected inputs, confidence scores, checkpoint hashes, and matches to the reference annotations.
