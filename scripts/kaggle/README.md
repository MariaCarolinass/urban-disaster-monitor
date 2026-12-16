# Training on Kaggle

Each job trains one variant on one NVIDIA T4 and writes its artifacts to the Kaggle run output. Use the same dataset source and local export for every run you intend to compare.

## Prepare a pilot

From the repository root, set `--owner` to your Kaggle username and use `--job` to select one model. `--model` is an alias. These commands build local bundles and print the submission, status, and download commands. Python 3 is enough for this step.

```bash
rtk python3 scripts/kaggle/prepare.py --owner YOUR_USERNAME --job rfdetr-nano --epochs 2
rtk python3 scripts/kaggle/prepare.py --owner YOUR_USERNAME --job rfdetr-medium --epochs 2
```

By default the bundle expects [the project's public Kaggle dataset](https://www.kaggle.com/datasets/mariacsoares/urban-disaster-object-detection-dataset) and fingerprints the local `dataset/` export. The job checks the mounted YAML, images, and labels against that fingerprint before installing dependencies or training. For the revised partition, attach its Kaggle dataset with `--dataset owner/slug` and point `--local-dataset` at the exact same YOLO export. Keep any negative-image label files as empty `.txt` files.

## Submit and collect outputs

In the project environment, install the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md) and authenticate in the browser. The account needs access to the T4 accelerator and available GPU quota.

```bash
rtk .venv/bin/python -m pip install --upgrade kaggle
rtk .venv/bin/kaggle auth login
rtk .venv/bin/python scripts/kaggle/prepare.py --owner YOUR_USERNAME --job rfdetr-nano --epochs 2 --submit
```

Add `--submit` to start the selected job on Kaggle. Run the printed `kaggle kernels status` and `kaggle kernels output` commands to monitor it and download its results. Check GPU memory and run time for both RF-DETR pilots before committing to the full runs. If either model needs a smaller batch, use `--batch 2` on both pilots before choosing the batch for the full comparison.

After the pilots, submit runs with `--epochs 50` and an explicit `--seed`. Supported models are `yolo11n/s/m/l`, `yolo26n/s/m/l`, `rfdetr-nano`, and `rfdetr-medium`. Submit each variant as a separate job to fit the weekly quota and the session time limit. Repeating the same configuration under the same owner creates another version of that private job.

When GPU session slots are limited, `--jobs yolo26l yolo26n` schedules both variants in one session, in the given order. They share the session time limit and use separate processes and output directories. The root `batch.json` records both exit codes. Check each variant's `run.json` to verify completion.

## Protocol and artifacts

The initial protocol uses seed 0, batch size 4, nominal effective batch size 16, and mixed precision. Each variant starts from its library's pretrained weights and uses its native input size and augmentation pipeline. Validation runs every epoch and the libraries select their checkpoints by validation mAP@0.5:0.95. The test images are verified against the supplied fingerprint but kept outside the staged training data.

Download `run.json`, the native CSV and training configuration, and the selected weights. The run record includes the dataset and source fingerprints, package and hardware versions, training parameters, elapsed training time, and checkpoint hash. The libraries also emit periodic checkpoints during the job. Kaggle output availability after an interrupted run depends on what the platform persisted.

Use a separate common evaluation for the final cross-family comparison. The native logs describe the training runs, and their evaluation implementations differ.

## Evaluate the saved models on Kaggle

The inference benchmark uses CPU in a private Kaggle job. It mounts the training outputs, verifies the dataset and checkpoint hashes, and runs the six-model latency benchmark, the five-class COCO comparison, the validation mosaic and the external image and video examples.

```bash
rtk python3 scripts/kaggle/prepare_evaluation.py --owner YOUR_USERNAME --output /tmp/udm-inference
rtk .venv/bin/kaggle kernels push -p /tmp/udm-inference -t 3600
rtk .venv/bin/kaggle kernels status YOUR_USERNAME/udm-inference-on-cpu
rtk .venv/bin/kaggle kernels output YOUR_USERNAME/udm-inference-on-cpu \
  --file-pattern '^(models/comparisons|figures)/' --page-size 200 -p /tmp/udm-inference-output
```

The job records the CPU, thread count, package versions, individual timings and dataset snapshot. Check for `kaggle-inference-run.json` with status `completed` before importing reports or figures.

## Compare CPU and GPU inference on Kaggle

The CPU inference measurements are recorded in `models/comparisons/model-inference-times.json` and `models/comparisons/external-inference.json`. Training durations come from the Tesla T4 runs in `models/comparisons/kaggle-training-runs.json`.

The GPU job uses the same six checkpoints, ten validation images, per-model input sizes and confidence of 0.25. It warms up each model with three calls and collects 30 FP32 predictions per model on one visible Tesla T4. It also times the external image and three passes through the full rescue video. The timed interval includes preprocessing, prediction and postprocessing, with CUDA synchronized at both boundaries. Media decoding, warmup and drawing are outside the measurement.

Build the bundle locally, then submit whenever you want the GPU run to start.

```bash
rtk proxy python3 scripts/kaggle/prepare_evaluation.py --owner YOUR_USERNAME --device gpu \
  --output notebooks/generated/kaggle/inference-gpu
rtk proxy .venv/bin/kaggle kernels push -p notebooks/generated/kaggle/inference-gpu \
  --accelerator NvidiaTeslaT4 --timeout 3600
```

The bundle embeds the recorded CPU reference. The job verifies the six checkpoint hashes, the ten benchmark image hashes and the two external media files. It writes separate GPU reports and a comparison containing CPU and GPU mean, median and P95.

```bash
rtk proxy .venv/bin/kaggle kernels status YOUR_USERNAME/udm-inference-on-gpu
rtk proxy .venv/bin/kaggle kernels output YOUR_USERNAME/udm-inference-on-gpu \
  --file-pattern '^models/comparisons/' --page-size 200 -p notebooks/generated/kaggle/inference-gpu-output
```

Use `kaggle-inference-gpu-run.json` to check that the run completed. The other outputs are `model-inference-times-gpu.json`, `external-inference-gpu.json`, and `cpu-vs-gpu-inference.json`. The comparison records both environments because preprocessing and postprocessing still contribute to the measured time.

## Run the COCO comparison and validation mosaic on GPU

This separate job repeats the five-class YOLO26m comparison on the same 183 test images and generates a mosaic for each detector from the same four original validation images. Both mosaics use a confidence threshold of 0.60. The input sizes are 640 pixels for YOLO26m and 576 pixels for RF-DETR Medium. It uses one visible Tesla T4 in FP32 and checks the inputs and checkpoints against the saved evaluation.

```bash
rtk proxy python3 scripts/kaggle/prepare_evaluation.py --owner YOUR_USERNAME --device gpu \
  --suite quality --output notebooks/generated/kaggle/quality-gpu
rtk proxy .venv/bin/kaggle kernels push -p notebooks/generated/kaggle/quality-gpu \
  --accelerator NvidiaTeslaT4 --timeout 1800
```

Check `kaggle-quality-gpu-run.json` for completion. The outputs include `coco-vs-custom-yolo26m-common-test-gpu.json`, the detection reports `qualitative-mosaic-gpu.json` (RF-DETR Medium) and `qualitative-mosaic-yolo26m-gpu.json`, and the annotated figures `mosaico_anotacoes-rfdetrmedium-gpu.png` and `mosaico_anotacoes-yolo26m-gpu.png`.
