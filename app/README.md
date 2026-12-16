---
title: urban_disaster_monitor
app_file: app.py
sdk: gradio
sdk_version: 6.30.0
python_version: "3.12"
---

## Code layout

- `app.py`: Gradio interface and Space entry point.
- `disaster_vision/config.py`: paths, colors, and media limits.
- `disaster_vision/kaggle_checkpoints.json`: versioned Kaggle outputs and SHA-256 hashes for the six Gradio models.
- `disaster_vision/models.py`: checkpoint verification, Kaggle downloads, and bounded instance caches.
- `disaster_vision/drawing.py`: shared RGB bounding boxes and labels.
- `disaster_vision/validation.py`: uploaded image and file validation.
- `disaster_vision/inference.py`: image and video inference callbacks.
- `disaster_vision/examples.py`: on-demand example video downloads.

Run locally from this directory with `python app.py` after installing `requirements.txt`.

## Kaggle checkpoints

The app first checks for local copies of the Kaggle checkpoints at `models/<variant>/weights/best.pt` for YOLOv26 and `notebooks/generated/weights/rfdetr<nano|medium>.pth` for RF-DETR, relative to the project root. It verifies each file against its recorded SHA-256. If needed, the app downloads the selected checkpoint on first use and caches it in `app/models/` (`models/` at the root of the Space).

For local downloads, run `kaggle auth login` with an account that can access the private training notebooks. A copy of each YOLOv26 checkpoint is included in the GitHub repository. See the [Kaggle CLI authentication guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md).

## Deployment

The GitHub Actions workflow syncs the `app/` directory to the public Hugging Face Space when changes to the app reach `main`. It uses the `HF_TOKEN` secret configured in GitHub Actions. [Deployment workflow](https://github.com/MariaCarolinass/urban-disaster-monitor/blob/main/.github/workflows/update_space.yml)

Set `KAGGLE_API_TOKEN` under **Settings → Variables and secrets** in the Space, using an account with access to the private training notebooks. If Kaggle access fails, the app can retrieve the four YOLOv26 checkpoints from their versioned GitHub copies and verify the same SHA-256 hashes. The hosted RF-DETR variants require access to Kaggle. Visitors can run inference without a Kaggle account.
