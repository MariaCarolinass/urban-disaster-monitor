<div align="center">

<img src="static/images/branding/urban-disaster-monitor.png" alt="Project logo" width="600"/><br>

[![YOLOv26](https://img.shields.io/badge/YOLOv26-ultralytics-red)](https://docs.ultralytics.com/) [![RF--DETR](https://img.shields.io/badge/RF--DETR-Roboflow-6C47FF)](https://github.com/roboflow/rf-detr) [![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/MariaCarolinass/urban-disaster-monitor/blob/main/LICENSE.txt)

[Interactive demo](https://huggingface.co/spaces/carolinasoares/urban-disaster-monitor-v2) | [UFRN thesis](https://repositorio.ufrn.br/items/a342e355-b662-4e1c-92dd-4b35ad4742d2) | [Dataset](./dataset) | [Models](./models) | [Notebooks](./notebooks/README.md)

[Português](./README-pt.md) | English

</div>

# Urban Disaster Monitor

Code, data, results, and demo for Maria Carolina de Sousa Soares's undergraduate thesis at the Federal University of Rio Grande do Norte (UFRN, 2026), supervised by Prof. Helton Maia Peixoto. The study compares ten YOLO11, YOLO26, and RF-DETR variants for detecting civilians, rescuers, and animals in images of urban and rural floods.

**3,240 images** after training-set augmentation. **RF-DETR Medium** achieved the highest validation mAP@0.5 (**0.9501**), and **YOLO26n** had the lowest mean latency among the six models timed on the Tesla T4 (**10.52 ms per image**). [Metrics and protocol](#metrics-and-results)

<div align="center">

<img src="static/images/qualitative/external-image-detections.png" alt="YOLOv26m detections in an external flood image" width="720"/><br>
<sub>YOLOv26m predictions in a flood scene. Photo published by <a href="./static/images/README.md#sources">Jornal Gazeta Regional</a>.</sub>

</div><br>

## Folder Structure

```text
.
├── app/                     # Gradio interface
├── dataset/                 # Images, annotations and attribution
├── models/                  # Checkpoints, training logs and comparison results
│   └── comparisons/
├── notebooks/
│   ├── data-generation/
│   ├── training/
│   ├── evaluation/
│   │   ├── accuracy/
│   │   ├── performance/
│   │   └── qualitative/
│   └── video/
├── scripts/kaggle/          # Kaggle training and evaluation jobs
├── src/
│   └── evaluation/          # Reusable evaluation and plotting code
└── static/
    ├── images/
    │   ├── branding/
    │   ├── dataset/
    │   ├── evaluation/
    │   ├── interface/
    │   └── qualitative/
    └── video/
```

Use the [notebook guide](./notebooks/README.md) to set up the local environment, the [Kaggle guide](./scripts/kaggle/README.md) to run training and evaluation jobs, and the [evaluation guide](./src/evaluation/README.md) to reproduce the charts.

## Table of Contents

- [About the project](#about-the-project)
  - [Features](#features)
  - [Institutional context](#institutional-context)
- [Dataset](#dataset)
  - [Pre-processing and augmentations](#pre-processing-and-augmentations)
  - [Class composition](#class-composition)
  - [Why a custom dataset?](#why-a-custom-dataset)
  - [Data acquisition](#data-acquisition)
    - [Public images](#public-images)
    - [Synthetic images (Gemini 2.5 Flash Image)](#synthetic-images-gemini-25-flash-image)
- [Annotations and models](#annotations-and-models)
  - [Classes (Roboflow)](#classes-roboflow)
  - [Architectures](#architectures)
  - [Training pipeline](#training-pipeline)
  - [Training environment](#training-environment)
- [Metrics and results](#metrics-and-results)
  - [YOLOv11 and YOLOv26](#yolov11-and-yolov26)
  - [RF-DETR and YOLOv26m](#rf-detr-and-yolov26m)
  - [Custom YOLOv26m vs. COCO on the test split](#custom-yolov26m-vs-coco-on-the-test-split)
  - [Training and inference times](#training-and-inference-times)
  - [Detection examples and rescue video](#detection-examples-and-rescue-video)
- [Conclusions and limitations](#conclusions-and-limitations)
  - [Future work](#future-work)
- [Interactive Interface](#interactive-interface)
  - [Test online](#test-online)
  - [Controls and limits](#controls-and-limits)
  - [Technologies](#technologies)
  - [Run locally](#run-locally)
- [Team](#team)
- [Citation](#citation)
- [License](#license)
- [References](#references)

## About the project

**Urban Disaster Monitor** detects civilians, rescuers, dogs, cats, horses, and cattle in images and videos. The experiments focus on urban and rural flooding and evaluate variants of YOLOv11, YOLOv26, and RF-DETR.

### Features

- Detection and classification of **Civilians**, **Rescuers**, **Cows**, **Horses**, **Dogs** and **Cats**
- Bounding boxes, class labels, and confidence scores in the Gradio app
- Model metrics and comparisons in the evaluation notebooks
- Selection between YOLOv26 (Nano, Small, Medium and Large) and RF-DETR (Nano and Medium)

### Institutional context

The project started during the Computer Vision course taught by **Prof. Dr. [Helton Maia](https://heltonmaia.com/)** at **ECT/UFRN**. It was developed as a volunteer contribution to **Smart Metropolis** (IMD/UFRN) as part of **SPICI (Integrated Public Safety in Smart Cities)**.

<a href="https://smlab.imd.ufrn.br/"><img src="static/images/branding/smart-metropolis.png" alt="Smart Metropolis logo" width="150"/></a> <a href="https://smlab.imd.ufrn.br/spici/en/"><img src="static/images/branding/spici.png" alt="SPICI logo" width="100"/></a> <a href="https://imd.ufrn.br/"><img src="static/images/branding/imd-ufrn.webp" alt="IMD/UFRN logo" width="150"/></a> <a href="https://www.ect.ufrn.br/"><img src="static/images/branding/ect-ufrn.png" alt="ECT/UFRN logo" width="100"/></a>

## Dataset

The original dataset contains **1,071 real images** and **832 synthetic images** of urban and rural flooding. The 1,903 images were split into 1,337 for training, 383 for validation, and 183 for testing. Each training image received one augmented copy, bringing the training split to 2,674 images and the total to **3,240**. [Dataset on Kaggle](https://www.kaggle.com/datasets/mariacsoares/urban-disaster-object-detection-dataset/data)

### Pre-processing and augmentations

Preprocessing corrected orientation, resized images to 640 × 640 px, and adjusted contrast. Augmentation was applied only to training images, with one modified copy per original. The process used rotations of up to ±15°, horizontal and vertical shear of up to ±10°, grayscale conversion for 15% of images, saturation adjustments of up to ±25%, and noise on up to 0.89% of pixels.

<div align="center">
<img src="static/images/dataset/dataset-augmentations.png" alt="Examples of transformations applied to training images" width="760"/>
</div>

### Class composition

Counts refer to the dataset before augmentation.

| Class | Annotated objects | Images containing the class |
|--------|------------------|---------------------------|
| civilian | 3,150 | 1,060 |
| rescuer | 1,074 | 397 |
| dog | 531 | 373 |
| cat | 637 | 207 |
| horse | 811 | 279 |
| cow | 749 | 180 |

Object counts refer to bounding boxes. One image may contain several classes. The rescuer image selection prioritized bright orange or red uniforms, and the annotations relied on visible evidence of a rescue role. People without sufficient visual evidence were labeled `civilian`.

- **Annotation:** [Roboflow](https://universe.roboflow.com/ufrnprojects-xlut9/urban-disaster-monitor/)
- **Partitioning:** 82.5% train (2,674) / 11.8% validation (383) / 5.6% test (183)
- **Partitioned dataset:** [dataset](./dataset)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.en)
- **Image-source credits:** [Dataset sources and attribution](./dataset/SOURCES.md) (13 Roboflow Universe projects)

### Why a custom dataset?

COCO labels people as `person`. The project dataset distinguishes `civilian` and `rescuer` based on visible cues and includes flood scenes with partially submerged people and animals.

### Data acquisition

Before augmentation, training contained 762 real and 575 synthetic images, validation contained 211 real and 172 synthetic images, and testing contained 98 real and 85 synthetic images. Reported metrics combine both sources.

#### Public images

Real images came from public repositories and search results. Reuse terms vary by source.

- [Wikimedia Commons](https://commons.wikimedia.org/)
- [Flickr](https://www.flickr.com/)
- [Google Images](https://images.google.com)
- [Roboflow Universe](https://universe.roboflow.com/)

#### Synthetic images (Gemini 2.5 Flash Image)

**832 synthetic images** were generated with the [Gemini 2.5 Flash Image](https://developers.googleblog.com/introducing-gemini-2-5-flash-image/) model to reduce class imbalance and increase contextual variability, especially in animal classes. The prompts follow a documentary/photojournalistic style, with:

- **Authentic disaster scenarios:** flooded streets, inundated fields, submerged houses, animals in rescue or isolation situations.
- **Species diversity:** horses, cows, dogs and cats in different flood contexts.
- **Quality and resolution variation:** from low-resolution images to sharper photos, simulating real field records.
- **Visual details:** realistic proportions, visible expressions, full or partially submerged bodies, debris, overcast sky, natural lighting.
- **Varied situations:** animals alone, in groups, being rescued, trapped on rooftops, balconies, fences or floating objects.
- **Urban and rural environments:** streets, houses, pastures and farms affected by floods.

Each image was manually reviewed. The synthetic samples complement the real ones and expand the intra-class variability of *dog*, *cat*, *cow* and *horse*.

<div align="center">
<img src="static/images/dataset/synthetic-flood-example.jpg" alt="Synthetic flood example generated with Gemini" width="420"/><br>
<sub>Synthetic flood image generated with Gemini 2.5 Flash Image.</sub>
</div>

<details>
<summary>Example prompts</summary>

1. "Authentic documentary photo of a brown horse standing in a flooded street after heavy rain, realistic proportions, clear body visible, imperfect disaster photo"

2. "Documentary style photo of a white horse trapped in a pasture with floodwater, overcast sky, realistic proportions, authentic disaster scene"

3. "Low-resolution documentary photo of two wet cats stranded on a rooftop surrounded by floodwater, realistic proportions, visible faces, authentic urban flood event"

4. "Low quality documentary style photo of a stray dog on a small wooden raft during flood, rescue scene, realistic body intact"

5. "Documentary flood photo of cows standing in a partially submerged field, water up to their legs, cloudy sky, authentic proportions"

6. "Realistic low-resolution documentary photo of a cow isolated in floodwater reflecting sunset colors, authentic disaster photo"

</details>

[Synthetic image generation notebook](./notebooks/data-generation/generative-images-synthetic-gemini.ipynb)

## Annotations and models

Annotations were performed on the **Roboflow** platform. Both detector families are trained on the six classes below, with per-epoch validation. The separate YOLOv26m comparison uses the test split. Each experiment's artifacts — configuration, metrics and visualizations — are available in [`models/`](./models).

### Classes (Roboflow)

| Class | Description |
|--------|-----------|
| `civilian` | Person with insufficient visual evidence of a rescue role |
| `rescuer` | Person with visible evidence of a rescue role |
| `cat`, `dog` | Cats and dogs |
| `cow`, `horse` | Cattle and horses |

### Architectures

The project compares two complementary object-detection approaches:

- **YOLO11 and YOLO26** (Ultralytics), single-stage detectors. The study trained Nano, Small, Medium, and Large variants of both generations.
- **RF-DETR** (Roboflow), a Transformer-based detector. The study trained the Nano and Medium variants.

The Gradio app uses six checkpoints from the Kaggle training runs. It verifies the SHA-256 of local copies and downloads the recorded version from Kaggle when needed.

### Training pipeline

1. **Preparation:** export Roboflow annotations and organize the project's six classes.
2. Train the YOLOv11, YOLOv26, and RF-DETR variants with their respective configurations.
3. **Continuous validation:** per-epoch metrics, loss curves and *overfitting* analysis.
4. Compare validation metrics and qualitative examples. Use the test split for the five-class comparison with COCO.

### Training environment

All ten variants were trained for 50 epochs on one NVIDIA T4 per run in Kaggle, with seed 0, batch size 4, and a nominal effective batch of 16. Input resolutions were 640 px for YOLO, 384 px for RF-DETR Nano, and 576 px for RF-DETR Medium. [Training records](./models/comparisons/kaggle-training-runs.json)

This example starts YOLOv26 Nano training from the official pretrained weights.

```python
from ultralytics import YOLO

model = YOLO('yolo26n.pt')
model.train(
    data='dataset/data.yaml',
    epochs=50,
    imgsz=640,
    batch=4,
    nbs=16,
    seed=0,
    warmup_epochs=0,
    name='yolov26n'
)
```

[YOLOv26 training notebook](./notebooks/training/training-yolo-dataset.ipynb) · [RF-DETR training notebook](./notebooks/training/training-rfdetr-dataset.ipynb)

## Metrics and results

The main comparisons use the **six-class validation split**. Each validation table row uses the epoch with the highest mAP@0.5 in its training log. Latency measurements and later inference runs use checkpoints selected by validation mAP@0.5:0.95. The COCO comparison uses the test split and five classes. [Training-log and checkpoint epochs](./models/comparisons/checkpoint-epochs.json)

- [Saved model results](./models/comparisons/)
- [Evaluation package and reproduction commands](./src/evaluation/README.md)
- [Evaluation notebooks](./notebooks/README.md#workflow)

### YOLOv11 and YOLOv26

| Variant | YOLOv11 mAP@0.5 | YOLOv26 mAP@0.5 | YOLOv26 mAP@0.5:0.95 | YOLOv11 time | YOLOv26 time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 0.7800 | 0.8367 | 0.4848 | 39.6 min | 56.9 min |
| Small | 0.7763 | 0.8375 | 0.4733 | 43.0 min | 58.5 min |
| Medium | 0.6721 | 0.8134 | 0.4482 | 75.7 min | 85.7 min |
| Large | 0.5981 | 0.8280 | 0.4585 | 97.1 min | 104.1 min |

YOLOv26 recorded higher validation mAP@0.5 at each size. The highest YOLO mAP@0.5 was recorded by YOLOv26s.

<div align="center">
<img src="static/images/evaluation/yolo11-vs-yolo26-validation-map50.png" alt="Best validation mAP at IoU 0.5 by YOLOv11 and YOLOv26 variant" width="760"/>
</div>

[YOLO11 mAP@0.5 by variant](./static/images/evaluation/yolo11-validation-map50.png) · [YOLO26 mAP@0.5 by variant](./static/images/evaluation/yolo26-validation-map50.png) · [YOLO11 validation curves](./static/images/evaluation/yolo11-validation-curves.png) · [YOLO26 validation curves](./static/images/evaluation/yolo26-validation-curves.png)

The per-class charts come from the final evaluation of the `best.pt` checkpoints on the 383 validation images. [YOLO11 AP@0.5 by class](./static/images/evaluation/yolo11-validation-ap50-by-class.png)

<div align="center">
<img src="static/images/evaluation/yolo26-validation-ap50-by-class.png" alt="Validation AP at IoU 0.5 by class and YOLOv26 variant" width="850"/>
</div>

### RF-DETR and YOLOv26m

The RF-DETR logs contain validation metrics for all 50 epochs. Each row uses the epoch with the highest recorded mAP@0.5.

| Model | Epoch | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Nano | 3 | 0.9109 | 0.8371 | 0.9049 | 0.5464 |
| RF-DETR Medium | 3 | 0.9178 | 0.9041 | **0.9501** | **0.5937** |
| YOLOv26m | 50 | 0.8331 | 0.7325 | 0.8134 | 0.4482 |

RF-DETR Medium recorded the highest validation mAP@0.5 in the experiments. The two model families use different input resolutions and evaluation implementations, so these results describe the tested configurations. Within RF-DETR, the recorded F1 was 0.8713 for Nano and 0.9099 for Medium.

<div align="center">
<img src="static/images/evaluation/rfdetr-medium-vs-yolo26m-validation-map.png" alt="Validation mAP comparison between RF-DETR Medium and YOLOv26m" width="720"/>
</div>

[RF-DETR global metrics](./static/images/evaluation/rfdetr-validation-metrics.png) · [RF-DETR AP@0.5:0.95 by class](./static/images/evaluation/rfdetr-validation-ap-by-class.png) · [RF-DETR validation curves](./static/images/evaluation/rfdetr-validation-curves.png) · [Medium variants: precision and recall](./static/images/evaluation/rfdetr-medium-vs-yolo26m-validation-precision-recall.png)

### Custom YOLOv26m vs. COCO on the test split

Both checkpoints were evaluated on a Tesla T4 GPU on Kaggle using the same **183 images and 702 annotations**. The shared categories were `person`, `cat`, `dog`, `horse`, and `cow`. Civilians and rescuers were grouped into `person`. Both checkpoints used the same non-maximum suppression procedure. Micro precision and recall were measured at a confidence threshold of 0.25 and a matching IoU of 0.50.

| Metric | Custom YOLOv26m | COCO-pretrained YOLOv26m |
| --- | ---: | ---: |
| Micro precision | 0.7311 | **0.7648** |
| Micro recall | **0.7593** | 0.7179 |
| mAP@0.5 | **0.8145** | 0.7912 |
| mAP@0.5:0.95 | **0.4468** | 0.4129 |

<div align="center">
<img src="static/images/evaluation/coco-vs-custom-yolo26m-test.png" alt="Five-class test comparison of custom and COCO-pretrained YOLOv26m" width="820"/>
</div>

With the custom checkpoint, missed annotations fell from 198 to 169 and false positives rose from 155 to 196. The counts cover both people and animals. Overlap between the dataset splits may favor the custom checkpoint. [GPU test report](./models/comparisons/coco-vs-custom-yolo26m-common-test-gpu.json)

### Training and inference times

On the Tesla T4, training took **39.6–97.1 min** for YOLO11, **56.9–104.1 min** for YOLO26, and **112.6 min** and **198.7 min** for RF-DETR Nano and Medium, respectively.

The thesis benchmark timed 30 predictions per model (10 validation images, three repeats) after warmup, in FP32 with GPU synchronization. Latency includes preprocessing, model execution, and postprocessing.

| Model | Input (px) | Mean (ms/image) | P95 (ms/image) |
| --- | ---: | ---: | ---: |
| YOLO26n | 640 | **10.52** | **12.26** |
| YOLO26s | 640 | 14.85 | 16.38 |
| YOLO26m | 640 | 33.75 | 35.71 |
| YOLO26l | 640 | 43.30 | 44.68 |
| RF-DETR Nano | 384 | 20.17 | 22.14 |
| RF-DETR Medium | 576 | 38.19 | 48.80 |

<div align="center">
<img src="static/images/evaluation/gpu-inference-latency.png" alt="Mean Tesla T4 inference latency for six YOLO26 and RF-DETR variants" width="820"/>
</div>

[Thesis GPU timings](./models/comparisons/model-inference-times-gpu.json) · [Supplementary CPU–GPU comparison](./models/comparisons/cpu-vs-gpu-inference.json) · [YOLO26 training durations](./static/images/evaluation/yolo26-training-duration.png)

### Detection examples and rescue video

On the same four validation images, **RF-DETR Medium detected 13 of 13 objects**, and **YOLO26m detected 5 of 13** on the Tesla T4. The confidence threshold was 0.60. Each match required the correct class and an IoU of at least 0.50. The counts apply to the four selected scenes. [Original images](./static/images/qualitative/validation-image-mosaic.png) · [RF-DETR report](./models/comparisons/qualitative-mosaic-gpu.json) · [YOLO26m report](./models/comparisons/qualitative-mosaic-yolo26m-gpu.json)

<div align="center">
<img src="static/images/qualitative/validation-detection-mosaic.png" alt="Validation mosaic with RF-DETR Medium predictions" width="410"/>
<img src="static/images/qualitative/validation-detection-mosaic-yolo26m.png" alt="The same validation mosaic with YOLO26m predictions" width="410"/>
</div>

YOLO26m processed the external flood image and rescue video on the Tesla T4 with a confidence threshold of 0.25. It produced boxes in **326 of 384 frames** on the first pass. Prediction averaged **29.00 ms per frame** over three passes, with decoding, drawing, and encoding outside the timed interval. The external media lack reference annotations, so the detection analysis is qualitative.

<div align="center">
<img src="static/images/qualitative/rescue-video-frame-240.png" alt="Rescue boat in the flooded area with YOLOv26m detections" width="320"/>
<img src="static/images/qualitative/rescue-video-frame-336.png" alt="Rescue boat approaching the bank with YOLOv26m detections" width="320"/>
</div>

[Original external image](./static/images/qualitative/external-disaster.jpg) · [Image with predictions](./static/images/qualitative/external-image-detections.png) · [Source video from the Santa Catarina Military Fire Brigade](https://www.youtube.com/shorts/6PuaEPbOhJU) · [External GPU inference measurements](./models/comparisons/external-inference-gpu.json) · [Media credits](./static/images/README.md)

## Conclusions and limitations

Under the conditions studied, RF-DETR Medium led on validation mAP and YOLO26n on Tesla T4 latency. A review found visual copies in training of at least **14 of 183 test images** and **33 of 383 validation images**. This overlap, the inclusion of synthetic images in the evaluation, and a single training run per variant limit conclusions about performance in real floods. The distinction between civilians and rescuers relies on visual cues about their roles.

### Future work

- Deduplicate by visual content and source image before creating new splits.
- Add more real images and a wider range of rescuer uniforms, then evaluate real and synthetic images separately.
- Repeat training with different seeds and measure end-to-end video performance and memory use on the target devices.

## Interactive Interface

The interface was built with **Gradio** to allow testing the trained models without setting up a training environment. You can upload images or videos and view detections (civilians, rescuers and animals) with _bounding boxes_ and labels after processing.

### Test online

The application is available on **Hugging Face Spaces**. Visitors can try it without installing dependencies or signing in to Kaggle:

**👉 [Open Urban Disaster Monitor](https://huggingface.co/spaces/carolinasoares/urban-disaster-monitor-v2)**

<div align="center">
<img src="static/images/interface/gradio-image-inference.png" alt="App interface on Gradio" width="900"/>
</div>

*Local interface screenshot with YOLOv26m and a confidence threshold of 0.30.*

### Controls and limits

- **Family and model:** choose YOLOv26 (n, s, m or l) or RF-DETR (Nano or Medium)
- Accepts JPEG, PNG, or WebP images up to 10 MiB and 12 megapixels.
- Accepts videos up to 50 MiB, 60 seconds, 1280×720 px (or 720×1280 px), 60 FPS, and 1,800 frames. By default, the app processes every frame. If you sample every second or third frame, skipped frames stay in the video without annotations.
- Adjust the confidence threshold to filter detections.
- View bounding boxes and labels and download the processed image or video.

### Technologies

[Python](https://www.python.org/) · [Gradio](https://gradio.app/) · [Ultralytics YOLO](https://docs.ultralytics.com) · [RF-DETR](https://github.com/roboflow/rf-detr) · [PyTorch](https://pytorch.org/) · [OpenCV](https://opencv.org/) · [NumPy](https://numpy.org/)

### Run locally

The app was verified with Python 3.12. An internet connection is needed to download the model weights on first use.

```bash
git clone https://github.com/MariaCarolinass/urban-disaster-monitor.git
cd urban-disaster-monitor
```

On Linux or macOS, create and activate the virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use these commands.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

From the repository root, install the app dependencies and launch the interface. Open the local URL shown in the terminal.

```bash
python -m pip install -r app/requirements.txt
python app/app.py
```

The checkout includes the four YOLOv26 weights used by the app. To run RF-DETR locally, use a verified local copy of the checkpoint or authenticate with a Kaggle account that can access the private training notebooks. Both families are available in the hosted demo. See the [app guide](./app/README.md#kaggle-checkpoints) for checkpoint locations and deployment settings.

To run experiments, install the additional dependencies in the [notebook guide](./notebooks/README.md#local-setup).

## Team

| [![](https://github.com/jagaldino.png?size=80)](https://github.com/jagaldino) | [![](https://github.com/MariaCarolinass.png?size=80)](https://github.com/MariaCarolinass) |
| :---------------------------------------------------------------------------: | :-----------------------------------------------------------------------------: |
|                           **João Galdino**                           |                             **Carolina Soares**                | 

## Citation

SOARES, Maria Carolina de Sousa. **Detecção de civis, socorristas e animais em imagens de desastres utilizando visão computacional**. Undergraduate thesis in Science and Technology, Federal University of Rio Grande do Norte, Natal, 2026. [Institutional repository record](https://repositorio.ufrn.br/items/a342e355-b662-4e1c-92dd-4b35ad4742d2)

The LaTeX files, figures, and build instructions are available in the [thesis source repository](https://github.com/MariaCarolinass/deteccao-visual-em-desastres-tcc).

For the software citation, see [CITATION.cff](./CITATION.cff).

## License

- The project code uses the [MIT License](./LICENSE.txt).
- The published dataset is marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset attribution](./dataset/SOURCES.md) and [demo media credits](./static/images/README.md).

## References

### Models and evaluation

- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640). CVPR, 779–788.
- Carion, N., et al. (2020). [End-to-End Object Detection with Transformers](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php). ECCV, 213–229.
- Ultralytics. (2024). [YOLO11 release in Ultralytics v8.3.0](https://github.com/ultralytics/ultralytics/releases/tag/v8.3.0).
- Jocher, G., et al. (2026). [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://arxiv.org/abs/2606.03748). arXiv:2606.03748.
- Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). [RF-DETR: Neural Architecture Search for Real-Time Detection Transformers](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5bed8703db85ab27dc32f6a42f8fbdb6-Abstract-Conference.html). ICLR.
- Padilla, R., Passos, W. L., Dias, T. L. B., Netto, S. L., & da Silva, E. A. B. (2021). [A Comparative Analysis of Object Detection Metrics with a Companion Open-Source Toolkit](https://www.mdpi.com/2079-9292/10/3/279). *Electronics*, 10(3), 279.

### Datasets and tools

- Lin, T.-Y., et al. (2014). [Microsoft COCO: Common Objects in Context](https://link.springer.com/chapter/10.1007/978-3-319-10602-1_48). ECCV, 740–755.
- Rahnemoonfar, M., et al. (2021). [FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding](https://arxiv.org/abs/2012.02951). *IEEE Access*, 9, 89644–89654.
- Torralba, A., & Efros, A. A. (2011). [Unbiased Look at Dataset Bias](https://people.csail.mit.edu/torralba/research/bias/). CVPR, 1521–1528.
- UFRNProjects. [Urban Disaster Monitor dataset on Roboflow Universe](https://universe.roboflow.com/ufrnprojects-xlut9/urban-disaster-monitor).
- Google. (2025). [Gemini 2.5 Flash Image announcement](https://developers.googleblog.com/introducing-gemini-2-5-flash-image/).

### Related work on flooding and disaster response

- Prabhu, B. V. B., Lakshmi, R., Ankitha, R., Prateeksha, M. S., & Priya, N. C. (2022). [RescueNet: YOLO-based object detection model for detection and counting of flood survivors](https://doi.org/10.1007/s40808-022-01414-6). *Modeling Earth Systems and Environment*, 8(4), 4509–4516.
- Pattankudi, M. S. Z., et al. (2025). [Human Detection in Disaster Scenarios for Enhanced Emergency Response Using YOLO11](https://www.scitepress.org/PublishedPapers/2025/136010/). INCOFT, 2, 739–746.
- Vibhuti, S. S., et al. (2025). [YOLO11: Flood Victim Detection and Rescue Alert System](https://www.scitepress.org/PublishedPapers/2025/136030/). INCOFT, 2, 804–811.
- Sai, D. H., et al. (2025). [Enhancing Emergency Response with Real-Time Video Analytics for Natural Disaster Management](https://ieeexplore.ieee.org/abstract/document/11018905). STCR.
