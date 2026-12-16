# Figure and image credits

## Image folders

- [Branding](branding/) contains the project and institutional logos.
- [Dataset](dataset/) contains the synthetic flood example and examples of training image augmentation.
- [Evaluation](evaluation/) contains model comparison charts, validation curves, and inference benchmarks. The [evaluation guide](../../src/evaluation/README.md) explains how to regenerate the plots.
- [Interface](interface/) contains the Gradio screenshot.
- [Qualitative examples](qualitative/) contains validation mosaics, the external image and its predictions, and annotated rescue video frames.

## Sources

- [The synthetic flood example](dataset/synthetic-flood-example.jpg) was generated with Gemini 2.5 Flash Image for the project dataset.
- The evaluation charts and qualitative figures used in the main READMEs match chapters 3 and 4 of the undergraduate thesis. The [Tesla T4 latency chart](evaluation/gpu-inference-latency.png) and [COCO test comparison](evaluation/coco-vs-custom-yolo26m-test.png) accompany the [GPU latency report](../../models/comparisons/model-inference-times-gpu.json) and [GPU test report](../../models/comparisons/coco-vs-custom-yolo26m-common-test-gpu.json). [UFRN thesis record](https://repositorio.ufrn.br/items/a342e355-b662-4e1c-92dd-4b35ad4742d2) · [Thesis source figures](https://github.com/MariaCarolinass/deteccao-visual-em-desastres-tcc/tree/main/figuras)
- The validation mosaics use the same four images for RF-DETR Medium and YOLO26m at confidence 0.60. The Gradio screenshot shows a local YOLO26m run on a validation image at confidence 0.30. [Mosaic reports for RF-DETR](../../models/comparisons/qualitative-mosaic-gpu.json) and [YOLO26m](../../models/comparisons/qualitative-mosaic-yolo26m-gpu.json) · [Dataset attribution](../../dataset/SOURCES.md)
- The external image is outside the annotated dataset. Its path and SHA-256 are recorded in the [GPU inference report](../../models/comparisons/external-inference-gpu.json). The source photo appeared in the [Jornal Gazeta Regional flood-rescue article](https://gazetaregional.com.br/enchente-do-rs-o-resgate-de-animais-requer-calma-e-cuidado/).
- The two annotated rescue video stills use frames 240 and 336, indexed from zero, from the [Santa Catarina Military Fire Brigade video](https://www.youtube.com/shorts/6PuaEPbOhJU).

Reuse terms for third-party photos and footage are governed by their sources.
