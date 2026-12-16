<div align="center">

<img src="static/images/branding/urban-disaster-monitor.png" alt="Logotipo do projeto" width="600"/><br>

[![YOLOv26](https://img.shields.io/badge/YOLOv26-ultralytics-red)](https://docs.ultralytics.com/) [![RF--DETR](https://img.shields.io/badge/RF--DETR-Roboflow-6C47FF)](https://github.com/roboflow/rf-detr) [![License](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/MariaCarolinass/urban-disaster-monitor/blob/main/LICENSE.txt)

[Demonstração interativa](https://huggingface.co/spaces/carolinasoares/urban-disaster-monitor-v2) | [TCC na UFRN](https://repositorio.ufrn.br/items/a342e355-b662-4e1c-92dd-4b35ad4742d2) | [Dataset](./dataset) | [Modelos](./models) | [Notebooks](./notebooks/README.md)

Português | [English](./README.md)

</div>

# Urban Disaster Monitor

Código, dados, resultados e demonstração do TCC de Maria Carolina de Sousa Soares na UFRN (2026), orientado pelo Prof. Dr. Helton Maia Peixoto. O estudo compara dez variantes de YOLO11, YOLO26 e RF-DETR para detectar civis, socorristas e animais em imagens de inundações urbanas e rurais.

**3.240 imagens** após aumento de dados no treino. O **RF-DETR Medium** obteve o maior mAP@0.5 de validação (**0,9501**), e o **YOLO26n** teve a menor latência média entre os seis modelos cronometrados na Tesla T4 (**10,52 ms por imagem**). [Métricas e protocolo](#métricas-e-resultados)

<div align="center">

<img src="static/images/qualitative/external-image-detections.png" alt="Detecções do YOLOv26m em uma imagem externa de inundação" width="720"/><br>
<sub>Predições do YOLOv26m em uma inundação. Foto publicada pelo <a href="./static/images/README.md#sources">Jornal Gazeta Regional</a>.</sub>

</div><br>

## Estrutura de Pastas

```text
.
├── app/                     # Interface Gradio
├── dataset/                 # Imagens, anotações e créditos
├── models/                  # Pesos, históricos e resultados de comparação
│   └── comparisons/
├── notebooks/
│   ├── data-generation/
│   ├── training/
│   ├── evaluation/
│   │   ├── accuracy/
│   │   ├── performance/
│   │   └── qualitative/
│   └── video/
├── scripts/kaggle/          # Treinamento e avaliação no Kaggle
├── src/
│   └── evaluation/          # Código de avaliação e geração de gráficos
└── static/
    ├── images/
    │   ├── branding/
    │   ├── dataset/
    │   ├── evaluation/
    │   ├── interface/
    │   └── qualitative/
    └── video/
```

Consulte o [guia dos notebooks](./notebooks/README.md) para configurar o ambiente local, o [guia do Kaggle](./scripts/kaggle/README.md) para executar os treinamentos e avaliações e o [guia de avaliação](./src/evaluation/README.md) para reproduzir os gráficos.

## Sumário

- [Sobre o projeto](#sobre-o-projeto)
  - [Funcionalidades](#funcionalidades)
  - [Contexto institucional](#contexto-institucional)
- [Dataset](#dataset)
  - [Pré-processamento e aumento de dados](#pré-processamento-e-aumento-de-dados)
  - [Composição por classe](#composição-por-classe)
  - [Por que dataset customizado?](#por-que-dataset-customizado)
  - [Aquisição de dados](#aquisição-de-dados)
    - [Imagens públicas](#imagens-públicas)
    - [Imagens sintéticas (Gemini 2.5 Flash Image)](#imagens-sintéticas-gemini-25-flash-image)
- [Anotações e modelos](#anotações-e-modelos)
  - [Classes (Roboflow)](#classes-roboflow)
  - [Arquiteturas](#arquiteturas)
  - [Fluxo de treinamento](#fluxo-de-treinamento)
  - [Ambiente de treinamento](#ambiente-de-treinamento)
- [Métricas e resultados](#métricas-e-resultados)
  - [YOLOv11 e YOLOv26](#yolov11-e-yolov26)
  - [RF-DETR e YOLOv26m](#rf-detr-e-yolov26m)
  - [YOLOv26m customizado vs. COCO no conjunto de teste](#yolov26m-customizado-vs-coco-no-conjunto-de-teste)
  - [Tempos de treinamento e inferência](#tempos-de-treinamento-e-inferência)
  - [Exemplos de detecção e vídeo de resgate](#exemplos-de-detecção-e-vídeo-de-resgate)
- [Conclusões e limitações](#conclusões-e-limitações)
  - [Trabalhos futuros](#trabalhos-futuros)
- [Interface Interativa](#interface-interativa)
  - [Testar online](#testar-online)
  - [Controles e limites](#controles-e-limites)
  - [Tecnologias](#tecnologias)
  - [Executar localmente](#executar-localmente)
- [Equipe](#equipe)
- [Como citar](#como-citar)
- [Licença](#licença)
- [Referências Bibliográficas](#referências-bibliográficas)

## Sobre o projeto

**Urban Disaster Monitor** detecta civis, socorristas, cães, gatos, cavalos e bovinos em imagens e vídeos. Os experimentos se concentram em inundações urbanas e rurais e avaliam variantes do YOLOv11, YOLOv26 e RF-DETR.

### Funcionalidades

- Detecção e classificação de **Civis**, **Socorristas**, **Vacas**, **Cavalos**, **Cachorros** e **Gatos**
- Visualização de caixas delimitadoras, rótulos e valores de confiança no app
- Consulta de métricas e comparação de modelos nos notebooks de avaliação
- Seleção entre YOLOv26 (Nano, Small, Medium e Large) e RF-DETR (Nano e Medium)

### Contexto institucional

O projeto teve início durante a disciplina de Visão Computacional ministrada pelo **Prof. Dr. [Helton Maia](https://heltonmaia.com/)** na **ECT/UFRN**. Foi desenvolvido como contribuição voluntária ao **Smart Metropolis** (IMD/UFRN) no âmbito do **Projeto SPICI (Segurança Pública Integrada em Cidades Inteligentes)**.

<a href="https://smlab.imd.ufrn.br/"><img src="static/images/branding/smart-metropolis.png" alt="Logo Smart Metropolis" width="150"/></a> <a href="https://smlab.imd.ufrn.br/spici/"><img src="static/images/branding/spici.png" alt="Logo SPICI" width="100"/></a> <a href="https://imd.ufrn.br/"><img src="static/images/branding/imd-ufrn.webp" alt="Logo IMD/UFRN" width="150"/></a> <a href="https://www.ect.ufrn.br/"><img src="static/images/branding/ect-ufrn.png" alt="Logo ECT/UFRN" width="100"/></a>

## Dataset

O conjunto original reúne **1.071 imagens reais** e **832 sintéticas** de inundações urbanas e rurais. As 1.903 imagens foram divididas em 1.337 para treino, 383 para validação e 183 para teste. Cada imagem de treino ganhou uma versão modificada, chegando a 2.674 imagens de treino e **3.240 no total**. [Dataset no Kaggle](https://www.kaggle.com/datasets/mariacsoares/urban-disaster-object-detection-dataset/data)

### Pré-processamento e aumento de dados

O pré-processamento corrigiu a orientação, redimensionou as imagens para 640 × 640 px e ajustou o contraste. O aumento de dados foi aplicado apenas ao treino, com uma versão modificada por imagem original. O processo usou rotação de até ±15°, cisalhamento horizontal e vertical de até ±10°, conversão para tons de cinza em 15% das imagens, variação de saturação de até ±25% e ruído em até 0,89% dos pixels.

<div align="center">
<img src="static/images/dataset/dataset-augmentations.png" alt="Exemplos de aumento de dados aplicados às imagens de treino" width="760"/>
</div>

### Composição por classe

As contagens abaixo se referem ao conjunto antes do aumento de dados.

| Classe | Objetos anotados | Imagens contendo a classe |
|--------|------------------|---------------------------|
| civilian | 3.150 | 1.060 |
| rescuer | 1.074 | 397 |
| dog | 531 | 373 |
| cat | 637 | 207 |
| horse | 811 | 279 |
| cow | 749 | 180 |

Os totais de objetos correspondem às caixas delimitadoras. Uma imagem pode conter mais de uma classe. A seleção de socorristas priorizou fardas laranja ou vermelho chamativo, e a anotação exigiu indícios visuais da função. Pessoas sem indícios suficientes foram anotadas como `civilian`.

- **Anotação:** [Roboflow](https://universe.roboflow.com/ufrnprojects-xlut9/urban-disaster-monitor/)
- **Particionamento:** 82,5% treino (2.674) / 11,8% validação (383) / 5,6% teste (183)
- **Dataset particionado:** [dataset](./dataset)
- **Licença:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.en)
- **Créditos das imagens:** [Fontes e atribuição do dataset](./dataset/SOURCES.md) (13 projetos do Roboflow Universe)

### Por que dataset customizado?

O COCO usa a classe `person` para pessoas. O conjunto do projeto distingue `civilian` de `rescuer` com base nos indícios visuais disponíveis e inclui cenas de inundação com pessoas e animais parcialmente submersos.

### Aquisição de dados

Antes do aumento de dados, o treino tinha 762 imagens reais e 575 sintéticas, a validação tinha 211 reais e 172 sintéticas e o teste tinha 98 reais e 85 sintéticas. Os resultados agregam as duas origens.

#### Imagens públicas

As imagens reais vieram de repositórios públicos e de buscas. As condições de uso são específicas de cada fonte.

- [Wikimedia Commons](https://commons.wikimedia.org/)
- [Flickr](https://www.flickr.com/)
- [Google Images](https://images.google.com)
- [Roboflow Universe](https://universe.roboflow.com/)

#### Imagens sintéticas (Gemini 2.5 Flash Image)

Foram geradas **832 imagens sintéticas** com o modelo [Gemini 2.5 Flash Image](https://developers.googleblog.com/introducing-gemini-2-5-flash-image/) para reduzir desbalanceamento de classes e aumentar variabilidade contextual, especialmente em classes de animais. Os prompts seguem estilo documental/fotojornalístico, com:

- **Cenários autênticos de desastre:** ruas alagadas, campos inundados, casas submersas, animais em situações de resgate ou isolamento.
- **Diversidade de espécies:** cavalos, vacas, cachorros e gatos em diferentes contextos de inundação.
- **Variação de qualidade e resolução:** desde imagens de baixa resolução até fotos mais nítidas, simulando registros reais de campo.
- **Detalhes visuais:** proporções realistas, expressões visíveis, corpos inteiros ou parcialmente submersos, detritos, céu nublado, iluminação natural.
- **Situações variadas:** animais sozinhos, em grupos, sendo resgatados, presos em telhados, varandas, cercas ou objetos flutuantes.
- **Ambientes urbanos e rurais:** ruas, casas, pastos e fazendas afetados por enchentes.

Cada imagem foi revisada manualmente. As amostras sintéticas complementam as reais e ampliam a variabilidade intraclasse de *dog*, *cat*, *cow* e *horse*.

<div align="center">
<img src="static/images/dataset/synthetic-flood-example.jpg" alt="Exemplo de inundação gerado com Gemini" width="420"/><br>
<sub>Imagem sintética de inundação gerada com Gemini 2.5 Flash Image.</sub>
</div>

<details>
<summary>Exemplos de prompts</summary>

1. "Authentic documentary photo of a brown horse standing in a flooded street after heavy rain, realistic proportions, clear body visible, imperfect disaster photo"

2. "Documentary style photo of a white horse trapped in a pasture with floodwater, overcast sky, realistic proportions, authentic disaster scene"

3. "Low-resolution documentary photo of two wet cats stranded on a rooftop surrounded by floodwater, realistic proportions, visible faces, authentic urban flood event"

4. "Low quality documentary style photo of a stray dog on a small wooden raft during flood, rescue scene, realistic body intact"

5. "Documentary flood photo of cows standing in a partially submerged field, water up to their legs, cloudy sky, authentic proportions"

6. "Realistic low-resolution documentary photo of a cow isolated in floodwater reflecting sunset colors, authentic disaster photo"

</details>

[Notebook de geração de imagens sintéticas](./notebooks/data-generation/generative-images-synthetic-gemini.ipynb)

## Anotações e modelos

As anotações foram realizadas na plataforma **Roboflow**. As duas famílias de detectores usam as seis classes abaixo e foram avaliadas a cada época na validação. A comparação do YOLOv26m com os pesos pré-treinados no COCO usa o conjunto de teste. Os artefatos de cada experimento estão em [`models/`](./models).

### Classes (Roboflow)

| Classe | Descrição |
|--------|-----------|
| `civilian` | Pessoa sem indícios visuais suficientes de atuação no resgate |
| `rescuer` | Pessoa com indícios visuais de atuação no resgate |
| `cat`, `dog` | Gatos e cães |
| `cow`, `horse` | Bovinos e cavalos |

### Arquiteturas

O projeto compara duas abordagens complementares de detecção de objetos:

- **YOLO11 e YOLO26** (Ultralytics), detectores de estágio único. Foram treinadas as variantes Nano, Small, Medium e Large de cada geração.
- **RF-DETR** (Roboflow), detector baseado em Transformer. Foram treinadas as variantes Nano e Medium.

O app Gradio usa seis checkpoints dos treinamentos no Kaggle. Ele confere o SHA-256 das cópias locais e baixa do Kaggle a versão registrada quando necessário.

### Fluxo de treinamento

1. **Preparação:** exportação das anotações do Roboflow e organização das seis classes do projeto.
2. Treinar as variantes do YOLOv11, YOLOv26 e RF-DETR com suas respectivas configurações.
3. **Validação contínua:** métricas por época, curvas de perda e análise de *overfitting*.
4. Comparar as métricas de validação e os exemplos qualitativos. Usar o conjunto de teste para a comparação de cinco classes com o COCO.

### Ambiente de treinamento

As dez variantes foram treinadas por 50 épocas no Kaggle, com uma GPU NVIDIA T4 por execução, semente 0, lote de 4 e lote efetivo nominal de 16. As resoluções foram 640 px para YOLO, 384 px para RF-DETR Nano e 576 px para RF-DETR Medium. [Registros de treinamento](./models/comparisons/kaggle-training-runs.json)

O exemplo abaixo inicia o treino da variante Nano do YOLOv26 com os pesos oficiais pré-treinados.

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

[Notebook de treinamento do YOLOv26](./notebooks/training/training-yolo-dataset.ipynb) · [Notebook de treinamento do RF-DETR](./notebooks/training/training-rfdetr-dataset.ipynb)

## Métricas e resultados

As comparações principais usam o **conjunto de validação com seis classes**. Cada linha das tabelas de validação usa a época com maior mAP@0.5 no histórico. As medições de latência e as inferências posteriores usam checkpoints selecionados pelo mAP@0.5:0.95 de validação. A comparação com o COCO foi feita no conjunto de teste com cinco classes. [Épocas do histórico e dos checkpoints](./models/comparisons/checkpoint-epochs.json)

- [Resultados dos modelos](./models/comparisons/)
- [Pacote de avaliação e comandos de reprodução](./src/evaluation/README.md)
- [Notebooks de avaliação](./notebooks/README.md#workflow)

### YOLOv11 e YOLOv26

| Variante | YOLOv11 mAP@0.5 | YOLOv26 mAP@0.5 | YOLOv26 mAP@0.5:0.95 | Tempo YOLOv11 | Tempo YOLOv26 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 0,7800 | 0,8367 | 0,4848 | 39,6 min | 56,9 min |
| Small | 0,7763 | 0,8375 | 0,4733 | 43,0 min | 58,5 min |
| Medium | 0,6721 | 0,8134 | 0,4482 | 75,7 min | 85,7 min |
| Large | 0,5981 | 0,8280 | 0,4585 | 97,1 min | 104,1 min |

O YOLOv26 registrou maior mAP@0.5 de validação nos quatro portes. Entre os modelos YOLO, o maior valor foi do YOLOv26s.

<div align="center">
<img src="static/images/evaluation/yolo11-vs-yolo26-validation-map50.png" alt="Maior mAP de validação em IoU 0,5 por variante do YOLOv11 e do YOLOv26" width="760"/>
</div>

[mAP@0.5 por variante do YOLO11](./static/images/evaluation/yolo11-validation-map50.png) · [mAP@0.5 por variante do YOLO26](./static/images/evaluation/yolo26-validation-map50.png) · [Curvas de validação do YOLO11](./static/images/evaluation/yolo11-validation-curves.png) · [Curvas de validação do YOLO26](./static/images/evaluation/yolo26-validation-curves.png)

Os gráficos por classe vêm da validação final dos pesos `best.pt` nas 383 imagens. [AP@0.5 por classe no YOLO11](./static/images/evaluation/yolo11-validation-ap50-by-class.png)

<div align="center">
<img src="static/images/evaluation/yolo26-validation-ap50-by-class.png" alt="AP de validação em IoU 0,5 por classe e variante do YOLOv26" width="850"/>
</div>

### RF-DETR e YOLOv26m

Os registros do RF-DETR cobrem as 50 épocas. Cada linha usa a época com o maior mAP@0.5 registrado.

| Modelo | Época | Precisão | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Nano | 3 | 0,9109 | 0,8371 | 0,9049 | 0,5464 |
| RF-DETR Medium | 3 | 0,9178 | 0,9041 | **0,9501** | **0,5937** |
| YOLOv26m | 50 | 0,8331 | 0,7325 | 0,8134 | 0,4482 |

O RF-DETR Medium registrou o maior mAP@0.5 de validação dos experimentos. As famílias usam resoluções e implementações de avaliação diferentes, então os resultados descrevem as configurações testadas. Dentro da família RF-DETR, o F1 registrado foi 0,8713 para Nano e 0,9099 para Medium.

<div align="center">
<img src="static/images/evaluation/rfdetr-medium-vs-yolo26m-validation-map.png" alt="Comparação de mAP de validação entre RF-DETR Medium e YOLOv26m" width="720"/>
</div>

[Métricas globais do RF-DETR](./static/images/evaluation/rfdetr-validation-metrics.png) · [AP@0.5:0.95 do RF-DETR por classe](./static/images/evaluation/rfdetr-validation-ap-by-class.png) · [Curvas de validação do RF-DETR](./static/images/evaluation/rfdetr-validation-curves.png) · [Variantes Medium: precisão e recall](./static/images/evaluation/rfdetr-medium-vs-yolo26m-validation-precision-recall.png)

### YOLOv26m customizado vs. COCO no conjunto de teste

Os dois conjuntos de pesos foram avaliados em uma GPU Tesla T4 no Kaggle nas mesmas **183 imagens e 702 anotações**. As categorias comuns foram `person`, `cat`, `dog`, `horse` e `cow`. Civis e socorristas foram agrupados em `person`. A supressão de não máximos seguiu o mesmo procedimento para ambos. A precisão e o recall micro foram medidos com confiança mínima de 0,25 e IoU de correspondência de 0,50.

| Métrica | YOLOv26m customizado | YOLOv26m pré-treinado no COCO |
| --- | ---: | ---: |
| Precisão micro | 0,7311 | **0,7648** |
| Recall micro | **0,7593** | 0,7179 |
| mAP@0.5 | **0,8145** | 0,7912 |
| mAP@0.5:0.95 | **0,4468** | 0,4129 |

<div align="center">
<img src="static/images/evaluation/coco-vs-custom-yolo26m-test.png" alt="Comparação em teste de cinco classes entre YOLOv26m customizado e pré-treinado no COCO" width="820"/>
</div>

Com os pesos customizados, o número de objetos anotados sem detecção caiu de 198 para 169 e os falsos positivos subiram de 155 para 196. As contagens reúnem pessoas e animais. A sobreposição entre partições pode favorecer os pesos customizados. [Relatório do teste em GPU](./models/comparisons/coco-vs-custom-yolo26m-common-test-gpu.json)

### Tempos de treinamento e inferência

Os treinos em Tesla T4 levaram **39,6–97,1 min** para YOLO11, **56,9–104,1 min** para YOLO26 e **112,6 min** e **198,7 min** para RF-DETR Nano e Medium, respectivamente.

O ensaio do TCC mediu 30 chamadas por modelo (10 imagens de validação, três repetições) após aquecimento, em FP32 e com sincronização da GPU. A latência inclui pré-processamento, execução da rede e pós-processamento.

| Modelo | Entrada (px) | Média (ms/imagem) | P95 (ms/imagem) |
| --- | ---: | ---: | ---: |
| YOLO26n | 640 | **10,52** | **12,26** |
| YOLO26s | 640 | 14,85 | 16,38 |
| YOLO26m | 640 | 33,75 | 35,71 |
| YOLO26l | 640 | 43,30 | 44,68 |
| RF-DETR Nano | 384 | 20,17 | 22,14 |
| RF-DETR Medium | 576 | 38,19 | 48,80 |

<div align="center">
<img src="static/images/evaluation/gpu-inference-latency.png" alt="Latência média de inferência em Tesla T4 para seis variantes de YOLO26 e RF-DETR" width="820"/>
</div>

[Medições em GPU no TCC](./models/comparisons/model-inference-times-gpu.json) · [Comparação complementar entre CPU e GPU](./models/comparisons/cpu-vs-gpu-inference.json) · [Tempos de treinamento do YOLO26](./static/images/evaluation/yolo26-training-duration.png)

### Exemplos de detecção e vídeo de resgate

Nas mesmas quatro imagens de validação, o **RF-DETR Medium detectou 13 de 13 objetos** e o **YOLO26m detectou 5 de 13** em Tesla T4. A confiança mínima foi de 0,60. Cada correspondência exigiu classe correta e IoU de pelo menos 0,50. A contagem se refere às quatro cenas selecionadas. [Imagens originais](./static/images/qualitative/validation-image-mosaic.png) · [Relatório RF-DETR](./models/comparisons/qualitative-mosaic-gpu.json) · [Relatório YOLO26m](./models/comparisons/qualitative-mosaic-yolo26m-gpu.json)

<div align="center">
<img src="static/images/qualitative/validation-detection-mosaic.png" alt="Mosaico de validação com predições do RF-DETR Medium" width="410"/>
<img src="static/images/qualitative/validation-detection-mosaic-yolo26m.png" alt="O mesmo mosaico de validação com predições do YOLO26m" width="410"/>
</div>

O YOLO26m processou a foto externa e o vídeo de resgate na Tesla T4 com confiança mínima de 0,25. Produziu caixas em **326 de 384 quadros** na primeira passagem. A predição levou em média **29,00 ms por quadro** nas três passagens, com decodificação, desenho das caixas e gravação fora da medição. A análise é qualitativa porque os materiais externos carecem de anotações de referência.

<div align="center">
<img src="static/images/qualitative/rescue-video-frame-240.png" alt="Bote de resgate na área inundada com detecções do YOLOv26m" width="320"/>
<img src="static/images/qualitative/rescue-video-frame-336.png" alt="Bote de resgate próximo da margem com detecções do YOLOv26m" width="320"/>
</div>

[Imagem externa original](./static/images/qualitative/external-disaster.jpg) · [Imagem com detecções](./static/images/qualitative/external-image-detections.png) · [Vídeo fonte do CBMSC](https://www.youtube.com/shorts/6PuaEPbOhJU) · [Medições de inferência externa em GPU](./models/comparisons/external-inference-gpu.json) · [Créditos das imagens](./static/images/README.md)

## Conclusões e limitações

Nas condições do TCC, o RF-DETR Medium se destacou pelo mAP de validação, e o YOLO26n, pela latência na Tesla T4. Uma inspeção encontrou no treino cópias visuais de pelo menos **14 das 183 imagens de teste** e **33 das 383 de validação**. Essa sobreposição, a presença de imagens sintéticas na avaliação e um único treinamento por variante limitam as conclusões sobre o desempenho em inundações reais. A distinção entre civis e socorristas usa indícios visuais da função.

### Trabalhos futuros

- Remover duplicatas por conteúdo visual e por imagem de origem antes de refazer as partições.
- Ampliar a diversidade de fotos reais e uniformes de socorristas e avaliar imagens reais e sintéticas separadamente.
- Repetir os treinos com sementes diferentes e medir o desempenho completo em vídeo e o consumo de memória nos dispositivos de interesse.

## Interface Interativa

A interface foi desenvolvida com **Gradio** para permitir testar os modelos treinados sem configurar ambiente de treino. É possível enviar imagens ou vídeos e visualizar as detecções (civis, socorristas e animais) com _bounding boxes_ e rótulos após o processamento.

### Testar online

A aplicação está disponível no **Hugging Face Spaces**. Não é necessário instalar nada para experimentar:

**👉 [Abrir Urban Disaster Monitor](https://huggingface.co/spaces/carolinasoares/urban-disaster-monitor-v2)**

<div align="center">
<img src="static/images/interface/gradio-image-inference.png" alt="Interface do app no Gradio" width="900"/>
</div>

*Captura da interface local com YOLOv26m e limiar de confiança de 0,30.*

### Controles e limites

- **Família e modelo:** escolha YOLOv26 (n, s, m ou l) ou RF-DETR (Nano ou Medium)
- Aceita imagens JPEG, PNG ou WebP de até 10 MiB e 12 megapixels.
- Aceita vídeos de até 50 MiB, 60 segundos, 1280×720 px (ou 720×1280 px), 60 FPS e 1.800 quadros. Por padrão, o app processa todos os quadros. Se você escolher processar a cada dois ou três quadros, os quadros pulados aparecem no vídeo sem anotações.
- Ajuste o limiar de confiança para filtrar as detecções.
- Veja as caixas delimitadoras e os rótulos e baixe a imagem ou o vídeo processado.

### Tecnologias

[Python](https://www.python.org/) · [Gradio](https://gradio.app/) · [Ultralytics YOLO](https://docs.ultralytics.com) · [RF-DETR](https://github.com/roboflow/rf-detr) · [PyTorch](https://pytorch.org/) · [OpenCV](https://opencv.org/) · [NumPy](https://numpy.org/)

### Executar localmente

O app foi verificado com Python 3.12. É necessário acesso à internet para baixar os pesos do modelo no primeiro uso.

```bash
git clone https://github.com/MariaCarolinass/urban-disaster-monitor.git
cd urban-disaster-monitor
```

No Linux ou macOS, crie e ative o ambiente virtual.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

No Windows PowerShell, use estes comandos.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Na raiz do repositório, instale as dependências do app e inicie a interface. Abra o endereço local exibido no terminal.

```bash
python -m pip install -r app/requirements.txt
python app/app.py
```

O repositório inclui os quatro pesos YOLOv26 usados pelo app. Para executar o RF-DETR localmente, use uma cópia verificada do checkpoint ou autentique-se com uma conta do Kaggle que tenha acesso aos notebooks privados de treinamento. As duas famílias estão disponíveis na demonstração hospedada. Veja o [guia do app](./app/README.md#kaggle-checkpoints) para localizar os arquivos e configurar a publicação.

Para executar os experimentos, instale também as dependências descritas no [guia dos notebooks](./notebooks/README.md#local-setup).

## Equipe

| [![](https://github.com/jagaldino.png?size=80)](https://github.com/jagaldino) | [![](https://github.com/MariaCarolinass.png?size=80)](https://github.com/MariaCarolinass) |
| :---------------------------------------------------------------------------: | :-----------------------------------------------------------------------------: |
|                           **João Galdino**                           |                             **Carolina Soares**                | 

## Como citar

SOARES, Maria Carolina de Sousa. **Detecção de civis, socorristas e animais em imagens de desastres utilizando visão computacional**. Trabalho de Conclusão de Curso em Ciências e Tecnologia, Universidade Federal do Rio Grande do Norte, Natal, 2026. [Registro institucional](https://repositorio.ufrn.br/items/a342e355-b662-4e1c-92dd-4b35ad4742d2)

Os arquivos LaTeX, as figuras e as instruções de compilação estão no [repositório de fontes do TCC](https://github.com/MariaCarolinass/deteccao-visual-em-desastres-tcc).

Para citar o software, consulte o arquivo [CITATION.cff](./CITATION.cff).

## Licença

- O código do projeto usa a [licença MIT](./LICENSE.txt).
- O conjunto de dados publicado indica a licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt). Consulte os [créditos do dataset](./dataset/SOURCES.md) e das [imagens e vídeos de demonstração](./static/images/README.md).

## Referências Bibliográficas

### Modelos e avaliação

- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640). CVPR, 779–788.
- Carion, N., et al. (2020). [End-to-End Object Detection with Transformers](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php). ECCV, 213–229.
- Ultralytics. (2024). [Lançamento do YOLO11 no Ultralytics v8.3.0](https://github.com/ultralytics/ultralytics/releases/tag/v8.3.0).
- Jocher, G., et al. (2026). [Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models](https://arxiv.org/abs/2606.03748). arXiv:2606.03748.
- Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., & Peri, N. (2026). [RF-DETR: Neural Architecture Search for Real-Time Detection Transformers](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5bed8703db85ab27dc32f6a42f8fbdb6-Abstract-Conference.html). ICLR.
- Padilla, R., Passos, W. L., Dias, T. L. B., Netto, S. L., & da Silva, E. A. B. (2021). [A Comparative Analysis of Object Detection Metrics with a Companion Open-Source Toolkit](https://www.mdpi.com/2079-9292/10/3/279). *Electronics*, 10(3), 279.

### Conjuntos de dados e ferramentas

- Lin, T.-Y., et al. (2014). [Microsoft COCO: Common Objects in Context](https://link.springer.com/chapter/10.1007/978-3-319-10602-1_48). ECCV, 740–755.
- Rahnemoonfar, M., et al. (2021). [FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding](https://arxiv.org/abs/2012.02951). *IEEE Access*, 9, 89644–89654.
- Torralba, A., & Efros, A. A. (2011). [Unbiased Look at Dataset Bias](https://people.csail.mit.edu/torralba/research/bias/). CVPR, 1521–1528.
- UFRNProjects. [Conjunto Urban Disaster Monitor no Roboflow Universe](https://universe.roboflow.com/ufrnprojects-xlut9/urban-disaster-monitor).
- Google. (2025). [Anúncio do Gemini 2.5 Flash Image](https://developers.googleblog.com/introducing-gemini-2-5-flash-image/).

### Trabalhos sobre inundações e resposta a desastres

- Prabhu, B. V. B., Lakshmi, R., Ankitha, R., Prateeksha, M. S., & Priya, N. C. (2022). [RescueNet: YOLO-based object detection model for detection and counting of flood survivors](https://doi.org/10.1007/s40808-022-01414-6). *Modeling Earth Systems and Environment*, 8(4), 4509–4516.
- Pattankudi, M. S. Z., et al. (2025). [Human Detection in Disaster Scenarios for Enhanced Emergency Response Using YOLO11](https://www.scitepress.org/PublishedPapers/2025/136010/). INCOFT, 2, 739–746.
- Vibhuti, S. S., et al. (2025). [YOLO11: Flood Victim Detection and Rescue Alert System](https://www.scitepress.org/PublishedPapers/2025/136030/). INCOFT, 2, 804–811.
- Sai, D. H., et al. (2025). [Enhancing Emergency Response with Real-Time Video Analytics for Natural Disaster Management](https://ieeexplore.ieee.org/abstract/document/11018905). STCR.
