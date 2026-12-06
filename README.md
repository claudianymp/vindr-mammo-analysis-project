# Benchmark: YOLO11, YOLO26, DETR, Faster R-CNN e OA-MIL — VinDr-Mammo

Este pacote reúne a implementação modular e unificada de 4 famílias de modelos aplicados aos datasets médicos **VinDr-Mammo**:

1. **YOLO26 (`yolo26l`)** — Detectores *one-stage* de alta velocidade via Ultralytics, com conversor automático de CSV para o formato YOLO (`prepare_yolo_datasets.py`).
2. **DETR (`Detection Transformer`)** — Detecção totalmente supervisionada baseada em *Transformers* e *Hungarian Matching*.
3. **Faster R-CNN (`ResNet-50 FPN v2`)** — Detecção totalmente supervisionada em dois estágios com âncoras multi-escala (a partir de `16x16` para microcalcificações e nódulos pequenos).
4. **OA-MIL (`Object-Aware Multiple Instance Learning`)** — Localização fracamente supervisionada treinada apenas com rótulos globais no nível da imagem.
5. **Avaliação Unificada (`eval_detection.py`)** — Cálculo padronizado de **mAP@0.50** (global, mAR@100 e AP@0.50 por patologia) via `torchmetrics` para **todos** os modelos (`detr`, `faster_rcnn`, `oamil` e `yolo`).

---

## 1. Estrutura do Projeto

```text
vindr_experiments/
├── datasets/
│   ├── __init__.py
│   ├── vindr_mammo.py            # Loader unificado VinDr-Mammo ('detr', 'faster_rcnn', 'oamil')
├── models/
│   ├── __init__.py
│   ├── faster_rcnn.py            # Construtor Faster R-CNN ResNet-50 FPN v2
│   └── oamil_net.py              # Arquitetura OA-MIL + perda híbrida
├── prepare_yolo_datasets.py      # Conversor CSV -> formato YOLO (.txt + .yaml)
├── train_yolo_mammo.py           # Treino yolo26l no VinDr-Mammo
├── train_detr_mammo.py           # Treino DETR no VinDr-Mammo
├── train_faster_rcnn_mammo.py    # Treino Faster R-CNN no VinDr-Mammo
├── train_oamil_mammo.py          # Treino OA-MIL no VinDr-Mammo
├── eval_detection.py             # Avaliação mAP@0.50 (torchmetrics) para todos os modelos
├── requirements.txt              # Dependências Python
└── README.md                     # Guia de instalação e execução
```

---

## 2. Instalação do Ambiente

```bash
conda activate claudiany_env1

pip install -r requirements.txt
```

---

## 3. Comandos de Treinamento

### A) YOLO26l
Primeiro, converter os CSVs para o formato YOLO (utiliza *symlinks* para não duplicar imagens):

```bash
# 1. Preparar VinDr-Mammo
python prepare_yolo_datasets.py --dataset mammo \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --out-dir yolo_data/vindr_mammo 

# 2. Plota ground truth 
python train_yolo_mammo.py --only-plot --only-annotated --num-plot-samples 8
```

```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_yolo_mammo.py \
  --data yolo_data/vindr_mammo/vindr_mammo.yaml \
  --imgsz 1024 \
  --device 0 \
  --batch 4 \
  --epochs 100 \
  --lr0 0.001 \
  --warmup-epochs 3.0 \
  --patience 30 \
  --plot-every-n-batches 500 \
  --max-batch-plots 10 

```

### B) DETR
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_detr_mammo.py \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --img-size 1024 \
  --batch-size 4 \
  --epochs 150 \
  --lr 0.0001 \
  --backbone-lr 0.00001  \
  --warmup-epochs 3 \
  --score-thresh 0.25 \
  --plot-every 5 \
  --plot-every-n-batches 500 \
  --max-batch-plots 10
```

### C) Faster R-CNN
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_faster_rcnn_mammo.py \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --img-size 1024 \
  --batch-size 4 \
  --epochs 100 \
  --lr 0.001 \
  --backbone-lr 0.0001  \
  --warmup-epochs 3 \
  --plot-every 5 \
  --plot-every-n-batches 500 \
  --max-batch-plots 10

```

### D) OA-MIL
```bash
 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train_oamil_mammo.py \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --img-size 1024 \
  --batch-size 8 \
  --epochs 150 \
  --lr 0.001 \
  --backbone-lr 0.0001 \
  --eval-every 5 \
  --plot-every-n-batches 500 \
  --max-batch-plots 10

```

---

## 4. Avaliação 

O script `eval_detection.py` avalia qualquer checkpoint (`yolo`, `detr`, `faster_rcnn` ou `oamil`) usando exatamente o mesmo protocolo de Ground Truth e `MeanAveragePrecision(iou_thresholds=[0.5])`:

```bash
# Avaliar yolo26l no VinDr-Mammo
python eval_detection.py \
  --dataset mammo \
  --model-type yolo \
  --checkpoint runs/detect/checkpoints/yolo_mammo/yolo26l/weights/best.pt \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --split test \
  --img-size 1024 \
  --batch-size 8 \
  --score-thresh 0.05

# Avaliar Faster R-CNN no no VinDr-Mammo
python eval_detection.py \
  --dataset mammo \
  --model-type faster_rcnn \
  --checkpoint checkpoints/faster_rcnn_mammo/faster_rcnn_mammo_ep40.pt \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --split test \
  --img-size 1024 \
  --score-thresh 0.05

# Avaliar DETR no VinDr-Mammo
python eval_detection.py \
  --dataset mammo \
  --model-type detr \
  --checkpoint checkpoints/detr_mammo/detr_mammo_ep200.pt \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --split test \
  --img-size 1024 \
  --score-thresh 0.05

# Avaliar OA-MIL no VinDr-Mammo
python eval_detection.py \
  --dataset mammo \
  --model-type oamil \
  --checkpoint checkpoints/oamil_mammo/oamil_mammo_ep40.pt \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --split test \
  --img-size 1024 \
  --score-thresh 0.05
```
