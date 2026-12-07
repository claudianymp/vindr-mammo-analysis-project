# Benchmark: YOLO11, YOLO26, DETR, Faster R-CNN e OA-MIL — VinDr-Mammo

Implementação modular e unificada de 4 famílias de modelos aplicados ao dataset médico **VinDr-Mammo**:

1. **YOLO26 (`yolo26l`)** — Detectores *one-stage* de alta velocidade via Ultralytics, com conversor automático de CSV para o formato YOLO (`prepare_yolo_datasets.py`).
2. **DETR (`Detection Transformer`)** — Detecção totalmente supervisionada baseada em *Transformers* e *Hungarian Matching*.
3. **Faster R-CNN (`ResNet-50 FPN v2`)** — Detecção totalmente supervisionada em dois estágios com âncoras multi-escala (a partir de `16x16` para microcalcificações e nódulos pequenos).
4. **OA-MIL (`Object-Aware Multiple Instance Learning`)** — Localização fracamente supervisionada treinada apenas com rótulos globais no nível da imagem (`OAMILNet` em `models/oamil_net.py`, com função de perda multi-label `oamil_loss` definida no script de treino).
5. **Avaliação Unificada (`eval_detection.py`)** — Cálculo padronizado de **mAP@0.50**, **mAP@0.50:0.95**, **Recall**, **F1-Score**, **Accuracy** (`TP`/`FP`/`FN`), **AP@0.50 por patologia** (via `torchmetrics`) e métricas de eficiência computacional (parâmetros, latência, FPS e VRAM) para **todos** os modelos (`detr`, `faster_rcnn`, `oamil` e `yolo`).

> **Filtragem de imagens sem marcação:** Por padrão, os scripts de treino (`train_detr_mammo.py`, `train_faster_rcnn_mammo.py`, `train_oamil_mammo.py`) e o avaliador (`eval_detection.py`) filtram o dataset via `Subset` mantendo apenas imagens com marcação válida. Use `--keep-unlabeled` caso queira manter imagens sem marcação no experimento.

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
│   └── oamil_net.py              # Arquitetura OAMILNet (ResNet-50 + Gated Attention)
├── prepare_yolo_datasets.py      # Conversor CSV -> formato YOLO (.txt + .yaml)
├── train_yolo_mammo.py           # Treino yolo26l no VinDr-Mammo
├── train_detr_mammo.py           # Treino DETR no VinDr-Mammo
├── train_faster_rcnn_mammo.py    # Treino Faster R-CNN no VinDr-Mammo
├── train_oamil_mammo.py          # Treino OA-MIL no VinDr-Mammo + oamil_loss
├── eval_detection.py             # Avaliação unificada de acurácia e eficiência para todos os modelos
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
Primeiro, converta os CSVs para o formato YOLO (utiliza *symlinks* para não duplicar imagens):

```bash
# 1. Preparar VinDr-Mammo
python prepare_yolo_datasets.py --dataset mammo \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --out-dir yolo_data/vindr_mammo

# 2. Plotar ground truth
python train_yolo_mammo.py --only-plot --only-annotated --num-plot-samples 8
```

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python train_yolo_mammo.py \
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
PYTORCH_ALLOC_CONF=expandable_segments:True python train_detr_mammo.py \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --img-size 1024 \
  --batch-size 4 \
  --epochs 150 \
  --lr 0.0001 \
  --backbone-lr 0.00001 \
  --warmup-epochs 3 \
  --score-thresh 0.25 \
  --plot-every 5 \
  --plot-every-n-batches 500 \
  --max-batch-plots 10
```

### C) Faster R-CNN
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python train_faster_rcnn_mammo.py \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --img-size 1024 \
  --batch-size 4 \
  --epochs 100 \
  --lr 0.001 \
  --backbone-lr 0.0001 \
  --warmup-epochs 3 \
  --plot-every 5 \
  --plot-every-n-batches 500 \
  --max-batch-plots 10
```

### D) OA-MIL
```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python train_oamil_mammo.py \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --img-size 1024 \
  --batch-size 4 \
  --epochs 300 \
  --lr 0.001 \
  --backbone-lr 0.0001 \
  --eval-every 5 \
  --plot-every-n-batches 500 \
  --max-batch-plots 10
```

*(Nota: em versões recentes do PyTorch, `PYTORCH_ALLOC_CONF=expandable_segments:True` substitui `PYTORCH_CUDA_ALLOC_CONF`.)*

---

## 4. Avaliação

O script `eval_detection.py` avalia qualquer checkpoint (`yolo`, `detr`, `faster_rcnn` ou `oamil`) usando o mesmo protocolo de Ground Truth e `MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)`. Por padrão, imagens sem marcação válida são removidas antes da avaliação (adicione `--keep-unlabeled` para mantê-las):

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
  --batch-size 4 \
  --score-thresh 0.05

# Avaliar Faster R-CNN no VinDr-Mammo
python eval_detection.py \
  --dataset mammo \
  --model-type faster_rcnn \
  --checkpoint checkpoints/faster_rcnn_mammo/faster_rcnn_mammo_ep100.pt \
  --img-dir data/vindr-mammo/images_png \
  --csv-path data/vindr-mammo/finding_annotations.csv \
  --split test \
  --img-size 1024 \
  --score-thresh 0.05

# Avaliar DETR no VinDr-Mammo
python eval_detection.py \
  --dataset mammo \
  --model-type detr \
  --checkpoint checkpoints/detr_mammo/detr_mammo_best.pt \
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