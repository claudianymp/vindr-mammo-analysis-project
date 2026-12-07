import argparse
import math
import time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import DetrForObjectDetection
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.ops import box_iou
from ultralytics import YOLO

from datasets.vindr_mammo import VinDrMammoDataset, MAMMO_CLASSES


def collate_fn(batch):
    return tuple(zip(*batch))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Avaliação unificada de acurácia e eficiência computacional "
        "(mAP, Recall, F1, Latência, FPS, Parâmetros e VRAM) para DETR, Faster R-CNN, OA-MIL e YOLO26"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["mammo"],
        help="Dataset alvo: 'mammo' (VinDr-Mammo)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=["detr", "faster_rcnn", "oamil", "yolo"],
        help="Arquitetura avaliada: 'detr', 'faster_rcnn', 'oamil' ou 'yolo'",
    )
    parser.add_argument(
        "--yolo-variant",
        type=str,
        default=None,
        help="Opcional: variante do YOLO avaliada (ex: yolo26l)",
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Caminho para o arquivo .pt")
    parser.add_argument("--img-dir", type=str, required=True, help="Diretório com as imagens PNG")
    parser.add_argument("--csv-path", type=str, required=True, help="Caminho do CSV de anotações")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split do VinDr-Mammo (ex: 'test' ou 'training')",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=1024,
        help="Resolução de avaliação em pixels (ex: 640 ou 1024)",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--keep-unlabeled",
        action="store_true",
        help="Se ativado, mantém imagens sem marcação válida durante a avaliação",
    )
    parser.add_argument("--score-thresh", type=float, default=0.05, help="Limiar mínimo de confiança")
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=0.50,
        help="Limiar de IoU para cálculo de TP/FP/FN, Recall, F1 e Accuracy",
    )
    parser.add_argument(
        "--att-thresh",
        type=float,
        default=0.70,
        help="Limiar relativo de atenção (0 a 1) para segmentar componentes conectados no OA-MIL",
    )
    parser.add_argument(
        "--no-imagenet-norm",
        action="store_true",
        help="Desativa a normalização ImageNet (mean/std) para DETR e OA-MIL caso tenham sido treinados em [0, 1]",
    )
    parser.add_argument(
        "--audit-preds",
        action="store_true",
        help="Imprime até 5 predições lado a lado com até 5 anotações GT da mesma imagem para diagnóstico",
    )
    return parser.parse_args()


def has_valid_gt_boxes(target):
    """Retorna True se o target possuir ao menos uma caixa [xmin, ymin, xmax, ymax] válida."""
    if not isinstance(target, dict):
        return False
    boxes = target.get("boxes", None)
    if boxes is None or not torch.is_tensor(boxes) or boxes.numel() == 0:
        return False
    boxes_f = boxes.float()
    if boxes_f.ndim != 2 or boxes_f.size(-1) != 4:
        return False
    xmin, ymin, xmax, ymax = boxes_f.unbind(-1)
    valid = torch.isfinite(boxes_f).all(dim=-1) & (xmax > xmin) & (ymax > ymin)
    return bool(valid.any().item())


def filter_annotated_dataset(dataset, split_name=""):
    """Remove amostras sem marcação válida do dataset de avaliação."""
    valid_indices = []
    skipped = 0

    for idx in range(len(dataset)):
        sample = dataset[idx]
        if sample is None or len(sample) < 2:
            skipped += 1
            continue
        _, target = sample[0], sample[1]
        if has_valid_gt_boxes(target):
            valid_indices.append(idx)
        else:
            skipped += 1

    print(
        f"[Filtro {split_name}] Avaliadas com marcação: {len(valid_indices)} | "
        f"Removidas (sem marcação): {skipped} | Total original: {len(dataset)}"
    )
    return Subset(dataset, valid_indices)


def count_parameters_millions(model_or_yolo, model_type):
    """Retorna (total_params_M, trainable_params_M) em milhões."""
    torch_model = model_or_yolo.model if model_type == "yolo" else model_or_yolo
    total_params = sum(p.numel() for p in torch_model.parameters())
    trainable_params = sum(p.numel() for p in torch_model.parameters() if p.requires_grad)
    return total_params / 1e6, trainable_params / 1e6


def _normalize_state_dict_keys(state_dict, target_keys):
    """Alinha prefixos ('module.', 'model.') entre checkpoint e modelo alvo."""
    has_model_prefix_target = any(k.startswith("model.") for k in target_keys)
    has_model_prefix_ckpt = any(k.startswith("model.") for k in state_dict.keys())

    normalized = {}
    for k, v in state_dict.items():
        nk = k[7:] if k.startswith("module.") else k
        if nk not in target_keys:
            if has_model_prefix_target and not has_model_prefix_ckpt and f"model.{nk}" in target_keys:
                nk = f"model.{nk}"
            elif not has_model_prefix_target and nk.startswith("model.") and nk[6:] in target_keys:
                nk = nk[6:]
        normalized[nk] = v
    return normalized


def load_checkpoint_weights(model, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break

    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint inválido em {checkpoint_path}: esperado state_dict.")

    model_state = model.state_dict()
    aligned_ckpt = _normalize_state_dict_keys(ckpt, set(model_state.keys()))

    compatible = {}
    skipped_shape = []
    for k, v in aligned_ckpt.items():
        if k in model_state and model_state[k].shape == v.shape:
            compatible[k] = v
        elif k in model_state:
            skipped_shape.append((k, tuple(v.shape), tuple(model_state[k].shape)))

    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(
        f"[Checkpoint] Carregadas {len(compatible)}/{len(model_state)} chaves compatíveis "
        f"(missing={len(missing)}, unexpected={len(unexpected)}, shape_mismatch={len(skipped_shape)})"
    )
    for k, ckpt_sh, mdl_sh in skipped_shape:
        print(f"  - Ignorada por shape em '{k}': ckpt={ckpt_sh} vs modelo={mdl_sh}")


def cxcywh_norm_to_xyxy_abs(boxes, img_size):
    """Converte [cx, cy, w, h] normalizado [0,1] para [xmin, ymin, xmax, ymax] em pixels."""
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    cx, cy, w, h = boxes.unbind(-1)
    xmin = (cx - 0.5 * w) * img_size
    ymin = (cy - 0.5 * h) * img_size
    xmax = (cx + 0.5 * w) * img_size
    ymax = (cy + 0.5 * h) * img_size
    return torch.stack([xmin, ymin, xmax, ymax], dim=-1).clamp(0.0, float(img_size))


def extract_oamil_pseudo_boxes(
    bag_logits,
    att_scores,
    img_size,
    score_thresh=0.05,
    att_thresh=0.70,
    max_area_ratio=0.65,
):
    """
    Converte mapas de atenção espacial do OA-MIL [B, N, C] em pseudo-caixas [xmin, ymin, xmax, ymax]
    utilizando componentes conectados (cv2.connectedComponents) para isolar focos individuais
    de atenção e evitar caixas gigantes que englobam toda a mama.
    """
    B, N, C = att_scores.shape
    grid_size = max(1, int(math.sqrt(N)))
    stride = img_size / grid_size
    probs = torch.sigmoid(bag_logits)

    preds = []
    for b in range(B):
        b_boxes, b_scores, b_labels = [], [], []
        for c in range(C):
            cls_score = probs[b, c].item()
            if cls_score < score_thresh:
                continue

            att_map = att_scores[b, :, c].reshape(grid_size, grid_size).numpy()
            max_att = float(att_map.max())
            if max_att <= 0.0:
                continue

            norm_att = att_map / max_att
            binary_mask = (norm_att >= att_thresh).astype(np.uint8)
            if binary_mask.sum() == 0:
                continue

            num_components, labels_map = cv2.connectedComponents(binary_mask, connectivity=8)

            for comp_id in range(1, num_components):
                ys, xs = np.where(labels_map == comp_id)
                if len(xs) == 0:
                    continue

                x1 = float(xs.min() * stride)
                y1 = float(ys.min() * stride)
                x2 = float((xs.max() + 1) * stride)
                y2 = float((ys.max() + 1) * stride)

                box_area = (x2 - x1) * (y2 - y1)
                if box_area / (img_size * img_size) > max_area_ratio:
                    continue

                local_att_weight = float(norm_att[ys, xs].mean())
                box_score = cls_score * local_att_weight
                if box_score < score_thresh:
                    continue

                b_boxes.append([x1, y1, x2, y2])
                b_scores.append(box_score)
                b_labels.append(c)

        if b_boxes:
            preds.append({
                "boxes": torch.tensor(b_boxes, dtype=torch.float32),
                "scores": torch.tensor(b_scores, dtype=torch.float32),
                "labels": torch.tensor(b_labels, dtype=torch.int64),
            })
        else:
            preds.append({
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
            })
    return preds


def print_predictions_audit(model_name, pred_list, gt_list, classes, global_start_idx, max_images=3):
    """Imprime até 5 predições lado a lado com até 5 GTs da mesma imagem para diagnóstico."""
    printed = 0
    for local_i, (pred, gt) in enumerate(zip(pred_list, gt_list)):
        if printed >= max_images:
            break
        img_idx = global_start_idx + local_i
        print("-" * 68)
        print(f"[AUDITORIA {model_name.upper()}] Imagem idx={img_idx} (resolução em pixels)")

        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        p_labels = pred["labels"]
        print(f"  Predições (até 5 de {p_boxes.shape[0]}):")
        if p_boxes.shape[0] == 0:
            print("    (nenhuma predição acima do limiar)")
        else:
            for k in range(min(5, p_boxes.shape[0])):
                lbl = int(p_labels[k].item())
                sc = float(p_scores[k].item())
                b = [round(float(x), 1) for x in p_boxes[k].tolist()]
                cls_name = classes[lbl] if 0 <= lbl < len(classes) else "OUT_OF_RANGE"
                print(f"    [{k}] label={lbl} ({cls_name}) | score={sc:.4f} | bbox={b}")

        g_boxes = gt["boxes"]
        g_labels = gt["labels"]
        print(f"  Ground Truth (até 5 de {g_boxes.shape[0]}):")
        if g_boxes.shape[0] == 0:
            print("    (sem anotações GT nesta imagem)")
        else:
            for k in range(min(5, g_boxes.shape[0])):
                lbl = int(g_labels[k].item())
                b = [round(float(x), 1) for x in g_boxes[k].tolist()]
                cls_name = classes[lbl] if 0 <= lbl < len(classes) else "OUT_OF_RANGE"
                print(f"    [{k}] label={lbl} ({cls_name}) | bbox={b}")

        printed += 1


def compute_tp_fp_fn(pred_list, gt_list, iou_thresh=0.50):
    """Calcula TP, FP e FN em nível de detecção (mesma classe + IoU >= iou_thresh)."""
    tp = 0
    fp = 0
    fn = 0

    for pred, gt in zip(pred_list, gt_list):
        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        p_labels = pred["labels"]

        g_boxes = gt["boxes"]
        g_labels = gt["labels"]

        if p_boxes.numel() == 0 and g_boxes.numel() == 0:
            continue
        if p_boxes.numel() == 0:
            fn += g_boxes.shape[0]
            continue
        if g_boxes.numel() == 0:
            fp += p_boxes.shape[0]
            continue

        order = torch.argsort(p_scores, descending=True)
        p_boxes = p_boxes[order]
        p_labels = p_labels[order]

        matched_gt = torch.zeros(g_boxes.shape[0], dtype=torch.bool)
        ious = box_iou(p_boxes, g_boxes)

        for i in range(p_boxes.shape[0]):
            same_cls = (g_labels == p_labels[i]) & (~matched_gt)
            valid_idx = torch.nonzero(same_cls, as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                fp += 1
                continue

            best_local = torch.argmax(ious[i, valid_idx])
            best_gt_idx = valid_idx[best_local].item()
            if ious[i, best_gt_idx].item() >= iou_thresh:
                tp += 1
                matched_gt[best_gt_idx] = True
            else:
                fp += 1

        fn += int((~matched_gt).sum().item())

    return tp, fp, fn


@torch.no_grad()
def evaluate():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    if args.dataset == "mammo":
        classes = MAMMO_CLASSES
        img_size = args.img_size or 1024
        raw_dataset = VinDrMammoDataset(
            img_dir=args.img_dir,
            csv_path=args.csv_path,
            split=args.split,
            mode="faster_rcnn",
            img_size=img_size,
        )
        gt_dataset = (
            raw_dataset
            if args.keep_unlabeled
            else filter_annotated_dataset(raw_dataset, split_name=args.split)
        )
    else:
        raise ValueError(f"Dataset desconhecido: {args.dataset}")

    loader = DataLoader(
        gt_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    num_classes = len(classes)

    if args.model_type == "detr":
        model = DetrForObjectDetection.from_pretrained(
            "facebook/detr-resnet-50",
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )
        load_checkpoint_weights(model, args.checkpoint, device)
        model.to(device).eval()
    elif args.model_type == "faster_rcnn":
        from models.faster_rcnn import build_faster_rcnn
        model = build_faster_rcnn(
            num_foreground_classes=num_classes,
            min_size=img_size,
            max_size=img_size,
        )
        load_checkpoint_weights(model, args.checkpoint, device)
        model.to(device).eval()
    elif args.model_type == "oamil":
        from models.oamil_net import OAMILNet
        model = OAMILNet(num_classes=num_classes)
        load_checkpoint_weights(model, args.checkpoint, device)
        model.to(device).eval()
    elif args.model_type == "yolo":
        model = YOLO(args.checkpoint)

    total_params_m, trainable_params_m = count_parameters_millions(model, args.model_type)

    # Warm-up para estabilizar alocação de memória e kernels CUDA antes de cronometrar
    dummy_input = torch.zeros((1, 3, img_size, img_size), device=device)
    if args.model_type == "faster_rcnn":
        _ = model([dummy_input[0]])
    elif args.model_type == "detr":
        _ = model(pixel_values=dummy_input)
    elif args.model_type == "oamil":
        _ = model(dummy_input)
    elif args.model_type == "yolo":
        _ = model.predict(source=dummy_input, imgsz=img_size, conf=args.score_thresh, verbose=False)

    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        baseline_vram_bytes = torch.cuda.memory_allocated(device)
    else:
        baseline_vram_bytes = 0

    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True,
    )

    mean_norm = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_norm = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    kept_scores = []
    raw_max_scores = []
    audited = False
    sample_cursor = 0

    total_inference_time_sec = 0.0
    total_images_evaluated = 0

    for images, targets in loader:
        batch_len = len(images)
        gt_list = [
            {
                "boxes": t["boxes"].cpu(),
                "labels": (t["labels"] - 1).cpu(),
            }
            for t in targets
        ]

        if args.model_type == "faster_rcnn":
            img_list = [img.to(device) for img in images]
            if use_cuda:
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            outputs = model(img_list)
            if use_cuda:
                torch.cuda.synchronize()
            total_inference_time_sec += time.perf_counter() - t_start

            pred_list = []
            for out in outputs:
                if out["scores"].numel() > 0:
                    raw_max_scores.append(out["scores"].max().item())
                keep = out["scores"] >= args.score_thresh
                scores_k = out["scores"][keep].cpu()
                if scores_k.numel() > 0:
                    kept_scores.append(scores_k)
                pred_list.append({
                    "boxes": out["boxes"][keep].cpu(),
                    "scores": scores_k,
                    "labels": (out["labels"][keep] - 1).cpu(),
                })

        elif args.model_type == "detr":
            stacked = torch.stack(images).to(device)
            pixel_values = stacked if args.no_imagenet_norm else (stacked - mean_norm) / std_norm
            if use_cuda:
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            outputs = model(pixel_values=pixel_values)
            if use_cuda:
                torch.cuda.synchronize()
            total_inference_time_sec += time.perf_counter() - t_start

            probs = outputs.logits.softmax(-1)[..., :-1]
            scores, labels = probs.max(-1)
            if scores.numel() > 0:
                raw_max_scores.append(scores.max().item())

            pred_list = []
            for b in range(pixel_values.size(0)):
                keep = scores[b] >= args.score_thresh
                scores_k = scores[b][keep].cpu()
                if scores_k.numel() > 0:
                    kept_scores.append(scores_k)
                boxes_xyxy = cxcywh_norm_to_xyxy_abs(outputs.pred_boxes[b][keep], img_size)
                pred_list.append({
                    "boxes": boxes_xyxy.cpu(),
                    "scores": scores_k,
                    "labels": labels[b][keep].cpu(),
                })

        elif args.model_type == "oamil":
            stacked = torch.stack(images).to(device)
            pixel_values = stacked if args.no_imagenet_norm else (stacked - mean_norm) / std_norm
            if use_cuda:
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            bag_logits, _, att_scores, _ = model(pixel_values)
            if use_cuda:
                torch.cuda.synchronize()
            total_inference_time_sec += time.perf_counter() - t_start

            probs = torch.sigmoid(bag_logits)
            if probs.numel() > 0:
                raw_max_scores.append(probs.max().item())

            pred_list = extract_oamil_pseudo_boxes(
                bag_logits.cpu(),
                att_scores.cpu(),
                img_size=img_size,
                score_thresh=args.score_thresh,
                att_thresh=args.att_thresh,
            )
            for p in pred_list:
                if p["scores"].numel() > 0:
                    kept_scores.append(p["scores"])

        elif args.model_type == "yolo":
            batch_tensor = torch.stack(images).to(device)
            if use_cuda:
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            yolo_results = model.predict(
                source=batch_tensor,
                imgsz=img_size,
                conf=args.score_thresh,
                verbose=False,
            )
            if use_cuda:
                torch.cuda.synchronize()
            total_inference_time_sec += time.perf_counter() - t_start

            pred_list = []
            for res in yolo_results:
                if res.boxes is not None and len(res.boxes) > 0:
                    scores_b = res.boxes.conf.cpu()
                    kept_scores.append(scores_b)
                    raw_max_scores.append(scores_b.max().item())
                    pred_list.append({
                        "boxes": res.boxes.xyxy.cpu(),
                        "scores": scores_b,
                        "labels": res.boxes.cls.long().cpu(),
                    })
                else:
                    pred_list.append({
                        "boxes": torch.zeros((0, 4), dtype=torch.float32),
                        "scores": torch.zeros((0,), dtype=torch.float32),
                        "labels": torch.zeros((0,), dtype=torch.int64),
                    })

        if args.audit_preds and not audited:
            print_predictions_audit(args.model_type, pred_list, gt_list, classes, sample_cursor, max_images=3)
            audited = True

        tp, fp, fn = compute_tp_fp_fn(pred_list, gt_list, iou_thresh=args.iou_thresh)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        metric.update(pred_list, gt_list)
        sample_cursor += batch_len
        total_images_evaluated += batch_len

    # Métricas de Eficiência Computacional
    latency_ms_per_img = (
        (total_inference_time_sec / total_images_evaluated) * 1000.0
        if total_images_evaluated > 0
        else 0.0
    )
    fps = (
        total_images_evaluated / total_inference_time_sec
        if total_inference_time_sec > 0
        else 0.0
    )
    if use_cuda:
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        delta_vram_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - baseline_vram_bytes) / (1024.0 ** 2))
    else:
        peak_vram_mb = 0.0
        delta_vram_mb = 0.0

    results = metric.compute()

    map50 = results["map_50"].item()
    map95 = results["map"].item()
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0

    if kept_scores:
        all_s = torch.cat(kept_scores)
        score_mean = all_s.mean().item()
        score_max = all_s.max().item()
        score_min = all_s.min().item()
        n_kept = all_s.numel()
    else:
        score_mean = 0.0
        score_max = 0.0
        score_min = 0.0
        n_kept = 0

    raw_max = max(raw_max_scores) if raw_max_scores else 0.0
    model_label = f"{args.model_type.upper()} ({args.yolo_variant})" if args.yolo_variant else args.model_type.upper()
    device_label = torch.cuda.get_device_name(device) if use_cuda else "CPU"

    print("=" * 68)
    print(f"RESULTADOS DE AVALIAÇÃO | Modelo: {model_label} | Dataset: {args.dataset.upper()}")
    print(f"Img Size: {img_size} | Score Thresh: {args.score_thresh} | IoU Thresh: {args.iou_thresh} | Batch: {args.batch_size}")
    print("=" * 68)
    print(f"mAP@0.50         : {map50:.4f}")
    print(f"mAP@0.50:0.95    : {map95:.4f}")
    print(f"Recall@{args.iou_thresh:.2f}      : {recall:.4f}")
    print(f"F1-Score@{args.iou_thresh:.2f}  : {f1:.4f}")
    print(f"Accuracy@{args.iou_thresh:.2f}  : {accuracy:.4f}  (TP={total_tp}, FP={total_fp}, FN={total_fn})")
    print(f"Score (filtrados): mean={score_mean:.4f} | max={score_max:.4f} | min={score_min:.4f} | qtd={n_kept}")
    print(f"Score (max bruto): {raw_max:.4f}")
    print("-" * 68)
    print(f"Eficiência Computacional ({device_label}):")
    print(f"  - Parâmetros (Total / Treináveis): {total_params_m:.2f} M / {trainable_params_m:.2f} M")
    print(f"  - Latência Média                 : {latency_ms_per_img:.2f} ms/img")
    print(f"  - Throughput                     : {fps:.2f} FPS")
    print(f"  - Pico de Memória VRAM           : {peak_vram_mb:.2f} MB (Delta inferência: +{delta_vram_mb:.2f} MB)")
    print("-" * 68)
    print("AP@0.50 por Classe:")
    per_class_ap = results.get("map_per_class", None)
    if per_class_ap is not None and per_class_ap.ndim > 0:
        for idx, cls_name in enumerate(classes):
            val = per_class_ap[idx].item()
            val_str = f"{val:.4f}" if val >= 0 else "N/A (sem GT no split)"
            print(f"  - {cls_name:<28}: {val_str}")
    print("=" * 68)


if __name__ == "__main__":
    evaluate()
