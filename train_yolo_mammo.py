import argparse
from pathlib import Path
import random
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import torch
import yaml
from ultralytics import YOLO

SUPPORTED_VARIANTS = ["yolo26l"]
IMAGE_EXTS = {".png"}


def parse_args():
    parser = argparse.ArgumentParser(description="Treinamento YOLO26 no VinDr-Mammo")
    parser.add_argument(
        "--variant",
        type=str,
        default="all",
        choices=SUPPORTED_VARIANTS + ["all"],
        help="Modelo YOLO ('yolo26l')",
    )
    parser.add_argument("--data", type=str, default="yolo_data/vindr_mammo/vindr_mammo.yaml")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--lrf", type=float, default=0.001)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default="checkpoints/yolo_mammo")
    parser.add_argument("--num-plot-samples", type=int, default=4, help="Qtd. de imagens plotadas por split")
    parser.add_argument("--score-thresh", type=float, default=0.25, help="Limiar de confiança para plotar no teste")
    parser.add_argument("--only-plot", action="store_true", help="Apenas plota ground truth sem treinar")
    parser.add_argument(
        "--only-annotated",
        action="store_true",
        help="Prioriza imagens que possuem ao menos uma caixa de ground truth",
    )
    parser.add_argument(
        "--plot-every-n-batches",
        type=int,
        default=1,
        help="Frequência de batches para salvar o plot de anotações durante o treino (1 = todo batch)",
    )
    parser.add_argument(
        "--max-batch-plots",
        type=int,
        default=200,
        help="Limite máximo de imagens de batch salvas (0 = sem limite)",
    )
    return parser.parse_args()


def load_data_yaml(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    base_path = Path(data.get("path", Path(yaml_path).parent))
    if not base_path.is_absolute():
        base_path = (Path(yaml_path).parent / base_path).resolve()
    names = data.get("names", {})
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    return base_path, data, names


def resolve_split_dir(base_path, data_cfg, split_key):
    raw_entry = data_cfg.get(split_key)
    if not raw_entry:
        return None
    if isinstance(raw_entry, list):
        raw_entry = raw_entry[0]
    p = Path(raw_entry)
    if not p.is_absolute():
        p = (base_path / p).resolve()
    return p if p.exists() else None


def find_label_file(img_path: Path):
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        lbl_path = Path(*parts).with_suffix(".txt")
        if lbl_path.exists():
            return lbl_path

    fallback_parent = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if fallback_parent.exists():
        return fallback_parent

    same_dir = img_path.with_suffix(".txt")
    return same_dir if same_dir.exists() else None


def read_yolo_gt_boxes(label_path: Path, img_w: int, img_h: int):
    """Retorna lista de (xmin, ymin, xmax, ymax, cls_idx) a partir de um .txt no formato YOLO."""
    boxes = []
    if label_path is None or not label_path.exists():
        return boxes
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_idx = int(float(parts[0]))
            cx, cy, w, h = map(float, parts[1:5])
            xmin = max(0.0, (cx - 0.5 * w) * img_w)
            ymin = max(0.0, (cy - 0.5 * h) * img_h)
            xmax = min(float(img_w), (cx + 0.5 * w) * img_w)
            ymax = min(float(img_h), (cy + 0.5 * h) * img_h)
            boxes.append((xmin, ymin, xmax, ymax, cls_idx))
    return boxes


def has_any_box(label_path: Path) -> bool:
    if label_path is None or not label_path.exists():
        return False
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            if len(line.strip().split()) >= 5:
                return True
    return False


def collect_images(split_dir: Path, limit: int, seed: int = 42, only_annotated: bool = False):
    if split_dir is None or not split_dir.exists():
        return []
    files = sorted(
        [p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    if only_annotated:
        annotated = [p for p in files if has_any_box(find_label_file(p))]
        if annotated:
            files = annotated

    if len(files) <= limit:
        return files
    rng = random.Random(seed)
    return sorted(rng.sample(files, limit))


def draw_box(ax, xmin, ymin, xmax, ymax, text, color, linestyle="-"):
    rect = patches.Rectangle(
        (xmin, ymin),
        max(0.0, xmax - xmin),
        max(0.0, ymax - ymin),
        linewidth=2.0,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
    )
    ax.add_patch(rect)
    ax.text(
        xmin,
        max(4.0, ymin - 6.0),
        text,
        color="white",
        fontsize=8.0,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor=color, edgecolor="none", alpha=0.88),
    )


def save_batch_annotations_plot(batch, epoch_num: int, global_batch: int, names: dict, batch_plots_dir: Path, state: dict):
    """Plota as imagens e caixas de anotação da rodada atual do batch."""
    if state["max_plots"] > 0 and state["saved"] >= state["max_plots"]:
        return
    if not isinstance(batch, dict) or "img" not in batch:
        return

    imgs_tensor = batch["img"]
    if not isinstance(imgs_tensor, torch.Tensor) or imgs_tensor.ndim != 4:
        return

    b_size, _, h, w = imgs_tensor.shape
    imgs_np = imgs_tensor.detach().cpu().float().numpy()
    if imgs_np.max() <= 1.0 + 1e-5:
        imgs_np = imgs_np * 255.0
    imgs_np = np.clip(imgs_np, 0, 255).astype(np.uint8)
    imgs_np = np.transpose(imgs_np, (0, 2, 3, 1))  # (B, H, W, C)

    batch_idx_tensor = batch.get("batch_idx")
    cls_tensor = batch.get("cls")
    bboxes_tensor = batch.get("bboxes")

    boxes_per_img = {i: [] for i in range(b_size)}
    if (
        batch_idx_tensor is not None
        and cls_tensor is not None
        and bboxes_tensor is not None
        and len(bboxes_tensor) > 0
    ):
        b_idxs = batch_idx_tensor.detach().cpu().view(-1).long().tolist()
        c_idxs = cls_tensor.detach().cpu().view(-1).long().tolist()
        xywh_list = bboxes_tensor.detach().cpu().float().tolist()

        for b_i, c_i, (cx, cy, bw, bh) in zip(b_idxs, c_idxs, xywh_list):
            if 0 <= b_i < b_size:
                xmin = max(0.0, (cx - 0.5 * bw) * w)
                ymin = max(0.0, (cy - 0.5 * bh) * h)
                xmax = min(float(w), (cx + 0.5 * bw) * w)
                ymax = min(float(h), (cy + 0.5 * bh) * h)
                boxes_per_img[b_i].append((xmin, ymin, xmax, ymax, c_i))

    cols = min(2, b_size)
    rows = (b_size + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 6.0 * rows), squeeze=False)

    for i in range(b_size):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        ax.imshow(imgs_np[i])
        for xmin, ymin, xmax, ymax, cls_idx in boxes_per_img[i]:
            cls_name = names.get(cls_idx, f"cls_{cls_idx}")
            draw_box(ax, xmin, ymin, xmax, ymax, f"GT: {cls_name}", color="limegreen", linestyle="-")
        ax.set_title(f"Item {i} | boxes={len(boxes_per_img[i])}", fontsize=8.5)
        ax.axis("off")

    for j in range(b_size, rows * cols):
        r, c = divmod(j, cols)
        axes[r][c].axis("off")

    fig.suptitle(f"Epoch {epoch_num} | Batch #{global_batch}", fontsize=10)
    plt.tight_layout()
    out_file = batch_plots_dir / f"epoch_{epoch_num:03d}_batch_{global_batch:06d}.png"
    plt.savefig(out_file, dpi=120)
    plt.close(fig)
    state["saved"] += 1
    if state["saved"] == 1:
        print(f"[Plot Batch] Salvando plots de batch em: {batch_plots_dir.resolve()}")

def attach_batch_plot_callback(model, names: dict, batch_plots_dir: Path, every_n: int, max_plots: int):
    batch_plots_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "batch_counter": 0,
        "saved": 0,
        "every_n": max(1, every_n),
        "max_plots": max_plots,
    }

    def on_train_start(trainer):
        orig_preprocess = trainer.preprocess_batch

        def wrapped_preprocess_batch(batch):
            processed = orig_preprocess(batch)
            state["batch_counter"] += 1
            if state["batch_counter"] % state["every_n"] == 0:
                epoch_num = getattr(trainer, "epoch", 0) + 1
                save_batch_annotations_plot(
                    processed,
                    epoch_num,
                    state["batch_counter"],
                    names,
                    batch_plots_dir,
                    state,
                )
            return processed

        trainer.preprocess_batch = wrapped_preprocess_batch

    def on_train_end(trainer):
        print(f"[Plot Batch] Total salvo em '{batch_plots_dir}': {state['saved']} arquivos.")

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_end", on_train_end)

def plot_split_gt(
    split_dir: Path,
    split_name: str,
    names: dict,
    out_plots_dir: Path,
    num_samples: int,
    seed: int,
    only_annotated: bool = False,
):
    img_files = collect_images(split_dir, num_samples, seed=seed, only_annotated=only_annotated)
    if not img_files:
        print(f"[Plot {split_name.upper()} GT] Nenhuma imagem encontrada em: {split_dir}")
        return

    save_dir = out_plots_dir / f"{split_name}_gt"
    save_dir.mkdir(parents=True, exist_ok=True)

    for idx, img_path in enumerate(img_files):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

        lbl_path = find_label_file(img_path)
        gt_boxes = read_yolo_gt_boxes(lbl_path, w, h)

        aspect = h / max(1, w)
        fig_w = 7.0
        fig_h = max(5.0, min(11.0, fig_w * aspect))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.imshow(rgb)

        for xmin, ymin, xmax, ymax, cls_idx in gt_boxes:
            cls_name = names.get(cls_idx, f"cls_{cls_idx}")
            draw_box(ax, xmin, ymin, xmax, ymax, f"GT: {cls_name}", color="limegreen", linestyle="-")

        ax.set_title(f"{split_name.upper()} GT | {img_path.name} (boxes={len(gt_boxes)})", fontsize=9)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(save_dir / f"{split_name}_gt_{idx:02d}_{img_path.stem}.png", dpi=150)
        plt.close(fig)

    print(f"[Plot {split_name.upper()} GT] Salvos {len(img_files)} plots em: {save_dir}")

def evaluate_and_plot_test(model, test_dir: Path, names: dict, out_plots_dir: Path, args):
    img_files = collect_images(
        test_dir,
        args.num_plot_samples,
        seed=args.seed,
        only_annotated=args.only_annotated,
    )
    if not img_files:
        print(f"[Plot Test] Split 'test' não encontrado ou sem imagens em: {test_dir}")
        return

    save_dir = out_plots_dir / "test_pred_gt"
    save_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=[str(p) for p in img_files],
        imgsz=args.imgsz,
        conf=args.score_thresh,
        device=args.device,
        verbose=False,
    )

    for idx, (img_path, res) in enumerate(zip(img_files, results)):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

        lbl_path = find_label_file(img_path)
        gt_boxes = read_yolo_gt_boxes(lbl_path, w, h)

        aspect = h / max(1, w)
        fig_w = 7.0
        fig_h = max(5.0, min(11.0, fig_w * aspect))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.imshow(rgb)

        for xmin, ymin, xmax, ymax, cls_idx in gt_boxes:
            cls_name = names.get(cls_idx, f"cls_{cls_idx}")
            draw_box(ax, xmin, ymin, xmax, ymax, f"GT: {cls_name}", color="limegreen", linestyle="-")

        pred_count = 0
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_list = res.boxes.xyxy.cpu().tolist()
            conf_list = res.boxes.conf.cpu().tolist()
            cls_list = res.boxes.cls.long().cpu().tolist()
            pred_count = len(xyxy_list)
            for (xmin, ymin, xmax, ymax), sc, cls_idx in zip(xyxy_list, conf_list, cls_list):
                cls_name = names.get(cls_idx, f"cls_{cls_idx}")
                draw_box(
                    ax,
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                    f"Pred: {cls_name} ({sc:.2f})",
                    color="crimson",
                    linestyle="--",
                )

        ax.set_title(
            f"TEST | {img_path.name} | GT={len(gt_boxes)} | Pred={pred_count}",
            fontsize=9,
        )
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(save_dir / f"test_{idx:02d}_{img_path.stem}.png", dpi=150)
        plt.close(fig)

    print(f"[Plot Test] Salvos {len(img_files)} plots em: {save_dir}")

def run_for_variant(variant, args):
    base_path, data_cfg, names = load_data_yaml(args.data)
    train_dir = resolve_split_dir(base_path, data_cfg, "train")
    val_dir = resolve_split_dir(base_path, data_cfg, "val")
    test_dir = resolve_split_dir(base_path, data_cfg, "test") or val_dir

    out_plots_dir = Path(args.project) / variant / "plots"

    plot_split_gt(
        train_dir,
        "train",
        names,
        out_plots_dir,
        args.num_plot_samples,
        args.seed,
        only_annotated=args.only_annotated,
    )
    if val_dir and val_dir != train_dir:
        plot_split_gt(
            val_dir,
            "val",
            names,
            out_plots_dir,
            args.num_plot_samples,
            args.seed,
            only_annotated=args.only_annotated,
        )

    if args.only_plot:
        return

    weights_name = f"{variant}.pt"
    print("=" * 65)
    print(
        f"Iniciando treinamento: {weights_name} | lr0={args.lr0} | "
        f"lrf={args.lrf} | warmup={args.warmup_epochs} | imgsz={args.imgsz}"
    )
    print("=" * 65)

    model = YOLO(weights_name)
    attach_batch_plot_callback(
        model=model,
        names=names,
        batch_plots_dir=out_plots_dir / "train_batches",
        every_n=args.plot_every_n_batches,
        max_plots=args.max_batch_plots,
    )

    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        warmup_momentum=0.8,
        close_mosaic=10,
        optimizer="AdamW",
        cos_lr=True,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=variant,
        exist_ok=True,
        patience=args.patience,
        cache=False,
        amp=True,
        save=True,
        box=10.0,
        cls=1.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        erasing=0.0,
        scale=0.1,
        degrees=5.0,
        translate=0.05,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.1,
    )
    
    project_dir = str(Path(args.project).resolve())
    actual_save_dir = Path(getattr(model.trainer, "save_dir", Path(project_dir) / variant))
    best_ckpt = actual_save_dir / "weights" / "best.pt"
    eval_model = YOLO(str(best_ckpt)) if best_ckpt.exists() else model

    val_metrics = eval_model.val(data=args.data, imgsz=args.imgsz, split="val", iou=0.5)
    print(
        f"[{variant} | VAL] mAP@0.50: {val_metrics.box.map50:.4f} | "
        f"mAP@0.50:0.95: {val_metrics.box.map:.4f} | "
        f"P: {val_metrics.box.mp:.4f} | R: {val_metrics.box.mr:.4f}"
    )

    if "test" in data_cfg and data_cfg["test"]:
        test_metrics = eval_model.val(data=args.data, imgsz=args.imgsz, split="test", iou=0.5)
        print(
            f"[{variant} | TEST] mAP@0.50: {test_metrics.box.map50:.4f} | "
            f"mAP@0.50:0.95: {test_metrics.box.map:.4f} | "
            f"P: {test_metrics.box.mp:.4f} | R: {test_metrics.box.mr:.4f}"
        )

    evaluate_and_plot_test(eval_model, test_dir, names, out_plots_dir, args)


def main():
    args = parse_args()
    variants = SUPPORTED_VARIANTS if args.variant == "all" else [args.variant]
    for variant in variants:
        run_for_variant(variant, args)


if __name__ == "__main__":
    main()