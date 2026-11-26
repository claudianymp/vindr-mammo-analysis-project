import argparse
import os
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import yaml
from ultralytics import YOLO

SUPPORTED_VARIANTS = ["yolo26l"]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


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
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=str, default="checkpoints/yolo_mammo")
    parser.add_argument("--num-plot-samples", type=int, default=4, help="Qtd. de imagens plotadas por split")
    parser.add_argument("--score-thresh", type=float, default=0.25, help="Limiar de confiança para plotar no teste")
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
    fallback = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    return fallback if fallback.exists() else None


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


def collect_images(split_dir: Path, limit: int):
    if split_dir is None or not split_dir.exists():
        return []
    files = sorted(
        [p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    return files[:limit]


def draw_box(ax, xmin, ymin, xmax, ymax, text, color, linestyle="-"):
    rect = patches.Rectangle(
        (xmin, ymin),
        max(0.0, xmax - xmin),
        max(0.0, ymax - ymin),
        linewidth=1.8,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
    )
    ax.add_patch(rect)
    ax.text(
        xmin,
        max(4.0, ymin - 4.0),
        text,
        color="white",
        fontsize=7.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor=color, edgecolor="none", alpha=0.8),
    )


def plot_train_gt(train_dir: Path, names: dict, out_plots_dir: Path, num_samples: int):
    img_files = collect_images(train_dir, num_samples)
    if not img_files:
        print(f"[Plot Train GT] Nenhuma imagem encontrada em: {train_dir}")
        return

    save_dir = out_plots_dir / "train_gt"
    save_dir.mkdir(parents=True, exist_ok=True)

    for idx, img_path in enumerate(img_files):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size

        lbl_path = find_label_file(img_path)
        gt_boxes = read_yolo_gt_boxes(lbl_path, w, h)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(rgb)
        for xmin, ymin, xmax, ymax, cls_idx in gt_boxes:
            cls_name = names.get(cls_idx, f"cls_{cls_idx}")
            draw_box(ax, xmin, ymin, xmax, ymax, f"GT: {cls_name}", color="limegreen", linestyle="-")

        ax.set_title(f"TRAIN GT | {img_path.name} (boxes={len(gt_boxes)})", fontsize=8.5)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(save_dir / f"train_gt_{idx:02d}_{img_path.stem}.png", dpi=140)
        plt.close(fig)

    print(f"[Plot Train GT] Salvos {len(img_files)} plots em: {save_dir}")


def evaluate_and_plot_test(model, test_dir: Path, names: dict, out_plots_dir: Path, args):
    img_files = collect_images(test_dir, args.num_plot_samples)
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

        fig, ax = plt.subplots(figsize=(6, 6))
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
            fontsize=8.5,
        )
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(save_dir / f"test_{idx:02d}_{img_path.stem}.png", dpi=140)
        plt.close(fig)

    print(f"[Plot Test] Salvos {len(img_files)} plots em: {save_dir}")


def train_variant(variant, args):
    weights_name = f"{variant}.pt"
    print("=" * 65)
    print(f"Iniciando treinamento: {weights_name} | Dataset: VinDr-Mammo")
    print("=" * 65)

    model = YOLO(weights_name)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        lr0=args.lr0,
        optimizer="AdamW",
        cos_lr=True,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=variant,
        exist_ok=True,
        patience=30,
        cache=False,
        amp=True,
        save=True,
        # Augmentations seguros para mamografia (preservam lesões pequenas)
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.3,
        mixup=0.0,
        scale=0.2,
        degrees=10.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.1,
    )

    metrics = model.val(data=args.data, imgsz=args.imgsz, split="val", iou=0.5)
    print(
        f"[{variant} | VinDr-Mammo] mAP@0.50: {metrics.box.map50:.4f} | "
        f"mAP@0.50:0.95: {metrics.box.map:.4f}"
    )

    base_path, data_cfg, names = load_data_yaml(args.data)
    train_dir = resolve_split_dir(base_path, data_cfg, "train")
    test_dir = resolve_split_dir(base_path, data_cfg, "test") or resolve_split_dir(base_path, data_cfg, "val")

    best_ckpt = Path(args.project) / variant / "weights" / "best.pt"
    eval_model = YOLO(str(best_ckpt)) if best_ckpt.exists() else model

    out_plots_dir = Path(args.project) / variant / "plots"
    plot_train_gt(train_dir, names, out_plots_dir, args.num_plot_samples)
    evaluate_and_plot_test(eval_model, test_dir, names, out_plots_dir, args)


def main():
    args = parse_args()
    variants = SUPPORTED_VARIANTS if args.variant == "all" else [args.variant]
    for variant in variants:
        train_variant(variant, args)


if __name__ == "__main__":
    main()