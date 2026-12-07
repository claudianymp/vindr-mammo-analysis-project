import argparse
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import DetrForObjectDetection
from datasets.vindr_mammo import VinDrMammoDataset, MAMMO_CLASSES


def collate_fn(batch):
    valid_items = [item for item in batch if item is not None]
    if len(valid_items) == 0:
        return None
    pixel_values = torch.stack([item[0] for item in valid_items])
    labels = [item[1] for item in valid_items]
    return {"pixel_values": pixel_values, "labels": labels}


def parse_args():
    parser = argparse.ArgumentParser(description="Treinamento DETR no VinDr-Mammo")
    parser.add_argument("--img-dir", type=str, default="data/vindr-mammo/images_png")
    parser.add_argument("--csv-path", type=str, default="data/vindr-mammo/finding_annotations.csv")
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backbone-lr", type=float, default=0.0001)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="checkpoints/detr_mammo")
    parser.add_argument(
        "--keep-unlabeled",
        action="store_true",
        help="Se ativado, mantém imagens sem marcação válida no treino e teste",
    )
    parser.add_argument("--plot-every", type=int, default=5, help="Intervalo de épocas para salvar plots")
    parser.add_argument("--num-plot-samples", type=int, default=4, help="Quantidade de imagens por split")
    parser.add_argument("--score-thresh", type=float, default=0.25, help="Limiar de score para plotar predições")
    parser.add_argument(
        "--plot-every-n-batches",
        type=int,
        default=50,
        help="Frequência de batches para salvar o plot de anotações durante o treino (1 = todo batch)",
    )
    parser.add_argument(
        "--max-batch-plots",
        type=int,
        default=200,
        help="Limite máximo de imagens de batch salvas (0 = sem limite)",
    )
    return parser.parse_args()


def build_scheduler(optimizer, total_epochs, warmup_epochs):
    warmup_iters = min(max(0, warmup_epochs), max(0, total_epochs - 1))
    cosine_iters = max(1, total_epochs - warmup_iters)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_iters,
        eta_min=1e-6,
    )
    if warmup_iters <= 0:
        return cosine_scheduler
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.05,
        end_factor=1.0,
        total_iters=warmup_iters,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_iters],
    )


def has_valid_boxes(target):
    """Retorna True se o target possuir ao menos uma caixa cxcywh válida e finita."""
    if not isinstance(target, dict):
        return False
    boxes = target.get("boxes", None)
    if boxes is None or not torch.is_tensor(boxes) or boxes.numel() == 0:
        return False
    boxes_f = boxes.float()
    if boxes_f.ndim != 2 or boxes_f.size(-1) != 4:
        return False
    w = boxes_f[:, 2]
    h = boxes_f[:, 3]
    valid = torch.isfinite(boxes_f).all(dim=-1) & (w > 1e-4) & (h > 1e-4)
    return bool(valid.any().item())


def filter_annotated_dataset(dataset, split_name=""):
    """Filtra o dataset mantendo apenas amostras com pelo menos uma anotação válida."""
    valid_indices = []
    skipped = 0

    for idx in range(len(dataset)):
        sample = dataset[idx]
        if sample is None or len(sample) < 2:
            skipped += 1
            continue
        _, target = sample[0], sample[1]
        if has_valid_boxes(target):
            valid_indices.append(idx)
        else:
            skipped += 1

    print(
        f"[Filtro {split_name}] Mantidas: {len(valid_indices)} | "
        f"Ignoradas (sem marcação): {skipped} | Total original: {len(dataset)}"
    )
    return Subset(dataset, valid_indices)


def sanitize_detr_labels(raw_labels, device):
    """Garante caixas cxcywh normalizadas válidas e finitas para evitar NaN no matcher/GIoU."""
    cleaned = []
    for t in raw_labels:
        item = {}
        for k, v in t.items():
            item[k] = v.to(device) if torch.is_tensor(v) else v

        boxes = item.get("boxes", None)
        class_labels = item.get("class_labels", item.get("labels", None))

        if boxes is not None and torch.is_tensor(boxes) and boxes.numel() > 0:
            boxes = boxes.float().clamp(0.0, 1.0)
            w = boxes[:, 2]
            h = boxes[:, 3]
            valid = torch.isfinite(boxes).all(dim=-1) & (w > 1e-4) & (h > 1e-4)
            boxes = boxes[valid]
            if class_labels is not None and torch.is_tensor(class_labels) and class_labels.numel() == valid.numel():
                class_labels = class_labels[valid].long()

        if boxes is not None:
            item["boxes"] = boxes
        if class_labels is not None:
            item["class_labels"] = class_labels
        cleaned.append(item)
    return cleaned


def has_nan_or_inf_grads(model):
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return True
    return False


def tensor_to_display_image(img_tensor):
    """Converte tensor [C, H, W] (normalizado ImageNet ou [0, 1]) para numpy [H, W, 3] em [0, 1]."""
    img = img_tensor.detach().cpu().float()
    if img.min() < 0.0 or img.max() > 1.0:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=img.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=img.dtype).view(3, 1, 1)
        img = img * std + mean
    img = img.clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def cxcywh_norm_to_xyxy_abs(boxes, img_size):
    """Converte [cx, cy, w, h] normalizado [0, 1] para [xmin, ymin, xmax, ymax] em pixels."""
    if boxes.numel() == 0:
        return np.zeros((0, 4), dtype=np.float32)
    b = boxes.detach().cpu().float()
    b = torch.nan_to_num(b, nan=0.0, posinf=1.0, neginf=0.0)
    cx, cy, w, h = b.unbind(-1)
    xmin = (cx - 0.5 * w) * img_size
    ymin = (cy - 0.5 * h) * img_size
    xmax = (cx + 0.5 * w) * img_size
    ymax = (cy + 0.5 * h) * img_size
    xyxy = torch.stack([xmin, ymin, xmax, ymax], dim=-1).clamp(0.0, float(img_size))
    return xyxy.numpy()


def get_class_name(cls_idx):
    idx = int(cls_idx)
    if 0 <= idx < len(MAMMO_CLASSES):
        return MAMMO_CLASSES[idx]
    return f"cls_{idx}"


def draw_box(ax, box, label_text, color, linestyle="-"):
    xmin, ymin, xmax, ymax = box
    w = max(0.0, xmax - xmin)
    h = max(0.0, ymax - ymin)
    rect = patches.Rectangle(
        (xmin, ymin),
        w,
        h,
        linewidth=1.8,
        edgecolor=color,
        facecolor="none",
        linestyle=linestyle,
    )
    ax.add_patch(rect)
    ax.text(
        xmin,
        max(4.0, ymin - 4.0),
        label_text,
        color="white",
        fontsize=7.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor=color, edgecolor="none", alpha=0.85),
    )


def save_batch_annotations_plot(pixel_values, labels, img_size: int, epoch_num: int, global_batch: int, save_dir: str, state: dict):
    """Plota todas as imagens e caixas Ground Truth do batch atual em uma grade."""
    if state["max_plots"] > 0 and state["saved"] >= state["max_plots"]:
        return

    b_size = pixel_values.size(0)
    if b_size == 0:
        return

    os.makedirs(save_dir, exist_ok=True)
    cols = min(2, b_size)
    rows = (b_size + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 6.0 * rows), squeeze=False)

    for i in range(b_size):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        img_np = tensor_to_display_image(pixel_values[i])
        ax.imshow(img_np)

        tgt = labels[i]
        gt_boxes = cxcywh_norm_to_xyxy_abs(tgt.get("boxes", torch.zeros((0, 4))), img_size)
        raw_lbls = tgt.get("class_labels", tgt.get("labels", torch.zeros((0,), dtype=torch.long)))
        gt_labels = raw_lbls.detach().cpu().tolist() if torch.is_tensor(raw_lbls) else list(raw_lbls)

        for box, lbl in zip(gt_boxes, gt_labels):
            draw_box(
                ax,
                box,
                f"GT: {get_class_name(lbl)}",
                color="limegreen",
                linestyle="-",
            )

        img_id = tgt.get("image_id", i)
        if torch.is_tensor(img_id):
            img_id = img_id.item() if img_id.numel() == 1 else img_id.tolist()
        ax.set_title(f"Item {i} (id={img_id}) | boxes={len(gt_boxes)}", fontsize=8.5)
        ax.axis("off")

    for j in range(b_size, rows * cols):
        r, c = divmod(j, cols)
        axes[r][c].axis("off")

    fig.suptitle(f"Epoch {epoch_num:03d} | Batch #{global_batch:06d}", fontsize=10)
    plt.tight_layout()
    out_file = os.path.join(save_dir, f"epoch_{epoch_num:03d}_batch_{global_batch:06d}.png")
    plt.savefig(out_file, dpi=120)
    plt.close(fig)

    state["saved"] += 1
    if state["saved"] == 1:
        print(f"[Plot Batch] Salvando plots de batch em: {os.path.abspath(save_dir)}")


def plot_train_gt(dataset, img_size, save_dir, epoch, num_samples=4):
    """Plota imagens e caixas Ground Truth do conjunto de treino."""
    os.makedirs(save_dir, exist_ok=True)
    total = min(num_samples, len(dataset))
    for i in range(total):
        img_tensor, target = dataset[i]
        img_np = tensor_to_display_image(img_tensor)

        gt_boxes = cxcywh_norm_to_xyxy_abs(target.get("boxes", torch.zeros((0, 4))), img_size)
        raw_lbls = target.get("class_labels", target.get("labels", torch.zeros((0,), dtype=torch.long)))
        gt_labels = raw_lbls.detach().cpu().tolist()

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img_np)
        for box, lbl in zip(gt_boxes, gt_labels):
            draw_box(ax, box, f"GT: {get_class_name(lbl)}", color="limegreen", linestyle="-")

        ax.set_title(f"TRAIN GT | Epoch {epoch:02d} | Sample {i} (boxes={len(gt_boxes)})", fontsize=9)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"ep{epoch:02d}_train_gt_{i:02d}.png"), dpi=140)
        plt.close(fig)


@torch.no_grad()
def evaluate_and_plot_test(model, test_loader, device, img_size, save_dir, epoch, num_samples=4, score_thresh=0.50):
    """Calcula loss no conjunto de teste e plota GT (verde) vs Predição DETR (vermelho)."""
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    total_test_loss = 0.0
    valid_batches = 0
    plotted = 0

    for batch in test_loader:
        if batch is None:
            continue

        pixel_values = batch["pixel_values"].to(device)
        labels = sanitize_detr_labels(batch["labels"], device)

        outputs = model(pixel_values=pixel_values, labels=labels)
        if torch.isfinite(outputs.loss):
            total_test_loss += outputs.loss.item()
            valid_batches += 1

        if plotted >= num_samples:
            continue

        logits_clean = torch.nan_to_num(outputs.logits, nan=0.0)
        boxes_clean = torch.nan_to_num(outputs.pred_boxes, nan=0.0)
        probs = logits_clean.softmax(-1)[..., :-1]
        scores, pred_labels = probs.max(-1)

        for b in range(pixel_values.size(0)):
            if plotted >= num_samples:
                break

            img_np = tensor_to_display_image(pixel_values[b])
            gt_boxes = cxcywh_norm_to_xyxy_abs(labels[b].get("boxes", torch.zeros((0, 4))), img_size)
            raw_gt_lbls = labels[b].get("class_labels", labels[b].get("labels", torch.zeros((0,), dtype=torch.long)))
            gt_labels = raw_gt_lbls.detach().cpu().tolist()

            keep = scores[b] >= score_thresh
            p_boxes = cxcywh_norm_to_xyxy_abs(boxes_clean[b][keep], img_size)
            p_scores = scores[b][keep].detach().cpu().tolist()
            p_labels = pred_labels[b][keep].detach().cpu().tolist()

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(img_np)

            for box, lbl in zip(gt_boxes, gt_labels):
                draw_box(ax, box, f"GT: {get_class_name(lbl)}", color="limegreen", linestyle="-")

            for box, sc, lbl in zip(p_boxes, p_scores, p_labels):
                draw_box(ax, box, f"Pred: {get_class_name(lbl)} ({sc:.2f})", color="crimson", linestyle="--")

            ax.set_title(
                f"TEST | Ep {epoch:02d} | Sample {plotted} | GT={len(gt_boxes)} | Pred={len(p_boxes)}",
                fontsize=8.5,
            )
            ax.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"ep{epoch:02d}_test_{plotted:02d}.png"), dpi=140)
            plt.close(fig)
            plotted += 1

    model.train()
    return total_test_loss / max(1, valid_batches)


def train():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plots_dir = os.path.join(args.out_dir, "plots")
    batch_plots_dir = os.path.join(plots_dir, "train_batches")
    os.makedirs(batch_plots_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_train_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="training",
        mode="detr",
        img_size=args.img_size,
    )
    raw_test_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="test",
        mode="detr",
        img_size=args.img_size,
    )

    if args.keep_unlabeled:
        train_dataset = raw_train_dataset
        test_dataset = raw_test_dataset
    else:
        train_dataset = filter_annotated_dataset(raw_train_dataset, split_name="training")
        test_dataset = filter_annotated_dataset(raw_test_dataset, split_name="test")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    id2label = {idx: name for idx, name in enumerate(MAMMO_CLASSES)}
    label2id = {name: idx for idx, name in enumerate(MAMMO_CLASSES)}

    model = DetrForObjectDetection.from_pretrained(
        "facebook/detr-resnet-50",
        num_labels=len(MAMMO_CLASSES),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    param_dicts = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.backbone_lr,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=1e-4)
    scheduler = build_scheduler(optimizer, total_epochs=args.epochs, warmup_epochs=args.warmup_epochs)

    best_test_loss = float("inf")
    batch_plot_state = {
        "batch_counter": 0,
        "saved": 0,
        "every_n": max(1, args.plot_every_n_batches),
        "max_plots": args.max_batch_plots,
    }

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        valid_steps = 0
        skipped_steps = 0
        ep_num = epoch + 1

        for batch in train_loader:
            if batch is None:
                skipped_steps += 1
                continue

            pixel_values = batch["pixel_values"].to(device)
            if not torch.isfinite(pixel_values).all():
                skipped_steps += 1
                continue

            labels = sanitize_detr_labels(batch["labels"], device)

            batch_plot_state["batch_counter"] += 1
            if batch_plot_state["batch_counter"] % batch_plot_state["every_n"] == 0:
                save_batch_annotations_plot(
                    pixel_values=pixel_values,
                    labels=labels,
                    img_size=args.img_size,
                    epoch_num=ep_num,
                    global_batch=batch_plot_state["batch_counter"],
                    save_dir=batch_plots_dir,
                    state=batch_plot_state,
                )

            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

            if not torch.isfinite(loss):
                skipped_steps += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)

            if has_nan_or_inf_grads(model):
                optimizer.zero_grad()
                skipped_steps += 1
                continue

            optimizer.step()
            total_loss += loss.item()
            valid_steps += 1

        scheduler.step()
        avg_train_loss = total_loss / max(1, valid_steps)
        torch.save(model.state_dict(), os.path.join(args.out_dir, f"detr_mammo_ep{ep_num:02d}.pt"))

        skip_info = f" | Skipped={skipped_steps}" if skipped_steps > 0 else ""
        if ep_num % args.plot_every == 0 or ep_num == 1 or ep_num == args.epochs:
            plot_train_gt(
                dataset=train_dataset,
                img_size=args.img_size,
                save_dir=os.path.join(plots_dir, "train_gt"),
                epoch=ep_num,
                num_samples=args.num_plot_samples,
            )
            avg_test_loss = evaluate_and_plot_test(
                model=model,
                test_loader=test_loader,
                device=device,
                img_size=args.img_size,
                save_dir=os.path.join(plots_dir, "test_pred_gt"),
                epoch=ep_num,
                num_samples=args.num_plot_samples,
                score_thresh=args.score_thresh,
            )
            if np.isfinite(avg_test_loss) and avg_test_loss < best_test_loss:
                best_test_loss = avg_test_loss
                torch.save(model.state_dict(), os.path.join(args.out_dir, "detr_mammo_best.pt"))
            print(
                f"[DETR VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | "
                f"Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}{skip_info}"
            )
        else:
            print(
                f"[DETR VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | "
                f"Train Loss: {avg_train_loss:.4f}{skip_info}"
            )

    print(f"[Plot Batch] Total salvo em '{batch_plots_dir}': {batch_plot_state['saved']} arquivos.")


if __name__ == "__main__":
    train()