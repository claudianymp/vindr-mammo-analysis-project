import argparse
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
from torch.utils.data import DataLoader, Subset
from datasets.vindr_mammo import VinDrMammoDataset, MAMMO_CLASSES
from models.faster_rcnn import build_faster_rcnn


def collate_fn(batch):
    return tuple(zip(*batch))


def parse_args():
    parser = argparse.ArgumentParser(description="Treinamento Faster R-CNN no VinDr-Mammo")
    parser.add_argument("--img-dir", type=str, default="data/vindr-mammo/images_png")
    parser.add_argument("--csv-path", type=str, default="data/vindr-mammo/finding_annotations.csv")
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backbone-lr", type=float, default=0.0001)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="checkpoints/faster_rcnn_mammo")
    parser.add_argument(
        "--keep-unlabeled",
        action="store_true",
        help="Se ativado, mantém imagens sem marcação válida no treino e teste",
    )
    parser.add_argument("--plot-every", type=int, default=5, help="Intervalo de épocas para salvar plots")
    parser.add_argument("--num-plot-samples", type=int, default=4, help="Qtd. de imagens plotadas por split")
    parser.add_argument("--score-thresh", type=float, default=0.50, help="Limiar de score para plotar no teste")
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


def has_valid_xyxy_boxes(target):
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
    """Filtra o dataset mantendo apenas amostras com pelo menos uma anotação válida."""
    valid_indices = []
    skipped = 0

    for idx in range(len(dataset)):
        sample = dataset[idx]
        if sample is None or len(sample) < 2:
            skipped += 1
            continue
        _, target = sample[0], sample[1]
        if has_valid_xyxy_boxes(target):
            valid_indices.append(idx)
        else:
            skipped += 1

    print(
        f"[Filtro {split_name}] Mantidas: {len(valid_indices)} | "
        f"Ignoradas (sem marcação): {skipped} | Total original: {len(dataset)}"
    )
    return Subset(dataset, valid_indices)


def has_non_finite_grads(model):
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return True
    return False


def tensor_to_display_image(img_tensor):
    """Converte tensor [C, H, W] ([0, 1] ou normalizado ImageNet) para numpy [H, W, 3] em [0, 1]."""
    img = img_tensor.detach().cpu().float()
    if img.min() < 0.0 or img.max() > 1.0:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=img.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=img.dtype).view(3, 1, 1)
        img = img * std + mean
    img = img.clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def get_class_name(cls_idx, one_based=True):
    idx = int(cls_idx) - (1 if one_based else 0)
    if 0 <= idx < len(MAMMO_CLASSES):
        return MAMMO_CLASSES[idx]
    return f"cls_{int(cls_idx)}"


def draw_box(ax, box, label_text, color, linestyle="-"):
    xmin, ymin, xmax, ymax = [float(v) for v in box]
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
        label_text,
        color="white",
        fontsize=7.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor=color, edgecolor="none", alpha=0.85),
    )


def save_batch_annotations_plot(images, targets, epoch_num: int, global_batch: int, save_dir: str, state: dict):
    """Plota todas as imagens e caixas Ground Truth do batch atual em uma grade."""
    if state["max_plots"] > 0 and state["saved"] >= state["max_plots"]:
        return

    b_size = len(images)
    if b_size == 0:
        return

    os.makedirs(save_dir, exist_ok=True)
    cols = min(2, b_size)
    rows = (b_size + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 6.0 * rows), squeeze=False)

    for i, (img_tensor, tgt) in enumerate(zip(images, targets)):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        img_np = tensor_to_display_image(img_tensor)
        ax.imshow(img_np)

        gt_boxes = tgt.get("boxes", torch.zeros((0, 4))).detach().cpu().tolist()
        gt_labels = tgt.get("labels", torch.zeros((0,), dtype=torch.long)).detach().cpu().tolist()

        for box, lbl in zip(gt_boxes, gt_labels):
            draw_box(
                ax,
                box,
                f"GT: {get_class_name(lbl, one_based=True)}",
                color="limegreen",
                linestyle="-",
            )

        img_id = tgt.get("image_id", i)
        if isinstance(img_id, torch.Tensor):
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


def plot_train_gt(dataset, save_dir, epoch, num_samples=4):
    """Plota imagens e caixas Ground Truth do conjunto de treino."""
    os.makedirs(save_dir, exist_ok=True)
    total = min(num_samples, len(dataset))
    for i in range(total):
        img_tensor, target = dataset[i]
        img_np = tensor_to_display_image(img_tensor)

        gt_boxes = target.get("boxes", torch.zeros((0, 4))).detach().cpu().tolist()
        gt_labels = target.get("labels", torch.zeros((0,), dtype=torch.long)).detach().cpu().tolist()

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img_np)
        for box, lbl in zip(gt_boxes, gt_labels):
            draw_box(ax, box, f"GT: {get_class_name(lbl, one_based=True)}", color="limegreen", linestyle="-")

        ax.set_title(f"TRAIN GT | Epoch {epoch:02d} | Sample {i} (boxes={len(gt_boxes)})", fontsize=9)
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"ep{epoch:02d}_train_gt_{i:02d}.png"), dpi=140)
        plt.close(fig)


@torch.no_grad()
def evaluate_and_plot_test(model, test_loader, device, save_dir, epoch, num_samples=4, score_thresh=0.30):
    """Calcula test loss e salva plots comparando GT (verde) e Predições (vermelho) no teste."""
    os.makedirs(save_dir, exist_ok=True)
    total_test_loss = 0.0
    valid_batches = 0
    plotted = 0

    model.train()
    for images, targets in test_loader:
        img_list = [img.to(device) for img in images]
        tgt_list = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(img_list, tgt_list)
        batch_loss = sum(loss.item() for loss in loss_dict.values())
        if torch.isfinite(torch.tensor(batch_loss)):
            total_test_loss += batch_loss
            valid_batches += 1

    model.eval()
    for images, targets in test_loader:
        if plotted >= num_samples:
            break

        img_list = [img.to(device) for img in images]
        outputs = model(img_list)

        for img_tensor, tgt, out in zip(images, targets, outputs):
            if plotted >= num_samples:
                break

            img_np = tensor_to_display_image(img_tensor)
            gt_boxes = tgt.get("boxes", torch.zeros((0, 4))).detach().cpu().tolist()
            gt_labels = tgt.get("labels", torch.zeros((0,), dtype=torch.long)).detach().cpu().tolist()

            keep = out["scores"] >= score_thresh
            p_boxes = out["boxes"][keep].detach().cpu().tolist()
            p_scores = out["scores"][keep].detach().cpu().tolist()
            p_labels = out["labels"][keep].detach().cpu().tolist()

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(img_np)

            for box, lbl in zip(gt_boxes, gt_labels):
                draw_box(ax, box, f"GT: {get_class_name(lbl, one_based=True)}", color="limegreen", linestyle="-")

            for box, sc, lbl in zip(p_boxes, p_scores, p_labels):
                draw_box(
                    ax,
                    box,
                    f"Pred: {get_class_name(lbl, one_based=True)} ({sc:.2f})",
                    color="crimson",
                    linestyle="--",
                )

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
        mode="faster_rcnn",
        img_size=args.img_size,
    )
    raw_test_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="test",
        mode="faster_rcnn",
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

    model = build_faster_rcnn(
        num_foreground_classes=len(MAMMO_CLASSES),
        min_size=args.img_size,
        max_size=args.img_size,
    ).to(device)

    param_groups = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.backbone_lr,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=1e-4)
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

        for images, targets in train_loader:
            batch_plot_state["batch_counter"] += 1
            if batch_plot_state["batch_counter"] % batch_plot_state["every_n"] == 0:
                save_batch_annotations_plot(
                    images=images,
                    targets=targets,
                    epoch_num=ep_num,
                    global_batch=batch_plot_state["batch_counter"],
                    save_dir=batch_plots_dir,
                    state=batch_plot_state,
                )

            img_list = [img.to(device) for img in images]
            tgt_list = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(img_list, tgt_list)
            losses = sum(loss for loss in loss_dict.values())

            if not torch.isfinite(losses):
                skipped_steps += 1
                continue

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            if has_non_finite_grads(model):
                optimizer.zero_grad()
                skipped_steps += 1
                continue

            optimizer.step()
            total_loss += losses.item()
            valid_steps += 1

        scheduler.step()
        avg_loss = total_loss / max(1, valid_steps)
        torch.save(
            model.state_dict(),
            os.path.join(args.out_dir, f"faster_rcnn_mammo_ep{ep_num:02d}.pt"),
        )

        skip_info = f" | Skipped={skipped_steps}" if skipped_steps > 0 else ""
        if ep_num % args.plot_every == 0 or ep_num == 1 or ep_num == args.epochs:
            plot_train_gt(
                dataset=train_dataset,
                save_dir=os.path.join(plots_dir, "train_gt"),
                epoch=ep_num,
                num_samples=args.num_plot_samples,
            )
            avg_test_loss = evaluate_and_plot_test(
                model=model,
                test_loader=test_loader,
                device=device,
                save_dir=os.path.join(plots_dir, "test_pred_gt"),
                epoch=ep_num,
                num_samples=args.num_plot_samples,
                score_thresh=args.score_thresh,
            )
            if torch.isfinite(torch.tensor(avg_test_loss)) and avg_test_loss < best_test_loss:
                best_test_loss = avg_test_loss
                torch.save(model.state_dict(), os.path.join(args.out_dir, "faster_rcnn_mammo_best.pt"))
            print(
                f"[Faster R-CNN VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | "
                f"Train Loss: {avg_loss:.4f} | Test Loss: {avg_test_loss:.4f}{skip_info}"
            )
        else:
            print(
                f"[Faster R-CNN VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | "
                f"Loss: {avg_loss:.4f}{skip_info}"
            )

    print(f"[Plot Batch] Total salvo em '{batch_plots_dir}': {batch_plot_state['saved']} arquivos.")


if __name__ == "__main__":
    train()