import argparse
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
from torch.utils.data import DataLoader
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
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="checkpoints/faster_rcnn_mammo")
    parser.add_argument("--plot-every", type=int, default=5, help="Intervalo de épocas para salvar plots")
    parser.add_argument("--num-plot-samples", type=int, default=4, help="Qtd. de imagens plotadas por split")
    parser.add_argument("--score-thresh", type=float, default=0.30, help="Limiar de score para plotar no teste")
    return parser.parse_args()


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
        bbox=dict(boxstyle="round,pad=0.15", facecolor=color, edgecolor="none", alpha=0.8),
    )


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
    plotted = 0

    # Loss no Faster R-CNN é calculada com o modelo em modo train()
    model.train()
    for images, targets in test_loader:
        img_list = [img.to(device) for img in images]
        tgt_list = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(img_list, tgt_list)
        total_test_loss += sum(loss.item() for loss in loss_dict.values())

    # Inferência de caixas com o modelo em modo eval()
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
    return total_test_loss / max(1, len(test_loader))


def train():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plots_dir = os.path.join(args.out_dir, "plots")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="training",
        mode="faster_rcnn",
        img_size=args.img_size,
    )
    test_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="test",
        mode="faster_rcnn",
        img_size=args.img_size,
    )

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += losses.item()

        scheduler.step()
        avg_loss = total_loss / max(1, len(train_loader))
        ep_num = epoch + 1
        torch.save(
            model.state_dict(),
            os.path.join(args.out_dir, f"faster_rcnn_mammo_ep{ep_num:02d}.pt"),
        )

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
            print(
                f"[Faster R-CNN VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | "
                f"Train Loss: {avg_loss:.4f} | Test Loss: {avg_test_loss:.4f}"
            )
        else:
            print(f"[Faster R-CNN VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | Loss: {avg_loss:.4f}")


if __name__ == "__main__":
    train()