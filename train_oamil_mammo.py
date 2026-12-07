import argparse
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from datasets.vindr_mammo import VinDrMammoDataset, MAMMO_CLASSES
from models.oamil_net import OAMILNet


def oamil_loss(
    bag_logits,
    inst_logits=None,
    att_scores=None,
    bag_labels=None,
    inst_weight=0.4,
    attn_weight=0.05,
    top_k_ratio=0.02,
):
    """Loss multi-label para OAMILNet: BCE no bag + top-k nas instâncias + entropia da atenção."""
    targets = bag_labels.float()
    loss_bag = F.binary_cross_entropy_with_logits(bag_logits.float(), targets)

    loss_inst = torch.zeros((), device=bag_logits.device, dtype=torch.float32)
    if inst_logits is not None and inst_weight > 0.0:
        _, n_inst, _ = inst_logits.shape
        k = max(1, int(round(n_inst * top_k_ratio)))
        top_inst_logits, _ = torch.topk(inst_logits.float(), k=k, dim=1)
        loss_inst = F.binary_cross_entropy_with_logits(top_inst_logits.mean(dim=1), targets)

    loss_attn = torch.zeros((), device=bag_logits.device, dtype=torch.float32)
    if att_scores is not None and attn_weight > 0.0:
        att = att_scores.float().clamp(min=1e-6)
        att_norm = att / att.sum(dim=1, keepdim=True).clamp(min=1e-6)
        loss_attn = -(att_norm * torch.log(att_norm)).sum(dim=1).mean()

    total_loss = loss_bag + inst_weight * loss_inst + attn_weight * loss_attn
    metrics = {
        "loss": total_loss.detach(),
        "loss_bag": loss_bag.detach(),
        "loss_inst": loss_inst.detach(),
        "loss_attn": loss_attn.detach(),
    }
    return total_loss, metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Treinamento OA-MIL no VinDr-Mammo")
    parser.add_argument("--img-dir", type=str, default="data/vindr-mammo/images_png")
    parser.add_argument("--csv-path", type=str, default="data/vindr-mammo/finding_annotations.csv")
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backbone-lr", type=float, default=0.0001)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--inst-weight", type=float, default=0.4)
    parser.add_argument("--attn-weight", type=float, default=0.05)
    parser.add_argument("--top-k-ratio", type=float, default=0.02)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--keep-unlabeled",
        action="store_true",
        help="Se ativado, mantém imagens sem marcação no treino e teste",
    )
    parser.add_argument("--eval-every", type=int, default=5, help="Intervalo de épocas para avaliação e plots")
    parser.add_argument("--num-plot-samples", type=int, default=4, help="Qtd. de mapas de atenção salvos")
    parser.add_argument("--out-dir", type=str, default="checkpoints/oamil_mammo")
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


def has_annotation(bag_labels, extra_info=None):
    """Retorna True se a imagem tiver ao menos um rótulo positivo ou caixa anotada."""
    has_pos_bag = False
    if torch.is_tensor(bag_labels) and bag_labels.numel() > 0:
        has_pos_bag = bool((bag_labels.float() > 0.5).any().item())
    elif isinstance(bag_labels, (list, tuple, np.ndarray)) and len(bag_labels) > 0:
        has_pos_bag = bool((np.asarray(bag_labels, dtype=np.float32) > 0.5).any())

    has_boxes = False
    if isinstance(extra_info, dict) and "boxes" in extra_info:
        raw_b = extra_info["boxes"]
        if torch.is_tensor(raw_b) and raw_b.numel() > 0:
            has_boxes = True
        elif isinstance(raw_b, (list, tuple, np.ndarray)) and len(raw_b) > 0:
            has_boxes = True

    return has_pos_bag or has_boxes


def filter_annotated_dataset(dataset, split_name=""):
    """Filtra o dataset mantendo apenas amostras com marcação."""
    valid_indices = []
    skipped = 0

    for idx in range(len(dataset)):
        sample = dataset[idx]
        if sample is None or len(sample) < 2:
            skipped += 1
            continue
        bag_labels = sample[1]
        extra_info = sample[2] if len(sample) >= 3 else None
        if has_annotation(bag_labels, extra_info):
            valid_indices.append(idx)
        else:
            skipped += 1

    print(
        f"[Filtro {split_name}] Mantidas: {len(valid_indices)} | "
        f"Ignoradas (sem marcação): {skipped} | Total original: {len(dataset)}"
    )
    return Subset(dataset, valid_indices)


def unpack_model_output(outputs):
    """Compatível com retorno de 4 itens (com grid_shape) ou 3 itens."""
    if len(outputs) == 4:
        return outputs
    bag_logits, inst_logits, att_scores = outputs
    n_inst = att_scores.shape[1]
    side = int(round(n_inst ** 0.5))
    return bag_logits, inst_logits, att_scores, (side, side)


def compute_loss(bag_logits, inst_logits, att_scores, bag_labels, args):
    """Compatível com oamil_loss atualizada (retorna loss, metrics) ou original (retorna loss)."""
    try:
        res = oamil_loss(
            bag_logits,
            inst_logits,
            att_scores,
            bag_labels,
            inst_weight=args.inst_weight,
            attn_weight=args.attn_weight,
            top_k_ratio=args.top_k_ratio,
        )
    except TypeError:
        res = oamil_loss(bag_logits, inst_logits, att_scores, bag_labels, inst_weight=args.inst_weight)

    if isinstance(res, tuple):
        return res[0], res[1]
    return res, {"loss": res.detach()}


def tensor_to_display_image(img_tensor):
    img = img_tensor.detach().cpu().float()
    if img.min() < 0.0 or img.max() > 1.0:
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=img.dtype).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=img.dtype).view(3, 1, 1)
        img = img * std + mean
    return img.clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def get_class_name(cls_idx):
    idx = int(cls_idx)
    if 0 <= idx < len(MAMMO_CLASSES):
        return MAMMO_CLASSES[idx]
    return f"cls_{idx}"


def draw_box(ax, box, label_text, color="limegreen", linestyle="-"):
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


def save_batch_annotations_plot(imgs, bag_labels, extra_info, epoch_num: int, global_batch: int, save_dir: str, state: dict):
    """Plota as imagens do batch com os rótulos multi-label (bag_labels) e caixas GT (se disponíveis)."""
    if state["max_plots"] > 0 and state["saved"] >= state["max_plots"]:
        return

    b_size = imgs.size(0)
    if b_size == 0:
        return

    os.makedirs(save_dir, exist_ok=True)
    cols = min(2, b_size)
    rows = (b_size + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6.0 * cols, 6.0 * rows), squeeze=False)

    bag_cpu = bag_labels.detach().cpu()

    for i in range(b_size):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        img_np = tensor_to_display_image(imgs[i])
        h_img, w_img = img_np.shape[:2]
        ax.imshow(img_np)

        # Classes positivas no vetor multi-label bag_labels
        pos_indices = torch.where(bag_cpu[i] > 0.5)[0].tolist()
        active_names = [get_class_name(idx) for idx in pos_indices]
        labels_str = ", ".join(active_names) if active_names else "No finding"

        # Extrai caixas caso o 3º item do DataLoader traga dicionário/lista com boxes
        boxes_list = []
        box_cls_list = []
        if isinstance(extra_info, dict) and "boxes" in extra_info:
            raw_b = extra_info["boxes"][i]
            raw_l = extra_info.get("labels", extra_info.get("class_labels", [None] * b_size))[i]
            if torch.is_tensor(raw_b) and raw_b.numel() > 0:
                boxes_list = raw_b.detach().cpu().tolist()
                box_cls_list = raw_l.detach().cpu().tolist() if torch.is_tensor(raw_l) else [0] * len(boxes_list)
        elif isinstance(extra_info, (list, tuple)) and len(extra_info) == b_size and isinstance(extra_info[i], dict):
            raw_b = extra_info[i].get("boxes")
            raw_l = extra_info[i].get("labels", extra_info[i].get("class_labels"))
            if torch.is_tensor(raw_b) and raw_b.numel() > 0:
                boxes_list = raw_b.detach().cpu().tolist()
                box_cls_list = raw_l.detach().cpu().tolist() if torch.is_tensor(raw_l) else [0] * len(boxes_list)

        for box, cls_idx in zip(boxes_list, box_cls_list):
            # Se vier normalizado [0, 1] em xyxy, converte para pixels
            if max(box) <= 1.0 + 1e-4:
                box = [box[0] * w_img, box[1] * h_img, box[2] * w_img, box[3] * h_img]
            draw_box(ax, box, f"GT: {get_class_name(cls_idx)}", color="limegreen", linestyle="-")

        # Banner com os rótulos de nível de imagem (bag_labels) no topo esquerdo
        ax.text(
            8,
            18,
            f"Bag GT: {labels_str}",
            color="white",
            fontsize=8.0,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="seagreen" if active_names else "dimgray",
                edgecolor="none",
                alpha=0.88,
            ),
        )

        extra_title = f" | boxes={len(boxes_list)}" if boxes_list else ""
        ax.set_title(f"Item {i} | {labels_str}{extra_title}", fontsize=8.5)
        ax.axis("off")

    for j in range(b_size, rows * cols):
        r, c = divmod(j, cols)
        axes[r][c].axis("off")

    fig.suptitle(f"OA-MIL | Epoch {epoch_num:03d} | Batch #{global_batch:06d}", fontsize=10)
    plt.tight_layout()
    out_file = os.path.join(save_dir, f"epoch_{epoch_num:03d}_batch_{global_batch:06d}.png")
    plt.savefig(out_file, dpi=120)
    plt.close(fig)

    state["saved"] += 1
    if state["saved"] == 1:
        print(f"[Plot Batch] Salvando plots de batch em: {os.path.abspath(save_dir)}")


@torch.no_grad()
def save_attention_plots(imgs, bag_logits, att_scores, grid_shape, save_dir, epoch, num_samples=4):
    os.makedirs(save_dir, exist_ok=True)
    h_grid, w_grid = grid_shape
    batch_size, _, h_img, w_img = imgs.shape

    probs = torch.sigmoid(bag_logits)
    top_scores, top_classes = probs.max(dim=-1)

    att_grid = att_scores.transpose(1, 2).reshape(batch_size, -1, h_grid, w_grid)
    att_up = F.interpolate(att_grid.float(), size=(h_img, w_img), mode="bilinear", align_corners=False)

    for i in range(min(num_samples, batch_size)):
        cls_idx = int(top_classes[i].item())
        score_val = float(top_scores[i].item())
        cls_name = MAMMO_CLASSES[cls_idx] if 0 <= cls_idx < len(MAMMO_CLASSES) else f"cls_{cls_idx}"

        img_np = tensor_to_display_image(imgs[i])
        hm = att_up[i, cls_idx].detach().cpu().numpy()
        hm_min, hm_max = hm.min(), hm.max()
        hm_norm = (hm - hm_min) / (hm_max - hm_min) if hm_max > hm_min else np.zeros_like(hm)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        axes[0].imshow(img_np)
        axes[0].set_title(f"Imagem ({w_img}x{h_img})", fontsize=9)
        axes[0].axis("off")

        axes[1].imshow(img_np)
        axes[1].imshow(hm_norm, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        axes[1].set_title(f"OA-MIL Attn | {cls_name} (p={score_val:.2f})", fontsize=9)
        axes[1].axis("off")

        plt.suptitle(f"Epoch {epoch:02d} | Sample {i:02d}", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"ep{epoch:02d}_attn_{i:02d}_{cls_name}.png"), dpi=140)
        plt.close(fig)


@torch.no_grad()
def evaluate(model, test_loader, device, args, plots_dir, epoch, use_amp, amp_dtype):
    model.eval()
    total_loss = 0.0
    steps = 0
    all_probs = []
    all_targets = []
    plotted = False

    for imgs, bag_labels, _ in test_loader:
        imgs = imgs.to(device, non_blocking=True)
        bag_labels = bag_labels.to(device, non_blocking=True).float()

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            bag_logits, inst_logits, att_scores, grid_shape = unpack_model_output(model(imgs))
            loss, _ = compute_loss(bag_logits, inst_logits, att_scores, bag_labels, args)

        if torch.isfinite(loss):
            total_loss += loss.item()
            steps += 1

        all_probs.append(torch.sigmoid(bag_logits).float().cpu().numpy())
        all_targets.append(bag_labels.cpu().numpy())

        if not plotted:
            save_attention_plots(
                imgs=imgs,
                bag_logits=bag_logits,
                att_scores=att_scores,
                grid_shape=grid_shape,
                save_dir=plots_dir,
                epoch=epoch,
                num_samples=args.num_plot_samples,
            )
            plotted = True

    avg_loss = total_loss / max(1, steps)
    probs_np = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, len(MAMMO_CLASSES)))
    targets_np = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0, len(MAMMO_CLASSES)))

    aurocs, pr_aucs = [], []
    for c in range(targets_np.shape[1]):
        if np.unique(targets_np[:, c]).size > 1:
            aurocs.append(roc_auc_score(targets_np[:, c], probs_np[:, c]))
            pr_aucs.append(average_precision_score(targets_np[:, c], probs_np[:, c]))

    macro_auroc = float(np.mean(aurocs)) if aurocs else float("nan")
    macro_prauc = float(np.mean(pr_aucs)) if pr_aucs else float("nan")
    return avg_loss, macro_auroc, macro_prauc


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
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_iters,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_iters],
    )


def train():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    plots_dir = os.path.join(args.out_dir, "plots", "attn_maps")
    batch_plots_dir = os.path.join(args.out_dir, "plots", "train_batches")
    os.makedirs(batch_plots_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    raw_train_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="training",
        mode="oamil",
        img_size=args.img_size,
    )
    raw_test_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="test",
        mode="oamil",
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
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = OAMILNet(num_classes=len(MAMMO_CLASSES)).to(device)
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad],
            "lr": args.backbone_lr,
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=1e-4)
    scheduler = build_scheduler(optimizer, total_epochs=args.epochs, warmup_epochs=args.warmup_epochs)

    best_score = -float("inf")
    batch_plot_state = {
        "batch_counter": 0,
        "saved": 0,
        "every_n": max(1, args.plot_every_n_batches),
        "max_plots": args.max_batch_plots,
    }

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_bag = 0.0
        total_inst = 0.0
        valid_steps = 0
        ep_num = epoch + 1

        for imgs, bag_labels, extra_info in train_loader:
            batch_plot_state["batch_counter"] += 1
            if batch_plot_state["batch_counter"] % batch_plot_state["every_n"] == 0:
                save_batch_annotations_plot(
                    imgs=imgs,
                    bag_labels=bag_labels,
                    extra_info=extra_info,
                    epoch_num=ep_num,
                    global_batch=batch_plot_state["batch_counter"],
                    save_dir=batch_plots_dir,
                    state=batch_plot_state,
                )

            imgs = imgs.to(device, non_blocking=True)
            bag_labels = bag_labels.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                bag_logits, inst_logits, att_scores, _ = unpack_model_output(model(imgs))
                loss, step_metrics = compute_loss(bag_logits, inst_logits, att_scores, bag_labels, args)

            if not torch.isfinite(loss):
                continue

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            if "loss_bag" in step_metrics:
                total_bag += step_metrics["loss_bag"].item()
            if "loss_inst" in step_metrics:
                total_inst += step_metrics["loss_inst"].item()
            valid_steps += 1

        scheduler.step()
        denom = max(1, valid_steps)
        avg_loss = total_loss / denom
        detail = (
            f" (bag={total_bag / denom:.4f}, inst={total_inst / denom:.4f})"
            if total_bag > 0.0
            else ""
        )

        torch.save(model.state_dict(), os.path.join(args.out_dir, f"oamil_mammo_ep{ep_num:02d}.pt"))

        if ep_num % args.eval_every == 0 or ep_num == 1 or ep_num == args.epochs:
            val_loss, macro_auroc, macro_prauc = evaluate(
                model=model,
                test_loader=test_loader,
                device=device,
                args=args,
                plots_dir=plots_dir,
                epoch=ep_num,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            print(
                f"[OA-MIL VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | "
                f"Train Loss: {avg_loss:.4f}{detail} | "
                f"Test Loss: {val_loss:.4f} | AUROC: {macro_auroc:.4f} | PR-AUC: {macro_prauc:.4f}"
            )
            score = macro_auroc if np.isfinite(macro_auroc) else -val_loss
            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), os.path.join(args.out_dir, "oamil_mammo_best.pt"))
        else:
            print(f"[OA-MIL VinDr-Mammo] Epoch {ep_num:02d}/{args.epochs:02d} | Train Loss: {avg_loss:.4f}{detail}")

    print(f"[Plot Batch] Total salvo em '{batch_plots_dir}': {batch_plot_state['saved']} arquivos.")


if __name__ == "__main__":
    train()