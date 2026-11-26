import argparse
import os
import torch
from torch.utils.data import DataLoader
from datasets.vindr_mammo import VinDrMammoDataset, MAMMO_CLASSES
from models.oamil_net import OAMILNet, oamil_loss


def parse_args():
    parser = argparse.ArgumentParser(description="Treinamento OA-MIL no VinDr-Mammo")
    parser.add_argument("--img-dir", type=str, default="data/vindr-mammo/images_png")
    parser.add_argument("--csv-path", type=str, default="data/vindr-mammo/finding_annotations.csv")
    parser.add_argument("--img-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="checkpoints/oamil_mammo")
    return parser.parse_args()


def train():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = VinDrMammoDataset(
        img_dir=args.img_dir,
        csv_path=args.csv_path,
        split="training",
        mode="oamil",
        img_size=args.img_size,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    model = OAMILNet(num_classes=len(MAMMO_CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for imgs, bag_labels, _ in train_loader:
            imgs, bag_labels = imgs.to(device), bag_labels.to(device)

            bag_logits, inst_logits, att_scores = model(imgs)
            loss = oamil_loss(bag_logits, inst_logits, att_scores, bag_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        print(f"[OA-MIL VinDr-Mammo] Epoch {epoch+1:02d}/{args.epochs:02d} | Loss: {avg_loss:.4f}")
        torch.save(model.state_dict(), os.path.join(args.out_dir, f"oamil_mammo_ep{epoch+1:02d}.pt"))


if __name__ == "__main__":
    train()
