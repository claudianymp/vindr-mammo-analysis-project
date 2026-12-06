import ast
import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF

MAMMO_CLASSES = [
    "Mass",
    "Suspicious Calcification",
    "Asymmetry",
    "Focal Asymmetry",
    "Global Asymmetry",
    "Architectural Distortion",
    "Skin Thickening",
    "Skin Retraction",
    "Nipple Retraction",
    "Suspicious Lymph Node",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(MAMMO_CLASSES)}


class VinDrMammoDataset(Dataset):
    def __init__(self, img_dir, csv_path, split="training", mode="detr", img_size=1024):
        self.img_dir = img_dir
        self.mode = mode
        self.img_size = img_size

        df = pd.read_csv(csv_path, low_memory=False)
        if "split" in df.columns and split is not None:
            df = df[df["split"] == split].reset_index(drop=True)

        self.df = df
        self.use_resized_cols = all(
            col in df.columns
            for col in ["resized_xmin", "resized_ymin", "resized_xmax", "resized_ymax"]
        )
        self.image_ids = df["image_id"].unique().tolist()
        self.grouped = df.groupby("image_id")

    def __len__(self):
        return len(self.image_ids)

    def _resolve_image_path(self, image_id):
        fname = str(image_id).strip()
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            fname = f"{fname}.png"
        return os.path.join(self.img_dir, fname)

    def _load_image(self, image_id, normalize=True):
        path = self._resolve_image_path(image_id)
        img = Image.open(path).convert("RGB")
        orig_w, orig_h = img.size
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        tensor_img = TF.to_tensor(img)
        if normalize:
            tensor_img = TF.normalize(
                tensor_img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            )
        return tensor_img, orig_w, orig_h

    def _parse_categories(self, raw_cats):
        if isinstance(raw_cats, str) and raw_cats.startswith("["):
            return ast.literal_eval(raw_cats)
        return [raw_cats]

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        records = self.grouped.get_group(image_id)
        normalize = self.mode != "faster_rcnn"
        img, orig_w, orig_h = self._load_image(image_id, normalize=normalize)

        c_xmin = "resized_xmin" if self.use_resized_cols else "xmin"
        c_ymin = "resized_ymin" if self.use_resized_cols else "ymin"
        c_xmax = "resized_xmax" if self.use_resized_cols else "xmax"
        c_ymax = "resized_ymax" if self.use_resized_cols else "ymax"

        norm_cxcywh_boxes, abs_xyxy_boxes, labels = [], [], []
        scale_x = self.img_size / orig_w
        scale_y = self.img_size / orig_h

        for _, row in records.iterrows():
            cats = self._parse_categories(row["finding_categories"])
            for cat in cats:
                if cat in CLASS_TO_IDX and pd.notna(row[c_xmin]):
                    xmin_n = max(0.0, float(row[c_xmin]) / orig_w)
                    ymin_n = max(0.0, float(row[c_ymin]) / orig_h)
                    xmax_n = min(1.0, float(row[c_xmax]) / orig_w)
                    ymax_n = min(1.0, float(row[c_ymax]) / orig_h)

                    if xmax_n > xmin_n and ymax_n > ymin_n:
                        cx = (xmin_n + xmax_n) / 2.0
                        cy = (ymin_n + ymax_n) / 2.0
                        w = xmax_n - xmin_n
                        h = ymax_n - ymin_n
                        norm_cxcywh_boxes.append([cx, cy, w, h])

                        abs_xyxy_boxes.append([
                            max(0.0, float(row[c_xmin]) * scale_x),
                            max(0.0, float(row[c_ymin]) * scale_y),
                            min(float(self.img_size), float(row[c_xmax]) * scale_x),
                            min(float(self.img_size), float(row[c_ymax]) * scale_y),
                        ])
                        labels.append(CLASS_TO_IDX[cat])

        if self.mode == "detr":
            target = {
                "boxes": torch.tensor(norm_cxcywh_boxes, dtype=torch.float32).reshape(-1, 4),
                "class_labels": torch.tensor(labels, dtype=torch.int64),
                "image_id": torch.tensor([idx]),
            }
            return img, target

        if self.mode == "faster_rcnn":
            frcnn_labels = [l + 1 for l in labels]
            target = {
                "boxes": torch.tensor(abs_xyxy_boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(frcnn_labels, dtype=torch.int64),
                "image_id": torch.tensor([idx]),
            }
            return img, target

        if self.mode == "oamil":
            bag_label = torch.zeros(len(MAMMO_CLASSES), dtype=torch.float32)
            for label_idx in labels:
                bag_label[label_idx] = 1.0
            return img, bag_label, image_id

        raise ValueError(f"Modo desconhecido: {self.mode}. Use 'detr', 'faster_rcnn' ou 'oamil'.")