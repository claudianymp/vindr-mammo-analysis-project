import argparse
import ast
import os
import random
import shutil
import pandas as pd
from PIL import Image
import yaml

from datasets.vindr_mammo import MAMMO_CLASSES

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def build_image_index(img_dir):
    """Indexa {stem_sem_extensao: caminho_completo} recursivamente."""
    index = {}
    for root, _, files in os.walk(img_dir):
        for fname in files:
            stem, ext = os.path.splitext(fname)
            if ext.lower() in VALID_EXTS:
                index[stem] = os.path.join(root, fname)
    return index


def create_symlink_or_copy(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def export_vindr_mammo_yolo(img_dir, csv_path, out_dir):
    class_to_idx = {c: i for i, c in enumerate(MAMMO_CLASSES)}
    df = pd.read_csv(csv_path)

    img_index = build_image_index(img_dir)
    print(f"[INFO] Imagens encontradas em '{img_dir}': {len(img_index)}")

    use_resized = all(
        col in df.columns
        for col in ["resized_xmin", "resized_ymin", "resized_xmax", "resized_ymax"]
    )
    c_xmin = "resized_xmin" if use_resized else "xmin"
    c_ymin = "resized_ymin" if use_resized else "ymin"
    c_xmax = "resized_xmax" if use_resized else "xmax"
    c_ymax = "resized_ymax" if use_resized else "ymax"
    print(f"[INFO] Usando colunas de coordenadas: {c_xmin}, {c_ymin}, {c_xmax}, {c_ymax}")

    split_groups = {
        "train": df[df["split"].isin(["training", "train"])],
        "val": df[df["split"].isin(["test", "val", "validation"])],
    }

    for yolo_split, sub_df in split_groups.items():
        os.makedirs(os.path.join(out_dir, "images", yolo_split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", yolo_split), exist_ok=True)

        exported_count = 0
        missing_count = 0

        for image_id, records in sub_df.groupby("image_id"):
            # Remove .png caso image_id no CSV já tenha extensão
            stem = os.path.splitext(str(image_id).strip())[0]
            src_img = img_index.get(stem)
            if src_img is None:
                missing_count += 1
                continue

            ext = os.path.splitext(src_img)[1].lower()
            dst_img = os.path.join(out_dir, "images", yolo_split, f"{stem}{ext}")
            create_symlink_or_copy(src_img, dst_img)

            with Image.open(src_img) as im:
                orig_w, orig_h = im.size

            lines = []
            for _, row in records.iterrows():
                raw_cats = row["finding_categories"]
                cats = (
                    ast.literal_eval(raw_cats)
                    if isinstance(raw_cats, str) and raw_cats.startswith("[")
                    else [raw_cats]
                )
                for cat in cats:
                    if cat in class_to_idx and pd.notna(row[c_xmin]):
                        xmin = max(0.0, float(row[c_xmin]) / orig_w)
                        ymin = max(0.0, float(row[c_ymin]) / orig_h)
                        xmax = min(1.0, float(row[c_xmax]) / orig_w)
                        ymax = min(1.0, float(row[c_ymax]) / orig_h)
                        if xmax > xmin and ymax > ymin:
                            cx = (xmin + xmax) / 2.0
                            cy = (ymin + ymax) / 2.0
                            w = xmax - xmin
                            h = ymax - ymin
                            lines.append(f"{class_to_idx[cat]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            label_path = os.path.join(out_dir, "labels", yolo_split, f"{stem}.txt")
            with open(label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            exported_count += 1

        print(
            f"[SPLIT '{yolo_split}'] Exportadas: {exported_count} imagens | "
            f"Não encontradas no disco: {missing_count}"
        )

    yaml_path = os.path.join(out_dir, "vindr_mammo.yaml")
    yaml_data = {
        "path": os.path.abspath(out_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": len(MAMMO_CLASSES),
        "names": {i: name for i, name in enumerate(MAMMO_CLASSES)},
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_data, f, sort_keys=False)

    print(f"[OK] Dataset VinDr-Mammo YOLO gerado em: {yaml_path}")
    return yaml_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Converte VinDr-Mammo para formato YOLO")
    parser.add_argument("--dataset", required=True, choices=["mammo"])
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--csv-path", required=True)
    parser.add_argument("--test-img-dir", default=None)
    parser.add_argument("--test-csv-path", default=None)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    if args.dataset == "mammo":
        export_vindr_mammo_yolo(args.img_dir, args.csv_path, args.out_dir)
    else:
        raise ValueError(f"Dataset desconhecido: {args.dataset}")

        