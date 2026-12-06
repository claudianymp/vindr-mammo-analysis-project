import argparse
import ast
import os
import random
import shutil
import pandas as pd
from PIL import Image
import yaml

from datasets.vindr_mammo import MAMMO_CLASSES

VALID_EXTS = {".png"}
NO_FINDING_LABELS = {"no finding", "nofinding", "no_finding", "no-finding"}


def build_image_index(img_dirs):
    """Indexa {stem_sem_extensao: caminho_completo} recursivamente em um ou mais diretórios."""
    index = {}
    for img_dir in img_dirs:
        if not img_dir or not os.path.exists(img_dir):
            continue
        for root, _, files in os.walk(img_dir):
            for fname in files:
                stem, ext = os.path.splitext(fname)
                if ext.lower() in VALID_EXTS and stem not in index:
                    index[stem] = os.path.join(root, fname)
    return index


def create_symlink_or_copy(src, dst):
    if os.path.exists(dst) or os.path.islink(dst):
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy2(src, dst)


def get_group_key(row):
    """Retorna chave de agrupamento para evitar data leakage entre imagens do mesmo exame."""
    for col in ["study_id", "patient_id"]:
        if col in row and pd.notna(row[col]) and str(row[col]).strip():
            return str(row[col]).strip()
    img_id = os.path.splitext(str(row["image_id"]).strip())[0]
    return img_id.split("_")[0]


def assign_four_way_splits(df, seed=42):
    """
    Atribui 'train' (70%), 'val' (10%), 'calibration' (10%) e 'test' (10%) por grupo (exame/paciente).
    Se o CSV já contiver split='test', preserva esse subconjunto em 'test' e divide o restante
    em 70% train / 10% val / 10% calibration (proporção 7 : 1 : 1 do total).
    """
    work_df = df.copy()
    work_df["_group"] = work_df.apply(get_group_key, axis=1)
    work_df["_split_norm"] = (
        work_df["split"].astype(str).str.strip().str.lower()
        if "split" in work_df.columns
        else ""
    )

    has_explicit_test = work_df["_split_norm"].isin(["test"]).any()
    rng = random.Random(seed)

    if has_explicit_test:
        test_groups = set(work_df.loc[work_df["_split_norm"] == "test", "_group"].unique())
        non_test_df = work_df[~work_df["_group"].isin(test_groups)]
        rem_groups = sorted(non_test_df["_group"].unique())
        rng.shuffle(rem_groups)

        n_rem = len(rem_groups)
        n_train = int(round(n_rem * (7.0 / 9.0)))
        n_val = int(round(n_rem * (1.0 / 9.0)))
        n_train = min(n_train, n_rem)
        n_val = min(n_val, max(0, n_rem - n_train))

        group_to_split = {}
        for g in rem_groups[:n_train]:
            group_to_split[g] = "train"
        for g in rem_groups[n_train : n_train + n_val]:
            group_to_split[g] = "val"
        for g in rem_groups[n_train + n_val :]:
            group_to_split[g] = "calibration"
        for g in test_groups:
            group_to_split[g] = "test"
    else:
        all_groups = sorted(work_df["_group"].unique())
        rng.shuffle(all_groups)

        n = len(all_groups)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.10))
        n_calib = int(round(n * 0.10))

        n_train = min(n_train, n)
        n_val = min(n_val, max(0, n - n_train))
        n_calib = min(n_calib, max(0, n - n_train - n_val))

        group_to_split = {}
        for g in all_groups[:n_train]:
            group_to_split[g] = "train"
        for g in all_groups[n_train : n_train + n_val]:
            group_to_split[g] = "val"
        for g in all_groups[n_train + n_val : n_train + n_val + n_calib]:
            group_to_split[g] = "calibration"
        for g in all_groups[n_train + n_val + n_calib :]:
            group_to_split[g] = "test"

    work_df["target_split"] = work_df["_group"].map(group_to_split)
    return work_df


def parse_categories(raw_cats):
    if pd.isna(raw_cats):
        return []
    if isinstance(raw_cats, list):
        return raw_cats
    if isinstance(raw_cats, str):
        s = raw_cats.strip()
        if s.startswith("["):
            try:
                parsed = ast.literal_eval(s)
                return parsed if isinstance(parsed, list) else [parsed]
            except (ValueError, SyntaxError):
                pass
        return [s] if s else []
    return [raw_cats]


def is_no_finding(cat):
    return str(cat).strip().lower() in NO_FINDING_LABELS


def export_vindr_mammo_yolo(
    img_dir,
    csv_path,
    out_dir,
    test_img_dir=None,
    test_csv_path=None,
    seed=42,
):
    active_classes = [c for c in MAMMO_CLASSES if not is_no_finding(c)]
    class_to_idx = {c: i for i, c in enumerate(active_classes)}

    df = pd.read_csv(csv_path)

    if test_csv_path and os.path.exists(test_csv_path):
        test_df = pd.read_csv(test_csv_path)
        test_df["split"] = "test"
        df = pd.concat([df, test_df], ignore_index=True)

    df = assign_four_way_splits(df, seed=seed)

    img_index = build_image_index([img_dir, test_img_dir])
    print(f"[INFO] Imagens indexadas no disco: {len(img_index)}")

    use_resized = all(
        col in df.columns
        for col in ["resized_xmin", "resized_ymin", "resized_xmax", "resized_ymax"]
    )
    c_xmin = "resized_xmin" if use_resized else "xmin"
    c_ymin = "resized_ymin" if use_resized else "ymin"
    c_xmax = "resized_xmax" if use_resized else "xmax"
    c_ymax = "resized_ymax" if use_resized else "ymax"
    print(f"[INFO] Usando colunas de coordenadas: {c_xmin}, {c_ymin}, {c_xmax}, {c_ymax}")

    splits_order = ["train", "val", "calibration", "test"]
    split_counts = {}
    discarded_no_finding_or_empty = 0

    for yolo_split in splits_order:
        sub_df = df[df["target_split"] == yolo_split]
        os.makedirs(os.path.join(out_dir, "images", yolo_split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", yolo_split), exist_ok=True)

        exported_count = 0
        missing_count = 0
        skipped_unannotated = 0

        for image_id, records in sub_df.groupby("image_id"):
            stem = os.path.splitext(str(image_id).strip())[0]
            src_img = img_index.get(stem)
            if src_img is None:
                missing_count += 1
                continue

            with Image.open(src_img) as im:
                orig_w, orig_h = im.size

            lines = []
            for _, row in records.iterrows():
                cats = parse_categories(row.get("finding_categories"))
                for cat in cats:
                    if is_no_finding(cat) or cat not in class_to_idx:
                        continue
                    if (
                        pd.notna(row.get(c_xmin))
                        and pd.notna(row.get(c_ymin))
                        and pd.notna(row.get(c_xmax))
                        and pd.notna(row.get(c_ymax))
                    ):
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

            # Descarta qualquer imagem sem marcação válida ("No Finding" ou sem bbox)
            if not lines:
                skipped_unannotated += 1
                discarded_no_finding_or_empty += 1
                continue

            ext = os.path.splitext(src_img)[1].lower()
            dst_img = os.path.join(out_dir, "images", yolo_split, f"{stem}{ext}")
            create_symlink_or_copy(src_img, dst_img)

            label_path = os.path.join(out_dir, "labels", yolo_split, f"{stem}.txt")
            with open(label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

            exported_count += 1

        split_counts[yolo_split] = exported_count
        print(
            f"[SPLIT '{yolo_split}'] Exportadas: {exported_count} | "
            f"Descartadas (No Finding / sem marcação): {skipped_unannotated} | "
            f"Não encontradas no disco: {missing_count}"
        )

    total_exp = sum(split_counts.values())
    if total_exp > 0:
        pcts = {k: (v / total_exp) * 100.0 for k, v in split_counts.items()}
        print(
            "[RESUMO %] "
            + " | ".join(f"{k}: {pcts[k]:.1f}% ({split_counts[k]})" for k in splits_order)
        )
    print(f"[INFO] Total geral descartado (No Finding / sem marcação): {discarded_no_finding_or_empty}")

    yaml_path = os.path.join(out_dir, "vindr_mammo.yaml")
    yaml_data = {
        "path": os.path.abspath(out_dir),
        "train": "images/train",
        "val": "images/val",
        "calibration": "images/calibration",
        "test": "images/test",
        "nc": len(active_classes),
        "names": {i: name for i, name in enumerate(active_classes)},
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_data, f, sort_keys=False)

    print(f"[OK] Dataset VinDr-Mammo YOLO (apenas anotadas) gerado em: {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Converte VinDr-Mammo para YOLO (70/10/10/10) descartando No Finding / sem marcação"
    )
    parser.add_argument("--dataset", required=True, choices=["mammo"])
    parser.add_argument("--img-dir", required=True)
    parser.add_argument("--csv-path", required=True)
    parser.add_argument("--test-img-dir", default=None)
    parser.add_argument("--test-csv-path", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    if args.dataset == "mammo":
        export_vindr_mammo_yolo(
            img_dir=args.img_dir,
            csv_path=args.csv_path,
            out_dir=args.out_dir,
            test_img_dir=args.test_img_dir,
            test_csv_path=args.test_csv_path,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Dataset desconhecido: {args.dataset}")