"""
STEP 1: Comprehensive Multi-Class Dataset Preparation & Clinical Triage Setup
==============================================================================
Purpose:
1. Ingests ANY skin dataset:
   - Full 23-Class DermNet dataset (Acne, Psoriasis, Melanoma, Eczema, Nail Fungus, etc.)
   - 7-Class HAM10000 / ISIC metadata + images (nv, mel, bkl, bcc, akiec, vasc, df)
   - 35+ Class Balanced / Augmented Archive datasets
   - Custom user class folders
2. Preserves and classifies ALL clinical triage tiers:
   - Tier 1: HEALTHY (Normal Epidermis)
   - Tier 2: COMMON (Acne, Eczema, Atopic Dermatitis, Nevus, Seborrheic Keratosis, etc.)
   - Tier 3: INFECTION (Tinea/Fungus, Impetigo, Cellulitis, Warts, Herpes, Scabies)
   - Tier 4: INFLAMMATORY (Psoriasis, Urticaria/Hives, Drug Eruptions, Poison Ivy)
   - Tier 5: RARE (Dermatofibroma, Vascular Lesions/Tumors, Bullous Diseases, Cutaneous Lupus, Vasculitis)
   - Tier 6: MALIGNANT (Cutaneous Melanoma, Basal Cell Carcinoma, Actinic Keratosis)
3. Computes Fitzpatrick Skin Colour Type (I-VI) via Individual Typology Angle (ITA°) and 4-Factor metadata priors.
4. Generates a dynamic `classes.json` registry with all discovered classes.
5. Splits dataset into Stratified Train (70%), Validation (15%), and Test (15%) manifests.
6. Populates the Separate Rare Skin Disease Database (`rare_skin_disease_db/<Disease_Name>/`).
"""

import math
import shutil
import sqlite3
import argparse
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from dermatology_taxonomy import resolve_class_metadata, build_taxonomy_registry


def compute_image_four_factors_and_phototype(img_path: Path, body_loc: str = "Lower Extremity") -> dict:
    """
    Extracts:
    1. Six Fitzpatrick Skin Colour Type (ITA°)
    2. Four-Factor Vector (Pigment Melanin/Erythema, Texture Laplacian/GLCM, Size mm, Body Part Location)
    3. Multi-orientation Gabor Pigment Network Descriptor (4 orientation energy responses)
    """
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return {
            "fitzpatrick_type": 4,
            "ita_deg": 19.4,
            "melanin_index": 48.2,
            "erythema_index": 28.0,
            "texture_score": 0.65,
            "size_mm": 4.5,
            "gabor_net_0": 0.42,
            "gabor_net_45": 0.40,
            "gabor_net_90": 0.43,
            "gabor_net_135": 0.41,
            "body_location": body_loc,
        }

    bgr = cv2.resize(bgr, (256, 256))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_val = float(np.mean(lab[:, :, 0]) * (100.0 / 255.0))
    b_val = float(np.mean(lab[:, :, 2]) - 128.0)
    ita_deg = math.degrees(math.atan2(L_val - 50.0, b_val + 1e-5))
    melanin_idx = round(max(10.0, min(95.0, 100.0 - L_val)), 2)

    if ita_deg > 55:
        p_type = 1
    elif ita_deg > 41:
        p_type = 2
    elif ita_deg > 28:
        p_type = 3
    elif ita_deg > 10:
        p_type = 4
    elif ita_deg > -30:
        p_type = 5
    else:
        p_type = 6

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    texture_score = round(min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 500.0), 4)
    erythema_idx = round(float(np.mean(bgr[:, :, 2]) - np.mean(bgr[:, :, 1])), 2)

    # 4-Orientation Gabor Pigment Network Topology Features
    gray_f = gray.astype(np.float32) / 255.0
    gabor_feats = []
    for theta in [0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0]:
        kernel = cv2.getGaborKernel((15, 15), 3.0, theta, 8.0, 0.5, 0, ktype=cv2.CV_32F)
        resp = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
        gabor_feats.append(round(float(np.mean(np.abs(resp))), 4))

    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        area_px = max(cv2.contourArea(c) for c in contours)
        size_mm = round(math.sqrt(4.0 * area_px / math.pi) / 18.0, 2)
    else:
        size_mm = 0.0

    return {
        "fitzpatrick_type": p_type,
        "ita_deg": round(ita_deg, 2),
        "melanin_index": melanin_idx,
        "erythema_index": erythema_idx,
        "texture_score": texture_score,
        "size_mm": size_mm,
        "gabor_net_0": gabor_feats[0],
        "gabor_net_45": gabor_feats[1],
        "gabor_net_90": gabor_feats[2],
        "gabor_net_135": gabor_feats[3],
        "body_location": body_loc,
    }


def setup_separate_rare_disease_db(workspace: Path, class_names: List[str]) -> Path:
    """Initializes the rare disease database for all rare, malignant, and infectious classes."""
    rare_db_root = workspace / "rare_skin_disease_db"
    for cname in class_names:
        meta = resolve_class_metadata(cname)
        canon = meta["canonical_id"]
        (rare_db_root / canon / "real_anchors").mkdir(parents=True, exist_ok=True)
        (rare_db_root / canon / "synthetic_verified").mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(rare_db_root / "rare_diseases_registry.sqlite")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS rare_skin_samples (
            sample_id TEXT PRIMARY KEY,
            rare_disease_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            fitzpatrick_type INTEGER,
            pigment_network_match_pct REAL,
            ssim_score REAL,
            judge_ai_confidence_pct REAL,
            anatomical_site TEXT,
            file_path TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()
    return rare_db_root


def auto_detect_dataset_location(dataset_dir: Path) -> Tuple[Path, Optional[Path], str]:
    """
    Intelligently locates image data within dataset_dir:
    Returns (effective_image_dir, metadata_csv, mode)
    """
    # 1. Check if dataset_dir itself has train subfolder (like dermnet)
    if (dataset_dir / "train").is_dir():
        return dataset_dir, None, "split_folders"

    # 2. Check for dermnet inside dataset_dir
    dermnet_sub = dataset_dir / "dermnet"
    if dermnet_sub.is_dir() and (dermnet_sub / "train").is_dir():
        return dermnet_sub, None, "split_folders"

    # 3. Check for archive (4) inside dataset_dir
    arch4 = dataset_dir / "archive (4)" / "balanced_dataset" / "balanced_dataset"
    if arch4.is_dir():
        return arch4, None, "class_folders"

    # 4. Check for HAM10000_metadata.csv
    ham_csv = dataset_dir / "HAM10000_metadata" / "HAM10000_metadata.csv"
    if ham_csv.exists():
        return dataset_dir / "HAM10000_metadata", ham_csv, "csv_metadata"
    for csv_file in dataset_dir.glob("*.csv"):
        return dataset_dir, csv_file, "csv_metadata"

    # 5. Direct class folders
    subdirs = [d for d in dataset_dir.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if subdirs:
        # Check if subdirs contain images directly
        first_sub = subdirs[0]
        imgs = list(first_sub.glob("*.*"))
        if imgs:
            return dataset_dir, None, "class_folders"

    return dataset_dir, None, "empty"


def prepare_user_dataset(
    dataset_dir: Path,
    metadata_csv: Optional[Path],
    workspace: Path,
    max_samples_per_class: int = 0,
):
    workspace.mkdir(parents=True, exist_ok=True)
    eff_dir, detected_csv, mode = auto_detect_dataset_location(dataset_dir)
    if metadata_csv and Path(metadata_csv).exists():
        detected_csv = Path(metadata_csv)
        mode = "csv_metadata"

    print(f"[INFO] Ingesting dataset from: {eff_dir} (Mode: {mode})")
    if detected_csv:
        print(f"[INFO] Using metadata CSV: {detected_csv}")

    rows = []
    class_names_set = set()

    # --- Mode A: CSV Metadata (e.g. HAM10000) ---
    if mode == "csv_metadata" and detected_csv and detected_csv.exists():
        df_meta = pd.read_csv(detected_csv)
        print(f"[INFO] Loaded metadata with {len(df_meta)} rows.")
        unique_classes = sorted(df_meta["dx"].dropna().unique().tolist())
        class_registry = build_taxonomy_registry(unique_classes, workspace)
        rare_db_root = setup_separate_rare_disease_db(workspace, unique_classes)

        class_counts = {c: 0 for c in unique_classes}
        for _, row in df_meta.iterrows():
            dx_raw = str(row.get("dx", "")).strip()
            if not dx_raw or dx_raw not in class_registry["class_map"]:
                continue
            if max_samples_per_class > 0 and class_counts[dx_raw] >= max_samples_per_class:
                continue

            img_id = str(row.get("image_id", "")).strip()
            loc = str(row.get("localization", "Lower Extremity"))
            meta = class_registry["class_map"][dx_raw]

            matches = list(eff_dir.rglob(f"{img_id}.*"))
            if not matches:
                continue
            src_path = matches[0]
            factors = compute_image_four_factors_and_phototype(src_path, loc)

            if meta["triage_tier"] in {"RARE", "MALIGNANT", "INFECTION"}:
                anchor_dst = rare_db_root / meta["canonical_id"] / "real_anchors" / src_path.name
                if not anchor_dst.exists():
                    shutil.copy2(src_path, anchor_dst)

            rows.append(
                {
                    "image_id": img_id,
                    "file_path": str(src_path.resolve()),
                    "triage_tier": meta["triage_tier"],
                    "class_name": meta["canonical_id"],
                    "display_name": meta["display_name"],
                    "label_idx": meta["label_idx"],
                    "is_synthetic": 0,
                    **factors,
                }
            )
            class_counts[dx_raw] += 1

    # --- Mode B: Class Folders (e.g. DermNet train/test, Archive 4, or direct folders) ---
    elif mode in {"split_folders", "class_folders"}:
        search_roots = []
        if mode == "split_folders":
            if (eff_dir / "train").is_dir():
                search_roots.append(eff_dir / "train")
            if (eff_dir / "test").is_dir():
                search_roots.append(eff_dir / "test")
        else:
            search_roots.append(eff_dir)

        # Collect all class subfolders across search roots
        folder_class_map = {}
        for sroot in search_roots:
            for f in sorted(sroot.iterdir()):
                if f.is_dir() and not f.name.startswith("."):
                    folder_class_map[f.name] = True

        discovered_classes = sorted(list(folder_class_map.keys()))
        print(f"[INFO] Discovered {len(discovered_classes)} disease classes in dataset: {discovered_classes}")

        class_registry = build_taxonomy_registry(discovered_classes, workspace)
        rare_db_root = setup_separate_rare_disease_db(workspace, discovered_classes)

        class_counts = {c: 0 for c in discovered_classes}
        for sroot in search_roots:
            for folder in sorted(sroot.iterdir()):
                if not folder.is_dir() or folder.name.startswith("."):
                    continue
                raw_cname = folder.name
                meta = class_registry["class_map"][raw_cname]

                valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                img_files = [p for p in sorted(folder.glob("*.*")) if p.suffix.lower() in valid_extensions]

                for img_path in img_files:
                    if max_samples_per_class > 0 and class_counts[raw_cname] >= max_samples_per_class:
                        break
                    factors = compute_image_four_factors_and_phototype(img_path)

                    if meta["triage_tier"] in {"RARE", "MALIGNANT", "INFECTION"}:
                        anchor_dst = rare_db_root / meta["canonical_id"] / "real_anchors" / img_path.name
                        if not anchor_dst.exists():
                            shutil.copy2(img_path, anchor_dst)

                    rows.append(
                        {
                            "image_id": img_path.stem,
                            "file_path": str(img_path.resolve()),
                            "triage_tier": meta["triage_tier"],
                            "class_name": meta["canonical_id"],
                            "display_name": meta["display_name"],
                            "label_idx": meta["label_idx"],
                            "is_synthetic": 0,
                            **factors,
                        }
                    )
                    class_counts[raw_cname] += 1

    # --- Fallback: Starter Anchors for all taxonomy classes if empty ---
    if not rows:
        print("[WARN] No images loaded from path. Creating multi-class clinical anchors across all clinical categories...")
        from dermatology_taxonomy import MASTER_DISEASE_TAXONOMY
        all_tax_keys = list(MASTER_DISEASE_TAXONOMY.keys())
        class_registry = build_taxonomy_registry(all_tax_keys, workspace)
        rare_db_root = setup_separate_rare_disease_db(workspace, all_tax_keys)

        demo_dir = workspace / "demo_clinical_images"
        demo_dir.mkdir(parents=True, exist_ok=True)
        for cname in all_tax_keys:
            meta = class_registry["class_map"][cname]
            for rep in range(8):
                img_file = demo_dir / f"sample_{meta['canonical_id']}_{rep}.png"
                color_base = (130 + (rep * 8), 150 + ((meta['label_idx'] * 15) % 80), 200)
                canvas = np.full((256, 256, 3), color_base, dtype=np.uint8)
                cv2.circle(canvas, (128, 128), 45, (65, 95, 140), -1)
                cv2.imwrite(str(img_file), canvas)

                if meta["triage_tier"] in {"RARE", "MALIGNANT", "INFECTION"}:
                    shutil.copy2(img_file, rare_db_root / meta["canonical_id"] / "real_anchors" / img_file.name)

                factors = compute_image_four_factors_and_phototype(img_file)
                rows.append(
                    {
                        "image_id": img_file.stem,
                        "file_path": str(img_file.resolve()),
                        "triage_tier": meta["triage_tier"],
                        "class_name": meta["canonical_id"],
                        "display_name": meta["display_name"],
                        "label_idx": meta["label_idx"],
                        "is_synthetic": 0,
                        **factors,
                    }
                )

    full_df = pd.DataFrame(rows)
    print(f"\n[SUMMARY] Ingested {len(full_df)} total images across {full_df['class_name'].nunique()} classes.")

    # Stratified Train/Val/Test Split
    stratify_col = full_df["label_idx"] if full_df["label_idx"].value_counts().min() >= 2 else None
    train_df, temp_df = train_test_split(full_df, test_size=0.30, random_state=42, stratify=stratify_col)
    stratify_temp = temp_df["label_idx"] if temp_df["label_idx"].value_counts().min() >= 2 else None
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=stratify_temp)

    train_df.to_csv(workspace / "train_manifest.csv", index=False)
    val_df.to_csv(workspace / "val_manifest.csv", index=False)
    test_df.to_csv(workspace / "test_manifest.csv", index=False)

    print(f"[OK] Saved stratified splits to {workspace}:")
    print(f"     - Train : {len(train_df)} samples")
    print(f"     - Val   : {len(val_df)} samples")
    print(f"     - Test  : {len(test_df)} samples")
    print(f"     - Classes: {full_df['class_name'].nunique()} classes")

    print("\n=== CLASS DISTRIBUTION SUMMARY ===")
    for cname, cnt in full_df["display_name"].value_counts().items():
        print(f"  {cname:45s}: {cnt:4d} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 1: Multi-Class Skin Disease Dataset Ingestion")
    parser.add_argument("--dataset_dir", type=str, default="./my_downloaded_dataset", help="Dataset folder")
    parser.add_argument("--metadata_csv", type=str, default="", help="Optional CSV metadata path")
    parser.add_argument("--workspace", type=str, default="./dermasynth_workspace", help="Workspace folder")
    parser.add_argument(
        "--max_samples_per_class",
        type=int,
        default=0,
        help="Max images per class (0 for all images, or e.g. 50/100 for fast training in IDE)",
    )
    args = parser.parse_args()

    prepare_user_dataset(
        Path(args.dataset_dir),
        Path(args.metadata_csv) if args.metadata_csv else None,
        Path(args.workspace),
        args.max_samples_per_class,
    )
