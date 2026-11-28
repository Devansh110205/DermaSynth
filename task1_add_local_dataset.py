"""
TASK 1: Ingest Downloaded Dataset & Initialize Multi-Class Rare Skin Disease Database
=====================================================================================
Purpose:
1. Reads your downloaded skin dataset from `./my_downloaded_dataset`
   - Supports DermNet (23 classes)
   - Supports HAM10000 / ISIC CSV metadata + image folders (7 classes)
   - Supports Balanced / Augmented Archive folders (35+ classes)
   - Supports custom folder structures
2. Explicitly categorizes and preserves all clinical triage tiers:
   - Tier 1: HEALTHY (Normal Epidermis)
   - Tier 2: COMMON (Acne, Eczema, Dermatitis, Nevus, Seborrheic Keratoses)
   - Tier 3: INFECTION (Tinea/Fungus, Impetigo, Cellulitis, Warts, Herpes, Scabies)
   - Tier 4: INFLAMMATORY (Psoriasis, Urticaria/Hives, Drug Eruptions, Poison Ivy)
   - Tier 5: RARE (Dermatofibroma DF, Vascular Lesions, Bullous, Cutaneous Lupus, Vasculitis)
   - Tier 6: MALIGNANT (Melanoma MEL, Basal Cell Carcinoma BCC, Actinic Keratosis)
3. Creates a separate database directory structure (`rare_skin_disease_db/<Disease_Name>/`)
   with `real_anchors/` and `synthetic_verified/` subfolders plus a SQLite registry
   where real ground-truth anchors and verified synthetic rare disease images are stored by disease name.
"""

import shutil
import sqlite3
import argparse
from pathlib import Path
import pandas as pd
from PIL import Image

from dermatology_taxonomy import resolve_class_metadata, build_taxonomy_registry
from step1_dataset_preparation import auto_detect_dataset_location, compute_image_four_factors_and_phototype


def init_separate_rare_disease_database(workspace_root: Path, class_names: list) -> Path:
    """
    Creates a dedicated, separate database folder and SQLite registry
    organized under the canonical name of each skin problem & disease.
    """
    rare_db_root = workspace_root / "rare_skin_disease_db"
    for cname in class_names:
        meta = resolve_class_metadata(cname)
        canon = meta["canonical_id"]
        (rare_db_root / canon / "real_anchors").mkdir(parents=True, exist_ok=True)
        (rare_db_root / canon / "synthetic_verified").mkdir(parents=True, exist_ok=True)

    db_path = rare_db_root / "rare_diseases_registry.sqlite"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS rare_skin_samples (
            sample_id TEXT PRIMARY KEY,
            rare_disease_name TEXT NOT NULL,
            source_type TEXT NOT NULL, -- 'REAL_BIOPSY_ANCHOR' or 'SYNTHETIC_VERIFIED'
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
    print(f"[OK] Multi-Class Rare Skin Disease Database initialized at: {rare_db_root}")
    return rare_db_root


def ingest_downloaded_dataset(
    dataset_dir: Path,
    metadata_csv: Path | None,
    output_root: Path,
    max_samples_per_class: int = 0,
):
    """
    Ingests images from your downloaded dataset, registers real disease anchors for
    synthetic comparison, and reports class imbalance statistics across ALL classes.
    """
    eff_dir, detected_csv, mode = auto_detect_dataset_location(dataset_dir)
    if metadata_csv and Path(metadata_csv).exists():
        detected_csv = Path(metadata_csv)
        mode = "csv_metadata"

    print(f"[INFO] Ingesting dataset from: {eff_dir} (Mode: {mode})")

    records = []
    unified_dir = output_root / "unified_training_dataset"
    unified_dir.mkdir(parents=True, exist_ok=True)

    # Mode A: CSV Metadata provided
    if mode == "csv_metadata" and detected_csv and detected_csv.exists():
        df = pd.read_csv(detected_csv)
        unique_classes = sorted(df["dx"].dropna().unique().tolist())
        class_registry = build_taxonomy_registry(unique_classes, output_root)
        rare_db_root = init_separate_rare_disease_database(output_root, unique_classes)
        db_path = rare_db_root / "rare_diseases_registry.sqlite"
        conn = sqlite3.connect(db_path)

        class_counts = {c: 0 for c in unique_classes}
        for _, row in df.iterrows():
            dx_raw = str(row.get("dx", "")).strip()
            if not dx_raw or dx_raw not in class_registry["class_map"]:
                continue
            if max_samples_per_class > 0 and class_counts[dx_raw] >= max_samples_per_class:
                continue

            img_id = str(row.get("image_id", "")).strip()
            localization = str(row.get("localization", "Lower Extremity"))
            age = int(row.get("age", 34)) if pd.notna(row.get("age", 34)) else 34
            meta = class_registry["class_map"][dx_raw]

            candidates = list(eff_dir.rglob(f"{img_id}.*"))
            if not candidates:
                continue
            src_img = candidates[0]
            dest_folder = unified_dir / meta["canonical_id"]
            dest_folder.mkdir(parents=True, exist_ok=True)
            dest_path = dest_folder / src_img.name
            if not dest_path.exists():
                shutil.copy2(src_img, dest_path)

            if meta["triage_tier"] in {"RARE", "MALIGNANT", "INFECTION"}:
                anchor_dest = rare_db_root / meta["canonical_id"] / "real_anchors" / src_img.name
                if not anchor_dest.exists():
                    shutil.copy2(src_img, anchor_dest)

                conn.execute(
                    """
                    INSERT OR REPLACE INTO rare_skin_samples
                    (sample_id, rare_disease_name, source_type, fitzpatrick_type,
                     pigment_network_match_pct, ssim_score, judge_ai_confidence_pct, anatomical_site, file_path)
                    VALUES (?, ?, 'REAL_BIOPSY_ANCHOR', 4, 100.0, 1.0, 100.0, ?, ?)
                    """,
                    (img_id, meta["canonical_id"], localization, str(anchor_dest)),
                )

            records.append(
                {
                    "image_id": img_id,
                    "triage_tier": meta["triage_tier"],
                    "class_name": meta["canonical_id"],
                    "display_name": meta["display_name"],
                    "label_idx": meta["label_idx"],
                    "localization": localization,
                    "age": age,
                    "file_path": str(dest_path),
                }
            )
            class_counts[dx_raw] += 1

        conn.commit()
        conn.close()

    # Mode B: Subfolder-per-class (DermNet, Archive 4, or custom)
    else:
        search_roots = []
        if mode == "split_folders":
            if (eff_dir / "train").is_dir():
                search_roots.append(eff_dir / "train")
            if (eff_dir / "test").is_dir():
                search_roots.append(eff_dir / "test")
        else:
            search_roots.append(eff_dir)

        folder_class_map = {}
        for sroot in search_roots:
            for f in sorted(sroot.iterdir()):
                if f.is_dir() and not f.name.startswith("."):
                    folder_class_map[f.name] = True

        discovered_classes = sorted(list(folder_class_map.keys()))
        class_registry = build_taxonomy_registry(discovered_classes, output_root)
        rare_db_root = init_separate_rare_disease_database(output_root, discovered_classes)
        db_path = rare_db_root / "rare_diseases_registry.sqlite"
        conn = sqlite3.connect(db_path)

        class_counts = {c: 0 for c in discovered_classes}
        for sroot in search_roots:
            for class_folder in sorted(sroot.iterdir()):
                if not class_folder.is_dir() or class_folder.name.startswith("."):
                    continue
                raw_cname = class_folder.name
                meta = class_registry["class_map"][raw_cname]
                dest_folder = unified_dir / meta["canonical_id"]
                dest_folder.mkdir(parents=True, exist_ok=True)

                valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                for img_file in sorted(class_folder.glob("*.*")):
                    if img_file.suffix.lower() not in valid_exts:
                        continue
                    if max_samples_per_class > 0 and class_counts[raw_cname] >= max_samples_per_class:
                        break

                    dest_path = dest_folder / img_file.name
                    if not dest_path.exists():
                        shutil.copy2(img_file, dest_path)

                    if meta["triage_tier"] in {"RARE", "MALIGNANT", "INFECTION"}:
                        anchor_dest = rare_db_root / meta["canonical_id"] / "real_anchors" / img_file.name
                        if not anchor_dest.exists():
                            shutil.copy2(img_file, anchor_dest)

                        conn.execute(
                            """
                            INSERT OR REPLACE INTO rare_skin_samples
                            (sample_id, rare_disease_name, source_type, fitzpatrick_type,
                             pigment_network_match_pct, ssim_score, judge_ai_confidence_pct, anatomical_site, file_path)
                            VALUES (?, ?, 'REAL_BIOPSY_ANCHOR', 4, 100.0, 1.0, 100.0, 'clinical_intake', ?)
                            """,
                            (img_file.stem, meta["canonical_id"], str(anchor_dest)),
                        )

                    records.append(
                        {
                            "image_id": img_file.stem,
                            "triage_tier": meta["triage_tier"],
                            "class_name": meta["canonical_id"],
                            "display_name": meta["display_name"],
                            "label_idx": meta["label_idx"],
                            "localization": "clinical_intake",
                            "age": 34,
                            "file_path": str(dest_path),
                        }
                    )
                    class_counts[raw_cname] += 1

        conn.commit()
        conn.close()

    summary_df = pd.DataFrame(records)
    manifest_csv = output_root / "ingested_dataset_manifest.csv"
    summary_df.to_csv(manifest_csv, index=False)

    print(f"\n[SUMMARY] Ingested {len(summary_df)} valid clinical images across {summary_df['class_name'].nunique()} classes into: {manifest_csv}")
    if not summary_df.empty:
        print("\n=== CLASS DISTRIBUTION & CLINICAL TRIAGE AUDIT ===")
        counts = summary_df.groupby(["triage_tier", "display_name"]).size()
        print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1: Ingest downloaded skin dataset into DermaSynth-Clinic")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="./my_downloaded_dataset",
        help="Path to your downloaded images folder",
    )
    parser.add_argument(
        "--metadata_csv",
        type=str,
        default="",
        help="Optional path to metadata CSV",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="./dermasynth_workspace",
        help="Destination directory for unified dataset",
    )
    parser.add_argument(
        "--max_samples_per_class",
        type=int,
        default=0,
        help="Max images per class (0 for all, e.g. 50/100 for fast local testing)",
    )
    args = parser.parse_args()

    ingest_downloaded_dataset(
        Path(args.dataset_dir),
        Path(args.metadata_csv) if args.metadata_csv else None,
        Path(args.output_root),
        args.max_samples_per_class,
    )
