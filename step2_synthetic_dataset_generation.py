"""
STEP 2: Multi-Class Synthetic Generator & Class Imbalance Balancing Engine
===========================================================================
Purpose:
1. Reads real clinical training anchors from `train_manifest.csv`.
2. Generates synthetic variants across all 6 Fitzpatrick skin colour types (I-VI) using:
   - OpenCV Canny Edge Structural Lock (prevents geometric border hallucinations)
   - Geodesic Spherical Linear Interpolation (Latent Slerp)
3. Evaluates synthetic quality via Gabor pigment network matching and Judge AI confidence gate.
4. Stores verified samples in `rare_skin_disease_db/<Disease_Name>/` and produces
   balanced `train_augmented_manifest.csv` for Step 3 training.
5. Supports augmenting ANY class in the dataset or all imbalanced/rare classes automatically.
"""

import argparse
from pathlib import Path
from typing import List, Optional
import pandas as pd
import cv2

from task3_synthetic_rare_generator import synthesize_rare_disease_across_6_tones
from dermatology_taxonomy import resolve_class_metadata


def augment_rare_classes_for_training(
    workspace: Path,
    target_class: Optional[str] = None,
    all_imbalanced: bool = False,
    judge_threshold: float = 90.0,
    max_anchors_per_class: int = 15,
):
    train_csv = workspace / "train_manifest.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"Run step1_dataset_preparation.py first. Missing: {train_csv}")

    train_df = pd.read_csv(train_csv)

    if all_imbalanced or not target_class:
        # Automatically detect classes with triage tier RARE, MALIGNANT, or INFECTION, or bottom 30% sample count
        mean_count = train_df["class_name"].value_counts().median()
        rare_classes = []
        for cname, cnt in train_df["class_name"].value_counts().items():
            meta = resolve_class_metadata(cname)
            if meta["triage_tier"] in {"RARE", "MALIGNANT", "INFECTION"} or cnt < mean_count:
                rare_classes.append(cname)
        if not rare_classes:
            rare_classes = list(train_df["class_name"].unique())[:3]
    else:
        rare_classes = [target_class]

    print(f"[INFO] Augmenting classes: {rare_classes}")
    new_synthetic_rows = []

    for r_class in rare_classes:
        rare_anchors = train_df[train_df["class_name"] == r_class]
        if rare_anchors.empty:
            # Try by display name or substring
            matches = [c for c in train_df["class_name"].unique() if r_class.lower() in c.lower()]
            if matches:
                rare_anchors = train_df[train_df["class_name"] == matches[0]]
                r_class = matches[0]

        print(f"[INFO] Found {len(rare_anchors)} real training anchors for: {r_class}")
        anchors_to_process = rare_anchors.head(max_anchors_per_class)

        for _, row in anchors_to_process.iterrows():
            img_path = Path(row["file_path"])
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue

            batch_results = synthesize_rare_disease_across_6_tones(
                anchor_bgr=bgr,
                rare_disease_name=r_class,
                workspace_root=workspace,
                slerp_alpha=0.65,
                judge_gate_threshold=judge_threshold,
            )

            for item in batch_results:
                if item["status"] == "STORED_IN_RARE_DB":
                    synth_path = workspace / "rare_skin_disease_db" / r_class / "synthetic_verified" / f"{item['sample_id']}.png"
                    tone_num = int(item["fitzpatrick_type"].replace("Type ", ""))
                    new_synthetic_rows.append(
                        {
                            "image_id": item["sample_id"],
                            "file_path": str(synth_path.resolve()),
                            "triage_tier": row.get("triage_tier", "RARE"),
                            "class_name": r_class,
                            "display_name": row.get("display_name", r_class),
                            "label_idx": int(row["label_idx"]),
                            "is_synthetic": 1,
                            "fitzpatrick_type": tone_num,
                            "ita_deg": float(row.get("ita_deg", 20.0)),
                            "melanin_index": float(row.get("melanin_index", 50.0)),
                            "erythema_index": float(row.get("erythema_index", 25.0)),
                            "texture_score": float(row.get("texture_score", 0.5)),
                            "size_mm": float(row.get("size_mm", 4.0)),
                            "gabor_net_0": float(row.get("gabor_net_0", 0.42)),
                            "gabor_net_45": float(row.get("gabor_net_45", 0.40)),
                            "gabor_net_90": float(row.get("gabor_net_90", 0.43)),
                            "gabor_net_135": float(row.get("gabor_net_135", 0.41)),
                            "body_location": str(row.get("body_location", "Lower Extremity")),
                        }
                    )

    if new_synthetic_rows:
        aug_df = pd.concat([train_df, pd.DataFrame(new_synthetic_rows)], ignore_index=True)
    else:
        aug_df = train_df.copy()

    out_csv = workspace / "train_augmented_manifest.csv"
    aug_df.to_csv(out_csv, index=False)
    print(f"\n[OK] Added {len(new_synthetic_rows)} Judge-verified synthetic samples across {len(rare_classes)} classes.")
    print(f"[OK] Balanced training manifest saved to: {out_csv} (Total training samples: {len(aug_df)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: Synthetic Rare Disease Balancing")
    parser.add_argument("--workspace", type=str, default="./dermasynth_workspace")
    parser.add_argument("--class_name", type=str, default="", help="Specific class to augment")
    parser.add_argument("--all_imbalanced", action="store_true", help="Augment all imbalanced/rare classes")
    parser.add_argument("--judge_threshold", type=float, default=90.0)
    parser.add_argument("--max_anchors", type=int, default=10)
    args = parser.parse_args()

    augment_rare_classes_for_training(
        Path(args.workspace),
        target_class=args.class_name if args.class_name else None,
        all_imbalanced=args.all_imbalanced,
        judge_threshold=args.judge_threshold,
        max_anchors_per_class=args.max_anchors,
    )
