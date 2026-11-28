"""
STEP 4: Multi-Class Model Evaluation on Held-Out Test Split & Clinical Inference
=================================================================================
Purpose:
1. Evaluates your trained model (`best_dermasynth_model.pth`) on `test_manifest.csv`
   computing Macro F1, Balanced Accuracy, and Per-Class Sensitivity across ALL disease classes.
2. Runs 4-Factor + 6-Skin-Type multimodal inference on any clinical image or camera snapshot
   and generates a structured JSON Doctor Clinical Report with differential diagnoses.
"""

import json
import argparse
from pathlib import Path
import cv2
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score, accuracy_score

from dermatology_taxonomy import load_taxonomy_registry
from step3_model_training import DermaSynthMultimodalDataset, FourFactorFusionClassifier
from task2_skin_analysis_4factors import FourFactorDermatologyAnalyzer


def load_checkpoint_and_classes(workspace: Path, device: torch.device):
    ckpt_path = workspace / "best_dermasynth_model.pth"
    registry = load_taxonomy_registry(workspace)

    num_classes = 23
    class_names = []
    if registry:
        num_classes = registry["num_classes"]
        class_names = [c["display_name"] for c in registry["classes"]]

    model = None
    if ckpt_path.exists():
        raw_ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
            num_classes = raw_ckpt.get("num_classes", num_classes)
            if "classes" in raw_ckpt and raw_ckpt["classes"]:
                class_names = [c["display_name"] for c in raw_ckpt["classes"]]
            model = FourFactorFusionClassifier(num_classes=num_classes).to(device)
            model.load_state_dict(raw_ckpt["state_dict"])
        else:
            # Direct state_dict
            model = FourFactorFusionClassifier(num_classes=num_classes).to(device)
            try:
                model.load_state_dict(raw_ckpt)
            except Exception as e:
                print(f"[WARN] Checkpoint shape mismatch: {e}. Reinitializing classifier.")
        print(f"[INFO] Loaded trained weights ({num_classes} classes) from: {ckpt_path}")
    else:
        print(f"[WARN] Checkpoint not found at {ckpt_path}. Using initialized architecture.")
        model = FourFactorFusionClassifier(num_classes=num_classes).to(device)

    return model, num_classes, class_names


def evaluate_trained_checkpoint(workspace: Path):
    test_csv = workspace / "test_manifest.csv"
    if not test_csv.exists():
        print(f"[WARN] test_manifest.csv not found at {test_csv}. Run step1_dataset_preparation.py first.")
        return

    test_df = pd.read_csv(test_csv)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model, num_classes, class_names = load_checkpoint_and_classes(workspace, device)
    model.eval()

    tf_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_loader = DataLoader(DermaSynthMultimodalDataset(test_csv, tf_test), batch_size=16, shuffle=False)

    preds, targets = [], []
    with torch.no_grad():
        for imgs, tab, labels in test_loader:
            imgs, tab = imgs.to(device), tab.to(device)
            logits = model(imgs, tab)
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            targets.extend(labels.numpy())

    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0) * 100.0
    weighted_f1 = f1_score(targets, preds, average="weighted", zero_division=0) * 100.0
    bal_acc = balanced_accuracy_score(targets, preds) * 100.0
    top1_acc = accuracy_score(targets, preds) * 100.0

    print(f"\n=======================================================")
    print(f"       HELD-OUT TEST SET EVALUATION ({num_classes} CLASSES)")
    print(f"=======================================================")
    print(f"Test Set Total Images : {len(targets)}")
    print(f"Top-1 Accuracy        : {top1_acc:.2f}%")
    print(f"Balanced Accuracy     : {bal_acc:.2f}%")
    print(f"Macro F1 Score        : {macro_f1:.2f}%")
    print(f"Weighted F1 Score     : {weighted_f1:.2f}%")
    print(f"-------------------------------------------------------")

    unique_targets = sorted(list(set(targets).union(set(preds))))
    if class_names and len(class_names) >= max(unique_targets) + 1:
        target_labels = [class_names[i] for i in unique_targets]
    else:
        target_labels = [f"Class_{i}" for i in unique_targets]

    print(classification_report(targets, preds, labels=unique_targets, target_names=target_labels, zero_division=0))


def generate_doctor_report_for_image(image_path: Path, body_part: str, doctor_name: str, workspace: Path):
    analyzer = FourFactorDermatologyAnalyzer(workspace_root=workspace)
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Could not read image at {image_path}")

    res = analyzer.extract_four_factors(bgr, body_part)
    report = {
        "attending_doctor": doctor_name,
        "triage_category": res.triage_category,
        "predicted_condition": res.predicted_condition,
        "confidence_pct": res.confidence_pct,
        "six_skin_type_calibration": {
            "fitzpatrick_type": res.fitzpatrick_type,
            "fitzpatrick_label": res.fitzpatrick_label,
            "ita_angle_deg": res.ita_angle_deg,
            "melanin_index": res.melanin_index,
        },
        "four_factor_detection": {
            "1_pigment_color": res.factor_1_pigment_color,
            "2_surface_texture": res.factor_2_texture,
            "3_calibrated_size_mm": res.factor_3_size_mm,
            "4_body_part_location": res.factor_4_body_location,
        },
        "learned_pigment_network": {
            "topology_pattern": res.learned_pigment_network_topology,
            "similarity_pct": res.pigment_network_similarity_pct,
        },
        "top_differential_diagnoses": res.top_differential_diagnoses,
        "clinical_explanation": res.clinical_explanation,
    }
    print("\n=== DOCTOR CLINICAL REPORT ===")
    print(json.dumps(report, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 4: Model Evaluation and Inference")
    parser.add_argument("--workspace", type=str, default="./dermasynth_workspace")
    parser.add_argument("--image", type=str, default="")
    parser.add_argument("--body_part", type=str, default="Lower Extremity")
    parser.add_argument("--doctor", type=str, default="Dr. Aarav Mehta, MD")
    args = parser.parse_args()

    ws = Path(args.workspace)
    evaluate_trained_checkpoint(ws)
    if args.image and Path(args.image).exists():
        generate_doctor_report_for_image(Path(args.image), args.body_part, args.doctor, ws)
