"""
TASK 4: FastAPI Clinical Dermatology Server & Multi-Class Doctor Report Generator
==================================================================================
Tools Used: FastAPI, Uvicorn, Pydantic v2, Pillow (PIL), Base64
Purpose:
- Exposes REST endpoints for:
  1. Doctor Login & Session Verification (`/api/v1/doctor/login`)
  2. Multi-Class Dermatology Taxonomy (`/api/v1/classes`)
  3. Patient Camera / Image 6-Skin-Type + 4-Factor Analysis & Top-5 Differential Diagnoses (`/api/v1/analyze-and-report`)
  4. Any-Class Synthetic Generation + Pigment Network Match on Patient Skin (`/api/v1/synthesize-on-patient-skin`)
  5. Automated Multi-Class Transfer Learning (`/api/v1/dataset/prepare-and-train`)
  6. Direct Web Clinical Dashboard (`/`)
"""

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import List, Optional
import numpy as np
import cv2
from PIL import Image
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from dermatology_taxonomy import (
    MASTER_DISEASE_TAXONOMY,
    resolve_class_metadata,
    load_taxonomy_registry,
)
from task2_skin_analysis_4factors import FourFactorDermatologyAnalyzer
from task3_synthetic_rare_generator import (
    synthesize_rare_disease_across_6_tones,
    synthesize_pigment_network_on_patient_skin,
)
from step1_dataset_preparation import prepare_user_dataset
from step3_model_training import train_on_user_dataset

app = FastAPI(
    title="DermaSynth-RAG Clinical Multi-Class Dermatology API",
    version="2026.2.0",
    description="Multi-Class 4-Factor Skin Analysis, 6-Phototype Calibration & Deep Pigment Network Synthesis",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WORKSPACE_ROOT = Path("./dermasynth_workspace")
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
analyzer = FourFactorDermatologyAnalyzer(workspace_root=WORKSPACE_ROOT)


class DoctorLoginRequest(BaseModel):
    doctor_name: str = Field(default="Dr. Aarav Mehta, MD")
    license_id: str = Field(default="MCI-48291")
    institution: str = Field(default="Clinical AI Dermatology Center")


class SkinAnalysisRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded frame from patient camera or upload")
    body_part_location: str = Field(default="Lower Extremity")
    patient_age: int = Field(default=34, ge=1, le=110)
    patient_sex: str = Field(default="Female")
    attending_doctor_name: str = Field(default="Dr. Aarav Mehta, MD")
    attending_doctor_license: str = Field(default="MCI-48291")
    learn_pigment_network_class: str = Field(
        default="",
        description="If provided, incrementally learns the pigment network from this frame",
    )


class PatientSkinSynthesisRequest(BaseModel):
    patient_image_base64: str = Field(..., description="Patient's skin image from live cam or upload")
    target_disease_name: str = Field(default="Dermatofibroma_DF")
    body_part_location: str = Field(default="Lower Extremity (Pretibial Leg)")
    target_fitzpatrick_type: int = Field(default=4, ge=1, le=6)
    patient_age: int = Field(default=34, ge=1, le=110)
    slerp_alpha: float = Field(default=0.65, ge=0.2, le=0.95)


class DatasetTrainTriggerRequest(BaseModel):
    dataset_dir: str = Field(default="./my_downloaded_dataset")
    metadata_csv: str = Field(default="")
    epochs: int = Field(default=5, ge=1, le=100)
    batch_size: int = Field(default=16)
    learning_rate: float = Field(default=1e-4)
    max_samples_per_class: int = Field(default=0)


def decode_base64_to_bgr(b64_str: str) -> np.ndarray:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = Path("./index.html")
    if index_path.exists():
        return FileResponse(index_path, headers={"Cache-Control": "no-store"})
    return HTMLResponse("<h1>DermaSynth Clinical API is running. Open index.html in browser.</h1>")


@app.get("/api/v1/classes")
async def get_all_classes():
    """Returns all registered skin disease classes in the active dataset/taxonomy."""
    registry = load_taxonomy_registry(WORKSPACE_ROOT)
    if registry and registry.get("classes"):
        return {
            "total_classes": registry["num_classes"],
            "source": "classes.json",
            "classes": registry["classes"],
        }

    # Fallback to master taxonomy
    classes = []
    for idx, (k, meta) in enumerate(sorted(MASTER_DISEASE_TAXONOMY.items())):
        classes.append({
            "label_idx": idx,
            "raw_name": k,
            "canonical_id": meta["canonical_id"],
            "display_name": meta["display_name"],
            "triage_tier": meta["triage_tier"],
            "pigment_topology": meta["pigment_topology"],
            "explanation": meta["explanation"],
        })
    return {
        "total_classes": len(classes),
        "source": "master_taxonomy",
        "classes": classes,
    }


@app.post("/api/v1/doctor/login")
async def doctor_login(req: DoctorLoginRequest):
    return {
        "authenticated": True,
        "doctor_name": req.doctor_name,
        "license_id": req.license_id,
        "institution": req.institution,
        "session_timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/api/v1/analyze-and-report")
async def analyze_skin_and_build_doctor_report(req: SkinAnalysisRequest):
    bgr = decode_base64_to_bgr(req.image_base64)
    if req.learn_pigment_network_class:
        analyzer.pigment_learner.learn_from_image(bgr, req.learn_pigment_network_class)

    analysis = analyzer.extract_four_factors(bgr, req.body_part_location)

    return {
        "report_id": f"DSR-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}",
        "attending_physician": {
            "name": req.attending_doctor_name,
            "license_id": req.attending_doctor_license,
        },
        "patient_context": {
            "age": req.patient_age,
            "sex": req.patient_sex,
            "fitzpatrick_type": analysis.fitzpatrick_type,
            "fitzpatrick_label": analysis.fitzpatrick_label,
            "ita_angle_deg": analysis.ita_angle_deg,
            "melanin_index": analysis.melanin_index,
        },
        "triage_verdict": {
            "triage_category": analysis.triage_category,
            "predicted_condition": analysis.predicted_condition,
            "confidence_pct": analysis.confidence_pct,
            "learned_pigment_network_topology": analysis.learned_pigment_network_topology,
            "pigment_network_similarity_pct": analysis.pigment_network_similarity_pct,
            "clinical_explanation": analysis.clinical_explanation,
        },
        "four_factor_telemetry": {
            "pigment_color": analysis.factor_1_pigment_color,
            "texture": analysis.factor_2_texture,
            "size_mm": analysis.factor_3_size_mm,
            "body_part_location": analysis.factor_4_body_location,
        },
        "top_differential_diagnoses": analysis.top_differential_diagnoses,
    }


@app.post("/api/v1/synthesize-on-patient-skin")
async def synthesize_disease_pigment_on_patient_skin(req: PatientSkinSynthesisRequest):
    patient_bgr = decode_base64_to_bgr(req.patient_image_base64)
    meta = resolve_class_metadata(req.target_disease_name)
    canon_name = meta["canonical_id"]

    rare_anchor_dir = WORKSPACE_ROOT / "rare_skin_disease_db" / canon_name / "real_anchors"
    anchor_files = list(rare_anchor_dir.glob("*.*")) if rare_anchor_dir.exists() else []

    if anchor_files:
        anchor_bgr = cv2.imread(str(anchor_files[0]))
    else:
        # Fallback synthetic anchor pattern tailored to the disease category
        anchor_bgr = np.full((256, 256, 3), (145, 175, 205), dtype=np.uint8)
        if meta["triage_tier"] == "MALIGNANT":
            cv2.ellipse(anchor_bgr, (128, 128), (60, 42), 35, 0, 360, (30, 35, 50), -1)
            cv2.circle(anchor_bgr, (110, 115), 18, (180, 190, 210), -1)
        elif meta["triage_tier"] == "INFECTION":
            cv2.circle(anchor_bgr, (128, 128), 55, (50, 80, 160), 12)
            cv2.circle(anchor_bgr, (128, 128), 35, (120, 150, 210), -1)
        elif "vascular" in canon_name.lower():
            cv2.circle(anchor_bgr, (128, 128), 48, (40, 25, 160), -1)
            cv2.circle(anchor_bgr, (135, 120), 22, (70, 35, 190), -1)
        else:
            cv2.circle(anchor_bgr, (128, 128), 50, (65, 95, 140), -1)
            cv2.circle(anchor_bgr, (128, 128), 20, (230, 235, 245), -1)

    analyzer.pigment_learner.learn_from_image(anchor_bgr, canon_name)

    res = synthesize_pigment_network_on_patient_skin(
        patient_skin_bgr=patient_bgr,
        disease_anchor_bgr=anchor_bgr,
        rare_disease_name=canon_name,
        body_part_location=req.body_part_location,
        target_fitzpatrick_type=req.target_fitzpatrick_type,
        patient_age=req.patient_age,
        slerp_alpha=req.slerp_alpha,
    )
    _, buf_synth = cv2.imencode(".png", res["synthesized_patient_bgr"])
    _, buf_real = cv2.imencode(".png", res["real_dataset_anchor_bgr"])
    b64_synth = base64.b64encode(buf_synth).decode("utf-8")
    b64_real = base64.b64encode(buf_real).decode("utf-8")

    return {
        "target_disease_name": canon_name,
        "display_name": meta["display_name"],
        "triage_tier": meta["triage_tier"],
        "body_part_location": req.body_part_location,
        "fitzpatrick_type": req.target_fitzpatrick_type,
        "patient_age": req.patient_age,
        "pigment_network_match_pct": res["pigment_network_match_pct"],
        "ssim_score": res["ssim_score"],
        "chromophore_alignment_pct": res["chromophore_alignment_pct"],
        "imbalance_ready": res["imbalance_ready"],
        "synthesized_patient_image_base64": f"data:image/png;base64,{b64_synth}",
        "real_dataset_anchor_image_base64": f"data:image/png;base64,{b64_real}",
    }


@app.post("/api/v1/dataset/prepare-and-train")
async def trigger_local_dataset_training(req: DatasetTrainTriggerRequest):
    ds_path = Path(req.dataset_dir)
    csv_path = Path(req.metadata_csv) if req.metadata_csv else None

    prepare_user_dataset(ds_path, csv_path, WORKSPACE_ROOT, req.max_samples_per_class)
    train_on_user_dataset(WORKSPACE_ROOT, epochs=req.epochs, batch_size=req.batch_size, lr=req.learning_rate)

    # Reload model weights into analyzer
    analyzer._load_model_if_available()

    return {
        "status": "TRAINING_COMPLETED",
        "checkpoint": str(WORKSPACE_ROOT / "best_dermasynth_model.pth"),
        "epochs_trained": req.epochs,
    }


if __name__ == "__main__":
    import uvicorn

    print("[INFO] Starting DermaSynth Clinic server at http://localhost:8000 (use localhost for live webcam access)")
    uvicorn.run(app, host="127.0.0.1", port=8000)
