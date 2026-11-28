# DermaSynth-Clinic: Multi-Class 6-Phototype 4-Factor Clinical Dermatology AI

An end-to-end clinical dermatology platform featuring zero-hallucination 4-Factor skin lesion analysis (Pigment Color, Surface Texture, Calibrated Size mm, Body Part Location), 6-Skin-Type Fitzpatrick Phototype calibration (I–VI), deep Gabor pigment network topology learning, and multi-class clinical triage classification across **all skin disease classes** in your dataset.

---

## 🌟 What Was Updated: Full Multi-Class Support

Previously, the codebase only classified ~5 to 12 hardcoded classes and ignored or mislabeled all other disease categories in the dataset (lumping unknown folders into label 7).

**The platform now classifies EVERY SINGLE skin disease class present in the dataset**, including:
- **All 23 DermNet Categories**: Acne & Rosacea, Actinic Keratosis / BCC / Malignant Lesions, Atopic Dermatitis, Bullous Disease, Cellulitis & Impetigo (Bacterial), Eczema, Drug Eruptions / Exanthems, Hair Loss / Alopecia, Herpes & HPV, Pigmentation Disorders (Vitiligo / Melasma), Cutaneous Lupus, Melanoma & Moles, Nail Fungus (Onychomycosis), Contact Dermatitis & Poison Ivy, Psoriasis & Lichen Planus, Scabies & Infestations, Seborrheic Keratoses, Systemic Disease, Tinea Ringworm & Fungal Mycoses, Urticaria (Hives), Vascular Tumors, Vasculitis, Warts & Viral Infections.
- **All 7 HAM10000 / ISIC Categories**: `nv` (Melanocytic Nevi), `mel` (Melanoma), `bkl` (Benign Keratosis), `bcc` (Basal Cell Carcinoma), `akiec` (Actinic Keratosis), `vasc` (Vascular Lesions), `df` (Dermatofibroma).
- **All 35+ Balanced Archive Categories**: Including fine-grained bacterial, viral, and fungal infections.
- **Healthy Skin Baseline**: Automatic non-lesional honeycomb melanin grid detection to prevent false positives on intact epidermis.
- **Open-World Dynamic Custom Folders**: Any user-created folder or dataset is automatically discovered and assigned its own unique `label_idx`, clinical triage tier, and learned pigment prototype.

---

## 🛠️ Step-by-Step Instructions: Running on Your IDE

Whether you are using **VS Code**, **PyCharm**, or **Cursor**, follow these steps:

### 1. Open the Project in Your IDE
1. Launch your IDE (e.g. VS Code, Cursor, or PyCharm).
2. Click **File** > **Open Folder...** (or `Open...`) and select:
   ```
   /Users/devansh/Desktop/DermaSynth-Clinic
   ```

### 2. Configure the Python Virtual Environment (`.venv`)
The project includes a pre-configured Python virtual environment with PyTorch, Torchvision, OpenCV, FastAPI, and Scikit-learn.

- **In VS Code / Cursor**:
  1. Press `Cmd + Shift + P` (or `Ctrl + Shift + P` on Windows/Linux) to open the Command Palette.
  2. Type and select: `Python: Select Interpreter`.
  3. Choose the interpreter inside `.venv`:
     ```
     ./.venv/bin/python
     ```
  4. Open a terminal in VS Code (`Ctrl + ~` or Terminal > New Terminal). The virtual environment will be automatically activated.

- **In PyCharm**:
  1. Go to **Settings / Preferences** > **Project: DermaSynth-Clinic** > **Python Interpreter**.
  2. Click **Add Interpreter** > **Existing**.
  3. Select `./.venv/bin/python`.

---

## 🚀 Execution Pipeline

You can run the entire workflow sequentially from your IDE terminal:

### Step 1: Multi-Class Dataset Preparation & Stratification
Automatically scans your dataset, resolves all clinical disease categories, extracts 4-factor physical vectors + Gabor pigment network features, creates `classes.json`, and outputs stratified Train (70%), Validation (15%), and Test (15%) splits:

```bash
# Ingest all classes from the dataset (DermNet 23 classes)
./.venv/bin/python step1_dataset_preparation.py --dataset_dir ./my_downloaded_dataset

# For fast testing in IDE, you can cap samples per class (e.g. 30 per class):
./.venv/bin/python step1_dataset_preparation.py --dataset_dir ./my_downloaded_dataset --max_samples_per_class 30

# Or to ingest HAM10000 dermoscopy dataset (7 classes):
./.venv/bin/python step1_dataset_preparation.py --dataset_dir ./my_downloaded_dataset/HAM10000_metadata
```

*Outputs generated in `dermasynth_workspace/`:*
- `classes.json` (Full class taxonomy registry)
- `train_manifest.csv`
- `val_manifest.csv`
- `test_manifest.csv`
- `rare_skin_disease_db/` (Clinical biopsy anchors)

---

### Step 2: (Optional) Class Imbalance Synthetic Balancing
Generates phototype-calibrated synthetic variants (across Fitzpatrick Types I–VI) using Canny edge structural locking and normalized structural SSIM to balance underrepresented classes:

```bash
# Automatically augment all rare, malignant, and under-represented classes:
./.venv/bin/python step2_synthetic_dataset_generation.py --workspace ./dermasynth_workspace --all_imbalanced --judge_threshold 85.0

# Or augment a specific disease class:
./.venv/bin/python step2_synthetic_dataset_generation.py --workspace ./dermasynth_workspace --class_name Melanoma_Nevi_Moles
```

*Output:*
- `dermasynth_workspace/train_augmented_manifest.csv`

---

### Step 3: Multimodal Hybrid Neural Network Training
Trains the `FourFactorFusionClassifier` combining:
1. Deep Visual Backbone (EfficientNet-B2)
2. Dedicated Pigment Network Convolutional Filter Bank
3. 4-Factor Rule & Fitzpatrick Telemetry MLP Head
4. Dynamically scales to all $N$ classes with Class-Balanced Focal Loss

*Hardware acceleration (Apple Silicon MPS, NVIDIA CUDA, or CPU) is detected automatically.*

```bash
./.venv/bin/python step3_model_training.py --workspace ./dermasynth_workspace --epochs 10 --batch_size 16 --lr 1e-4
```

*Output:*
- `dermasynth_workspace/best_dermasynth_model.pth` (Saved weights & class mapping)

---

### Step 4: Held-Out Test Evaluation & Doctor Clinical Inference
Evaluates the trained model on unseen test images, reporting Top-1 Accuracy, Balanced Accuracy, and per-class Precision / Recall / F1 scores across **ALL classes**:

```bash
# Run complete test set evaluation:
./.venv/bin/python step4_model_testing_and_inference.py --workspace ./dermasynth_workspace

# Run clinical inference on any patient image to generate a structured Doctor Report:
./.venv/bin/python step4_model_testing_and_inference.py \
  --workspace ./dermasynth_workspace \
  --image "my_downloaded_dataset/dermnet/test/Acne and Rosacea Photos/acne-closed-comedo-1.jpg" \
  --body_part "Face / Forehead" \
  --doctor "Dr. Aarav Mehta, MD"
```

---

### Step 5: Launch the FastAPI Clinical Backend Server
Exposes high-speed REST APIs for doctor sessions, multi-class predictions, top-5 differential diagnoses, and live patient skin synthesis:

```bash
./.venv/bin/python -m uvicorn task4_doctor_report_server:app --host 127.0.0.1 --port 8000 --reload
```
*(If port 8000 is occupied, use `--port 8001` — and always open **[http://localhost:8000/](http://localhost:8000/)** or `http://localhost:8001/` in your browser rather than `0.0.0.0` so Live Camera permissions work properly)*

**API Documentation:**
Open your browser to [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger documentation.

Key Endpoints:
- `GET /api/v1/classes` : List all active classes, triage tiers, and prototypes
- `POST /api/v1/analyze-and-report` : Patient image analysis + Top-5 differential diagnoses
- `POST /api/v1/synthesize-on-patient-skin` : Synthesize any disease pigment on patient skin
- `POST /api/v1/dataset/prepare-and-train` : Trigger dataset ingestion and training

---

### Step 6: Interactive Clinical Web Dashboard (`index.html`)
The frontend dashboard provides a comprehensive medical interface with live camera feed, Fitzpatrick calibration, 4-factor lesion controls, and patient skin synthetic generation:

- **Option A (Via FastAPI server)**:
  With the server running from Step 5, open:
  [http://localhost:8000/](http://localhost:8000/)

- **Option B (Directly in IDE / Browser)**:
  - Right-click `index.html` in your IDE and select **Open with Live Server** or double-click `index.html` to open in any web browser.
  - When the backend is online, the frontend automatically syncs with the AI server to deliver live multi-class neural predictions and differential diagnoses!

---

## 🔬 System Architecture Summary

```
                      +---------------------------------------+
                      | Raw Image / Live Camera Skin Frame   |
                      +---------------------------------------+
                                          |
                      +-------------------+-------------------+
                      |                                       |
                      v                                       v
          [Visual CNN Backbone]                   [Lab / Gabor Filter Bank]
          (EfficientNet-B2 Feature               (Fitzpatrick ITA°, Melanin,
           Extraction: 1408 dims)                 Erythema, GLCM Texture,
                      |                           Size mm, Body Location)
                      |                                       |
          [Pigment Network Branch]               [4-Factor Telemetry MLP]
          (Multi-orientation ridge                (9-dim physical vector
           topology: 64 dims)                     projection: 64 dims)
                      |                                       |
                      +-------------------+-------------------+
                                          |
                                          v
                              [Multimodal Feature Fusion]
                                    (1536 dims)
                                          |
                                          v
                              [Multi-Class Head + LN]
                                (N Output Classes)
                                          |
                                          v
           +-------------------------------------------------------------+
           | Top Predicted Condition + Triage Category                   |
           | 6-Skin-Type Phototype Calibration (I-VI)                    |
           | 4-Factor Telemetry (Color, Texture, Size mm, Body Location)  |
           | Top-5 Ranked Differential Diagnoses with Confidence %       |
           +-------------------------------------------------------------+
```
# DermaSynth
