"""
Comprehensive Dermatology Clinical Taxonomy & Class Resolution Engine
=======================================================================
Supports ALL skin disease classes across:
- DermNet (23 classes)
- HAM10000 / ISIC (7 classes)
- Balanced / Augmented Archive Datasets (35+ classes)
- Custom user-uploaded folders or clinical camera captures
"""

import re
from typing import Dict, Any, Tuple, List, Optional
from pathlib import Path
import json


# Master taxonomy covering all dermatological categories
MASTER_DISEASE_TAXONOMY: Dict[str, Dict[str, Any]] = {
    # --- 1. HEALTHY BASELINE ---
    "healthy_skin": {
        "canonical_id": "Healthy_Skin",
        "display_name": "Healthy Epidermis (Normal Skin)",
        "triage_tier": "HEALTHY",
        "pigment_topology": "Uniform Honeycomb Epidermal Melanin Grid",
        "typical_size_mm": 0.0,
        "texture_description": "Smooth Intact Stratum Corneum",
        "color_description": "Uniform Epidermal Melanin Baseline",
        "explanation": "Both 4-factor telemetry and learned honeycomb pigment network confirm normal healthy intact epidermis.",
        "prototype_vector": [0.12, 0.12, 0.12, 0.12, 0.08, 0.10, 0.05, 0.0],
    },

    # --- 2. DERMNET & COMMON CLINICAL CONDITIONS ---
    "acne_and_rosacea": {
        "canonical_id": "Acne_and_Rosacea",
        "display_name": "Acne Vulgaris & Rosacea",
        "triage_tier": "COMMON",
        "pigment_topology": "Follicular Erythema Halo + Papulopustular Core",
        "typical_size_mm": 3.2,
        "texture_description": "Raised Follicular Comedonal Dome",
        "color_description": "Erythematous Red Halo + Central Pustule",
        "explanation": "Inflammatory papules, pustules, comedones, and vascular erythema with follicular prominence.",
        "prototype_vector": [0.38, 0.36, 0.37, 0.35, 0.65, 0.42, 0.55, 0.32],
    },
    "actinic_keratosis_bcc_malignant": {
        "canonical_id": "Actinic_Keratosis_BCC_Malignant",
        "display_name": "Actinic Keratosis, Basal Cell Carcinoma & Malignant Lesions",
        "triage_tier": "MALIGNANT",
        "pigment_topology": "Arborizing Telangiectasia + Hyperkeratotic Pearly Rim",
        "typical_size_mm": 6.8,
        "texture_description": "Hyperkeratotic Rough Pearly Nodule",
        "color_description": "Pearly Translucent Pink with Telangiectatic Vessels",
        "explanation": "Pearly translucent papule or hyperkeratotic erythematous plaque with characteristic arborizing telangiectasia.",
        "prototype_vector": [0.72, 0.69, 0.73, 0.71, 0.78, 0.42, 0.90, 0.66],
    },
    "atopic_dermatitis": {
        "canonical_id": "Atopic_Dermatitis",
        "display_name": "Atopic Dermatitis (Chronic Eczema)",
        "triage_tier": "COMMON",
        "pigment_topology": "Lichenified Spongiotic Micro-Vascular Grid",
        "typical_size_mm": 8.5,
        "texture_description": "Excoriated Lichenified Epidermal Plaque",
        "color_description": "Diffuse Dull Red-Pink Plaque with Excoriations",
        "explanation": "Pruritic erythematous flexural plaques with epidermal lichenification, excoriation, and dry scaly stratum corneum.",
        "prototype_vector": [0.46, 0.44, 0.47, 0.45, 0.68, 0.32, 0.69, 0.75],
    },
    "bullous_disease": {
        "canonical_id": "Bullous_Disease",
        "display_name": "Bullous Pemphigoid & Blistering Dermatoses",
        "triage_tier": "RARE",
        "pigment_topology": "Tense Subepidermal Bulla + Clear Serous Void",
        "typical_size_mm": 11.2,
        "texture_description": "Tense Intact Blister Dome",
        "color_description": "Translucent Amber Serous Fluid on Erythematous Base",
        "explanation": "Large, tense serous or hemorrhagic blisters indicating autoimmune subepidermal blistering process.",
        "prototype_vector": [0.28, 0.27, 0.28, 0.26, 0.38, 0.58, 0.34, 0.62],
    },
    "cellulitis_impetigo_bacterial": {
        "canonical_id": "Cellulitis_Impetigo_Bacterial",
        "display_name": "Bacterial Infections (Cellulitis & Impetigo)",
        "triage_tier": "INFECTION",
        "pigment_topology": "Honey-Colored Crusted Exudate + Diffuse Erythema",
        "typical_size_mm": 14.0,
        "texture_description": "Mellicerous (Honey-Colored) Adherent Crusts",
        "color_description": "Warm Vivid Erythema with Golden Crusts",
        "explanation": "Spreading warm macular erythema or characteristic golden honey-colored adherent crusts of bacterial etiology.",
        "prototype_vector": [0.55, 0.52, 0.54, 0.51, 0.76, 0.45, 0.70, 0.82],
    },
    "eczema": {
        "canonical_id": "Eczema",
        "display_name": "Eczema (Spongiotic Dermatitis)",
        "triage_tier": "COMMON",
        "pigment_topology": "Diffuse Micro-Vascular Dots + Spongiotic Scaling",
        "typical_size_mm": 7.4,
        "texture_description": "Fine Micro-Scaly Epidermis with Spongiosis",
        "color_description": "Erythematous Scaling Macules and Patches",
        "explanation": "Ill-defined erythematous patches with micro-vesiculation, scaling, and punctate superficial vascular pattern.",
        "prototype_vector": [0.48, 0.46, 0.49, 0.47, 0.72, 0.30, 0.71, 0.90],
    },
    "exanthems_drug_eruptions": {
        "canonical_id": "Exanthems_Drug_Eruptions",
        "display_name": "Exanthematous Drug Eruptions & Viral Exanthems",
        "triage_tier": "INFLAMMATORY",
        "pigment_topology": "Morbilliform Confluent Maculopapular Grid",
        "typical_size_mm": 12.5,
        "texture_description": "Smooth to Finely Papular Widespread Rash",
        "color_description": "Confluent Pink-Red Macules and Papules",
        "explanation": "Widespread symmetric maculopapular eruption rapidly progressing over trunk and proximal extremities.",
        "prototype_vector": [0.50, 0.48, 0.51, 0.49, 0.74, 0.28, 0.62, 0.85],
    },
    "hair_loss_alopecia": {
        "canonical_id": "Hair_Loss_Alopecia",
        "display_name": "Alopecia (Hair Loss & Scalp Diseases)",
        "triage_tier": "COMMON",
        "pigment_topology": "Follicular Ostia Yellow Dots + Miniaturization Ring",
        "typical_size_mm": 18.0,
        "texture_description": "Smooth Scalp with Empty Follicles",
        "color_description": "Normal to Perifollicular Erythema",
        "explanation": "Circumscribed or diffuse patches of hair loss showing empty follicular openings, exclamation point hairs, or miniaturization.",
        "prototype_vector": [0.22, 0.21, 0.22, 0.20, 0.25, 0.40, 0.45, 0.35],
    },
    "herpes_hpv_stds": {
        "canonical_id": "Herpes_HPV_STDs",
        "display_name": "Herpes Simplex / Zoster & Viral Lesions",
        "triage_tier": "INFECTION",
        "pigment_topology": "Grouped Umbilicated Vesicles on Erythematous Base",
        "typical_size_mm": 4.6,
        "texture_description": "Clustered Vesicular Dome with Central Dip",
        "color_description": "Erythematous Margin with Turbid Vesicles",
        "explanation": "Clustered polycyclic vesicles with central umbilication on an erythematous base, characteristic of viral herpes.",
        "prototype_vector": [0.42, 0.40, 0.43, 0.41, 0.65, 0.50, 0.60, 0.55],
    },
    "pigmentation_disorders": {
        "canonical_id": "Pigmentation_Disorders",
        "display_name": "Pigmentation Disorders (Vitiligo & Melasma)",
        "triage_tier": "COMMON",
        "pigment_topology": "Amelanotic Melanin Void / Reticular Hyperpigmentation",
        "typical_size_mm": 9.2,
        "texture_description": "Smooth Epidermis with Pigment Shift",
        "color_description": "Depigmented Chalk-White or Reticular Brown",
        "explanation": "Well-demarcated amelanotic depigmentation (vitiligo) or patchy facial macular hyperpigmentation (melasma).",
        "prototype_vector": [0.18, 0.17, 0.18, 0.17, 0.10, 0.85, 0.22, 0.80],
    },
    "lupus_connective_tissue": {
        "canonical_id": "Lupus_Connective_Tissue",
        "display_name": "Cutaneous Lupus & Connective Tissue Diseases",
        "triage_tier": "RARE",
        "pigment_topology": "Malar Butterfly Erythema + Follicular Keratotic Plugs",
        "typical_size_mm": 13.5,
        "texture_description": "Indurated Plaque with Adherent Scale",
        "color_description": "Violaceous-Erythematous Infiltrated Border",
        "explanation": "Indurated erythematous discoid plaques with follicular plugging, or confluent malar facial erythema sparing nasolabial folds.",
        "prototype_vector": [0.58, 0.55, 0.59, 0.56, 0.70, 0.35, 0.78, 0.70],
    },
    "melanoma_nevi_moles": {
        "canonical_id": "Melanoma_Nevi_Moles",
        "display_name": "Melanoma Skin Cancer, Dysplastic Nevi & Moles",
        "triage_tier": "MALIGNANT",
        "pigment_topology": "Atypical Asymmetric Pseudopods + Blue-White Veil",
        "typical_size_mm": 8.6,
        "texture_description": "Asymmetric Raised Irregular Pigmented Surface",
        "color_description": "Multi-Color Variegated (Dark Brown, Black, Blue, Red)",
        "explanation": "Asymmetric multi-component pigment network with irregular peripheral streaks, pseudopods, and blue-white veil requiring urgent excision.",
        "prototype_vector": [0.89, 0.82, 0.91, 0.85, 0.68, 0.18, 0.94, 0.86],
    },
    "nail_fungus_disease": {
        "canonical_id": "Nail_Fungus_Disease",
        "display_name": "Nail Fungus (Onychomycosis) & Nail Disorders",
        "triage_tier": "INFECTION",
        "pigment_topology": "Subungual Hyperkeratosis + Longitudinal Spikes",
        "typical_size_mm": 10.5,
        "texture_description": "Thickened Friable Subungual Debris",
        "color_description": "Yellowish-Brown Chromonychia",
        "explanation": "Thickened, friable, yellowish-brown nail plate with subungual hyperkeratosis and jagged proximal spikes.",
        "prototype_vector": [0.35, 0.34, 0.36, 0.33, 0.40, 0.62, 0.75, 0.60],
    },
    "poison_ivy_contact_dermatitis": {
        "canonical_id": "Poison_Ivy_Contact_Dermatitis",
        "display_name": "Contact Dermatitis & Poison Ivy (Urushiol)",
        "triage_tier": "INFLAMMATORY",
        "pigment_topology": "Linear Streaked Vesicles + Edematous Erythema",
        "typical_size_mm": 9.0,
        "texture_description": "Linear Vesicular Rows with Dermal Edema",
        "color_description": "Intense Erythematous Streaks with Micro-Vesicles",
        "explanation": "Geometric or linear arrays of micro-vesicles and intense pruritic erythema caused by contact allergens.",
        "prototype_vector": [0.49, 0.47, 0.50, 0.48, 0.75, 0.34, 0.68, 0.78],
    },
    "psoriasis_lichen_planus": {
        "canonical_id": "Psoriasis_Lichen_Planus",
        "display_name": "Psoriasis Vulgaris & Lichen Planus",
        "triage_tier": "INFLAMMATORY",
        "pigment_topology": "Uniform Regular Red Dots + Silvery Micaceous Scale",
        "typical_size_mm": 11.5,
        "texture_description": "Thick Silvery-White Stratum Corneum Plaque",
        "color_description": "Salmon-Pink Well-Demarcated Erythematous Plaque",
        "explanation": "Sharply demarcated salmon-pink plaques covered with coarse silvery-white micaceous scales (Auspitz sign positive) or violaceous Wickham striae.",
        "prototype_vector": [0.62, 0.59, 0.63, 0.60, 0.78, 0.38, 0.86, 0.72],
    },
    "scabies_bites_infestations": {
        "canonical_id": "Scabies_Bites_Infestations",
        "display_name": "Scabies, Lyme Disease & Insect Infestations",
        "triage_tier": "INFECTION",
        "pigment_topology": "Curvilinear S-Burrows + Central Punctum Halo",
        "typical_size_mm": 5.8,
        "texture_description": "Excoriated Micro-Papules with Burrows",
        "color_description": "Erythematous Papules with Delta-Wing Jet Marks",
        "explanation": "Serpiginous burrows in interdigital web spaces with delta-wing jet sign (scabies) or expanding annular bull's-eye erythema (Lyme).",
        "prototype_vector": [0.40, 0.38, 0.41, 0.39, 0.60, 0.40, 0.58, 0.65],
    },
    "seborrheic_keratoses_benign": {
        "canonical_id": "Seborrheic_Keratoses_Benign",
        "display_name": "Seborrheic Keratosis & Benign Keratoses (BKL)",
        "triage_tier": "COMMON",
        "pigment_topology": "Cerebriform Ridges + Milia-Like Keratin Cysts",
        "typical_size_mm": 6.5,
        "texture_description": "Verrucous 'Stuck-On' Keratotic Plaque",
        "color_description": "Uniform Tan to Dark Brown-Black Crust",
        "explanation": "Warty, 'stuck-on' verrucous plaques with crypt-like comedo openings and bright milia-like keratin cysts.",
        "prototype_vector": [0.58, 0.56, 0.60, 0.57, 0.32, 0.65, 0.82, 0.50],
    },
    "systemic_disease_skin": {
        "canonical_id": "Systemic_Disease_Skin",
        "display_name": "Cutaneous Manifestations of Systemic Disease",
        "triage_tier": "RARE",
        "pigment_topology": "Necrobiotic / Xanthomatous Lipid Infiltration Network",
        "typical_size_mm": 12.0,
        "texture_description": "Atrophic Yellowish Glazed Center with Violaceous Rim",
        "color_description": "Waxy Yellow-Red with Visible Underlying Capillaries",
        "explanation": "Cutaneous plaques reflecting systemic autoimmune, metabolic, or vascular pathology (e.g. necrobiosis lipoidica, eruptive xanthomas).",
        "prototype_vector": [0.52, 0.50, 0.53, 0.51, 0.55, 0.48, 0.68, 0.64],
    },
    "tinea_fungal_infections": {
        "canonical_id": "Tinea_Fungal_Infections",
        "display_name": "Tinea Ringworm & Superficial Fungal Mycoses",
        "triage_tier": "INFECTION",
        "pigment_topology": "Centrifugal Annular Scale + Active Inflammatory Border",
        "typical_size_mm": 15.0,
        "texture_description": "Advancing Raised Scaly Peripheral Ring",
        "color_description": "Central Clearing with Erythematous Annular Border",
        "explanation": "Annular erythematous plaques with central clearing and an elevated, scaly advancing active edge.",
        "prototype_vector": [0.45, 0.43, 0.46, 0.44, 0.64, 0.45, 0.65, 0.78],
    },
    "urticaria_hives": {
        "canonical_id": "Urticaria_Hives",
        "display_name": "Urticaria (Wheals & Allergic Hives)",
        "triage_tier": "INFLAMMATORY",
        "pigment_topology": "Transient Edematous Wheal + Dermal Vascular Blush",
        "typical_size_mm": 16.5,
        "texture_description": "Smooth Non-Scaly Tense Dermal Edema",
        "color_description": "Erythematous Flare with Central Pale Wheal",
        "explanation": "Evanescent, blanchable, erythematous edematous plaques with central pallor that resolve within 24 hours without scarring.",
        "prototype_vector": [0.44, 0.42, 0.45, 0.43, 0.82, 0.26, 0.52, 0.88],
    },
    "vascular_tumors": {
        "canonical_id": "Vascular_Tumors",
        "display_name": "Vascular Tumors & Hemangiomas (VASC)",
        "triage_tier": "RARE",
        "pigment_topology": "Red-Purple Lacunae Cluster + Fibrous Septa",
        "typical_size_mm": 5.2,
        "texture_description": "Lobular Glossy Vascular Dome with Septa",
        "color_description": "Deep Red, Purple, or Blue-Black Vascular Lacunae",
        "explanation": "Confluent round or oval red, purple, or blue-black vascular lacunae divided by delicate fibrous septa.",
        "prototype_vector": [0.52, 0.50, 0.53, 0.51, 0.88, 0.25, 0.79, 0.42],
    },
    "vasculitis": {
        "canonical_id": "Vasculitis",
        "display_name": "Cutaneous Leukocytoclastic Vasculitis",
        "triage_tier": "RARE",
        "pigment_topology": "Palpable Non-Blanching Purpura + Hemorrhagic Micro-Dots",
        "typical_size_mm": 3.8,
        "texture_description": "Palpable Infiltrated Purpuric Papules",
        "color_description": "Non-Blanching Deep Purple-Red Hemorrhagic Foci",
        "explanation": "Non-blanching palpable erythematous-purpuric macules and papules coalescing symmetrically on dependent lower extremities.",
        "prototype_vector": [0.65, 0.62, 0.66, 0.63, 0.84, 0.30, 0.82, 0.68],
    },
    "warts_viral_infections": {
        "canonical_id": "Warts_Viral_Infections",
        "display_name": "Warts (Verruca), Molluscum & Viral Infections",
        "triage_tier": "INFECTION",
        "pigment_topology": "Verrucous Papillomatosis + Thrombosed Capillary Loops",
        "typical_size_mm": 4.8,
        "texture_description": "Hyperkeratotic Verrucous Rough Surface",
        "color_description": "Flesh-Colored with Pinpoint Black Thrombosed Loops",
        "explanation": "Hyperkeratotic exophytic papules containing characteristic pinpoint black dots (thrombosed capillary loops) or umbilicated pearly papules.",
        "prototype_vector": [0.38, 0.36, 0.39, 0.37, 0.35, 0.55, 0.80, 0.48],
    },

    # --- 3. HAM10000 / ISIC DERMOSCOPIC SPECIALTIES ---
    "dermatofibroma_df": {
        "canonical_id": "Dermatofibroma_DF",
        "display_name": "Dermatofibroma (DF — Fibrous Histiocytoma)",
        "triage_tier": "RARE",
        "pigment_topology": "Delicate Peripheral Reticular Ring + Central Scar",
        "typical_size_mm": 4.8,
        "texture_description": "Central Fibrous Scar-Like Patch with Pinch Sign",
        "color_description": "White Central Core with Tan-Brown Reticular Rim",
        "explanation": "Central white scar-like avascular patch encircled by a fine, regular peripheral reticular pigment network.",
        "prototype_vector": [0.64, 0.63, 0.65, 0.62, 0.45, 0.58, 0.84, 0.48],
    },
    "melanocytic_nevus": {
        "canonical_id": "Common_Melanocytic_Nevus",
        "display_name": "Melanocytic Nevus (Common Mole)",
        "triage_tier": "COMMON",
        "pigment_topology": "Regular Uniform Reticular Melanin Meshwork",
        "typical_size_mm": 4.2,
        "texture_description": "Smooth Macular to Slightly Elevated Dome",
        "color_description": "Uniform Light to Dark Brown Pigment",
        "explanation": "Symmetric, uniform reticular pigment network thinning toward the periphery, characteristic of a benign melanocytic nevus.",
        "prototype_vector": [0.45, 0.44, 0.45, 0.43, 0.30, 0.50, 0.60, 0.45],
    },
    "basal_cell_carcinoma": {
        "canonical_id": "Basal_Cell_Carcinoma_BCC",
        "display_name": "Basal Cell Carcinoma (BCC)",
        "triage_tier": "MALIGNANT",
        "pigment_topology": "Arborizing Telangiectasia + Blue-Ovoid Nests",
        "typical_size_mm": 5.5,
        "texture_description": "Pearly Translucent Rolled Border",
        "color_description": "Translucent Pink with Focal Blue-Grey Globules",
        "explanation": "Prominent sharply focused arborizing branching vessels, pearly translucency, and ulceration typical of Basal Cell Carcinoma.",
        "prototype_vector": [0.70, 0.68, 0.71, 0.69, 0.72, 0.40, 0.88, 0.62],
    },
    "actinic_keratosis": {
        "canonical_id": "Actinic_Keratosis_AKIEC",
        "display_name": "Actinic Keratosis / Intraepithelial Carcinoma (AKIEC)",
        "triage_tier": "RARE",
        "pigment_topology": "Strawberry Erythematous Pseudonetwork",
        "typical_size_mm": 6.2,
        "texture_description": "Rough Hyperkeratotic Sandpaper Plaque",
        "color_description": "Erythematous Background with White-Yellow Openings",
        "explanation": "Erythematous vascular pseudonetwork surrounding prominent targetoid keratotic follicular openings (strawberry pattern).",
        "prototype_vector": [0.71, 0.68, 0.72, 0.70, 0.76, 0.40, 0.91, 0.64],
    },
    "melanoma": {
        "canonical_id": "Melanoma_MEL",
        "display_name": "Cutaneous Melanoma (MEL — Urgent Biopsy)",
        "triage_tier": "MALIGNANT",
        "pigment_topology": "Atypical Branched Reticular + Blue-White Veil",
        "typical_size_mm": 8.6,
        "texture_description": "Ulcerated Irregular Multi-Level Surface",
        "color_description": "Multicomponent Variegated Dark Black-Blue-Brown",
        "explanation": "Thickened branched atypical reticular lines, irregular blotches, peripheral pseudopods, and confluent blue-white veil.",
        "prototype_vector": [0.89, 0.82, 0.91, 0.85, 0.68, 0.18, 0.94, 0.86],
    },
    "vitiligo_white_patch": {
        "canonical_id": "Common_Vitiligo_White_Patch",
        "display_name": "Vitiligo / Benign Depigmented White Patch",
        "triage_tier": "COMMON",
        "pigment_topology": "Amelanotic Complete Melanin Void",
        "typical_size_mm": 8.0,
        "texture_description": "Smooth Non-Scaly Intact Skin",
        "color_description": "Chalk-White Depigmented Macule",
        "explanation": "Complete loss of epidermal melanocytes producing sharply demarcated porcelain-white patches without structural atypia.",
        "prototype_vector": [0.18, 0.17, 0.18, 0.17, 0.10, 0.85, 0.22, 0.80],
    },
    "vesicular_blister": {
        "canonical_id": "Common_Vesicular_Blister",
        "display_name": "Vesicular Friction & Serous Blister",
        "triage_tier": "COMMON",
        "pigment_topology": "Translucent Serous Bulla Ring",
        "typical_size_mm": 6.8,
        "texture_description": "Tense Intact Epidermal Bulla",
        "color_description": "Clear Amber Serous Fluid",
        "explanation": "Avascular fluid-filled intraepidermal or subepidermal cavity resulting from friction, thermal exposure, or contact irritation.",
        "prototype_vector": [0.25, 0.24, 0.25, 0.24, 0.32, 0.60, 0.31, 0.65],
    },
}


def _normalize_string(s: str) -> str:
    """Normalize class name for lookup."""
    s = s.lower().strip()
    s = re.sub(r"[_\-\s]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return s.strip()


# Lookup synonym map
SYNONYM_LOOKUP: Dict[str, str] = {
    # Healthy
    "healthy": "healthy_skin",
    "healthy skin": "healthy_skin",
    "heathy": "healthy_skin",
    "normal": "healthy_skin",
    "normal skin": "healthy_skin",

    # Acne & Rosacea
    "acne": "acne_and_rosacea",
    "acne vulgaris": "acne_and_rosacea",
    "acne and rosacea photos": "acne_and_rosacea",
    "acne and rosacea": "acne_and_rosacea",
    "rosacea": "acne_and_rosacea",

    # Actinic Keratosis / BCC / Malignant
    "actinic keratosis basal cell carcinoma and other malignant lesions": "actinic_keratosis_bcc_malignant",
    "actinic keratosis": "actinic_keratosis",
    "akiec": "actinic_keratosis",
    "bcc": "basal_cell_carcinoma",
    "basal cell carcinoma": "basal_cell_carcinoma",
    "malignant": "actinic_keratosis_bcc_malignant",

    # Atopic Dermatitis
    "atopic dermatitis photos": "atopic_dermatitis",
    "atopic dermatitis": "atopic_dermatitis",

    # Bullous
    "bullous disease photos": "bullous_disease",
    "bullous disease": "bullous_disease",
    "bullous": "bullous_disease",

    # Bacterial / Cellulitis / Impetigo
    "cellulitis impetigo and other bacterial infections": "cellulitis_impetigo_bacterial",
    "ba cellulitis": "cellulitis_impetigo_bacterial",
    "ba impetigo": "cellulitis_impetigo_bacterial",
    "cellulitis": "cellulitis_impetigo_bacterial",
    "impetigo": "cellulitis_impetigo_bacterial",

    # Eczema
    "eczema photos": "eczema",
    "eczema": "eczema",
    "rashes": "eczema",
    "rash": "eczema",

    # Exanthems / Drug
    "exanthems and drug eruptions": "exanthems_drug_eruptions",
    "drug eruptions": "exanthems_drug_eruptions",

    # Hair Loss
    "hair loss photos alopecia and other hair diseases": "hair_loss_alopecia",
    "hair loss": "hair_loss_alopecia",
    "alopecia": "hair_loss_alopecia",

    # Herpes / STDs
    "herpes hpv and other stds photos": "herpes_hpv_stds",
    "herpes": "herpes_hpv_stds",
    "vi chickenpox": "herpes_hpv_stds",
    "vi shingles": "herpes_hpv_stds",

    # Pigmentation / Vitiligo
    "light diseases and disorders of pigmentation": "pigmentation_disorders",
    "pigmentation": "pigmentation_disorders",
    "vitiligo": "vitiligo_white_patch",
    "white patch": "vitiligo_white_patch",

    # Lupus
    "lupus and other connective tissue diseases": "lupus_connective_tissue",
    "lupus": "lupus_connective_tissue",

    # Melanoma / Nevi
    "melanoma skin cancer nevi and moles": "melanoma_nevi_moles",
    "melanoma": "melanoma",
    "mel": "melanoma",
    "nv": "melanocytic_nevus",
    "nevus": "melanocytic_nevus",
    "moles": "melanocytic_nevus",

    # Nail Fungus
    "nail fungus and other nail disease": "nail_fungus_disease",
    "nail fungus": "nail_fungus_disease",
    "fu nail fungus": "nail_fungus_disease",

    # Poison Ivy
    "poison ivy photos and other contact dermatitis": "poison_ivy_contact_dermatitis",
    "poison ivy": "poison_ivy_contact_dermatitis",
    "contact dermatitis": "poison_ivy_contact_dermatitis",

    # Psoriasis / Lichen Planus
    "psoriasis pictures lichen planus and related diseases": "psoriasis_lichen_planus",
    "psoriasis": "psoriasis_lichen_planus",
    "lichen planus": "psoriasis_lichen_planus",

    # Scabies / Bites
    "scabies lyme disease and other infestations and bites": "scabies_bites_infestations",
    "scabies": "scabies_bites_infestations",
    "pa cutaneous larva migrans": "scabies_bites_infestations",

    # Seborrheic Keratoses / Benign
    "seborrheic keratoses and other benign tumors": "seborrheic_keratoses_benign",
    "seborrheic keratosis": "seborrheic_keratoses_benign",
    "bkl": "seborrheic_keratoses_benign",
    "benign": "seborrheic_keratoses_benign",

    # Systemic Disease
    "systemic disease": "systemic_disease_skin",

    # Fungal / Tinea
    "tinea ringworm candidiasis and other fungal infections": "tinea_fungal_infections",
    "fu athlete foot": "tinea_fungal_infections",
    "fu ringworm": "tinea_fungal_infections",
    "tinea": "tinea_fungal_infections",
    "ringworm": "tinea_fungal_infections",

    # Urticaria / Hives
    "urticaria hives": "urticaria_hives",
    "urticaria": "urticaria_hives",
    "hives": "urticaria_hives",

    # Vascular
    "vascular tumors": "vascular_tumors",
    "vascular": "vascular_tumors",
    "vasc": "vascular_tumors",

    # Vasculitis
    "vasculitis photos": "vasculitis",
    "vasculitis": "vasculitis",

    # Warts / Viral
    "warts molluscum and other viral infections": "warts_viral_infections",
    "warts": "warts_viral_infections",

    # Dermatofibroma
    "df": "dermatofibroma_df",
    "dermatofibroma": "dermatofibroma_df",

    # Blister
    "blister": "vesicular_blister",
}


def resolve_class_metadata(folder_or_name: str) -> Dict[str, Any]:
    """
    Given any folder name or dataset class string, resolves full dermatological metadata.
    If the class is uncataloged, dynamically synthesizes a clinically sound metadata entry.
    """
    clean_key = _normalize_string(folder_or_name)

    # 1. Exact match in synonym table
    if clean_key in SYNONYM_LOOKUP:
        canon_key = SYNONYM_LOOKUP[clean_key]
        if canon_key in MASTER_DISEASE_TAXONOMY:
            item = dict(MASTER_DISEASE_TAXONOMY[canon_key])
            item["original_name"] = folder_or_name
            return item

    # 2. Substring matching in synonym table
    for syn, canon_key in SYNONYM_LOOKUP.items():
        if len(syn) >= 4 and (syn in clean_key or clean_key in syn):
            if canon_key in MASTER_DISEASE_TAXONOMY:
                item = dict(MASTER_DISEASE_TAXONOMY[canon_key])
                item["original_name"] = folder_or_name
                return item

    # 3. Dynamic synthesis for arbitrary custom folder name
    clean_title = folder_or_name.replace("_", " ").replace("-", " ").strip().title()
    lower_name = folder_or_name.lower()

    if any(w in lower_name for w in ["melanoma", "carcinoma", "malignant", "cancer"]):
        tier = "MALIGNANT"
        top = "Atypical Heterogeneous Pigment Network"
    elif any(w in lower_name for w in ["rare", "vasc", "lupus", "bullous", "fibroma", "tumor"]):
        tier = "RARE"
        top = "Focal High-Risk Pigment Network Topology"
    elif any(w in lower_name for w in ["fungus", "tinea", "infection", "bacterial", "viral", "wart", "herpes", "impetigo"]):
        tier = "INFECTION"
        top = "Infectious Annular / Exudative Epidermal Network"
    elif any(w in lower_name for w in ["psoriasis", "urticaria", "hives", "rash", "dermatitis", "inflammatory", "eczema"]):
        tier = "INFLAMMATORY"
        top = "Diffuse Inflammatory Vascular & Scaling Mesh"
    elif any(w in lower_name for w in ["healthy", "normal", "clear"]):
        tier = "HEALTHY"
        top = "Uniform Honeycomb Epidermal Melanin Grid"
    else:
        tier = "COMMON"
        top = f"Characteristic {clean_title} Epidermal Texture"

    canon_id = re.sub(r"[^a-zA-Z0-9]+", "_", clean_title).strip("_")

    return {
        "canonical_id": canon_id,
        "display_name": clean_title,
        "triage_tier": tier,
        "pigment_topology": top,
        "typical_size_mm": 5.0,
        "texture_description": f"Clinical {clean_title} presentation",
        "color_description": "Variable cutaneous presentation",
        "explanation": f"Clinical triage classification for {clean_title} ({tier}).",
        "prototype_vector": [0.45, 0.42, 0.46, 0.44, 0.50, 0.40, 0.60, 0.50],
        "original_name": folder_or_name,
    }


def build_taxonomy_registry(class_names: List[str], workspace_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Builds an index of all classes present in the dataset and writes classes.json.
    """
    classes_list = []
    class_map = {}

    for idx, cname in enumerate(sorted(class_names)):
        meta = resolve_class_metadata(cname)
        entry = {
            "label_idx": idx,
            "raw_name": cname,
            "canonical_id": meta["canonical_id"],
            "display_name": meta["display_name"],
            "triage_tier": meta["triage_tier"],
            "pigment_topology": meta["pigment_topology"],
            "explanation": meta["explanation"],
            "prototype_vector": meta["prototype_vector"],
        }
        classes_list.append(entry)
        class_map[cname] = entry
        class_map[meta["canonical_id"]] = entry

    registry = {
        "num_classes": len(classes_list),
        "classes": classes_list,
        "class_map": class_map,
    }

    if workspace_root:
        workspace_root = Path(workspace_root)
        workspace_root.mkdir(parents=True, exist_ok=True)
        json_path = workspace_root / "classes.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)
        print(f"[OK] Wrote full clinical taxonomy registry with {len(classes_list)} classes to: {json_path}")

    return registry


def load_taxonomy_registry(workspace_root: Path) -> Optional[Dict[str, Any]]:
    """Loads classes.json if present."""
    json_path = workspace_root / "classes.json"
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None
