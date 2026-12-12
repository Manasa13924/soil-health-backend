import io
import json
import os
import pickle
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from predict import predict_soil_image, recommend_crop_and_fertilizer

app = FastAPI(title="Hybrid Soil Health & Crop Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = os.getenv("GB_MODEL_PATH", "gb_deficiency_model.pkl")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

gb_bundle: Optional[Dict[str, Any]] = None
shap_explainer: Optional[shap.TreeExplainer] = None


@app.on_event("startup")
def load_artifacts() -> None:
    global gb_bundle, shap_explainer
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            gb_bundle = pickle.load(f)
        model = gb_bundle.get("model")
        if model is not None:
            shap_explainer = shap.TreeExplainer(model)


def normalize_confidence(raw_conf: float) -> float:
    val = float(raw_conf)
    if val > 1.0:
        val = val / 100.0
    return max(0.0, min(1.0, val))


def extract_shap_top_features(
    explainer: Optional[shap.TreeExplainer],
    features_df: pd.DataFrame,
    class_idx: int,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    if explainer is None:
        return []

    raw_shap = explainer.shap_values(features_df)

    if isinstance(raw_shap, list):
        safe_idx = min(max(0, class_idx), len(raw_shap) - 1)
        row_vals = np.asarray(raw_shap[safe_idx])[0]
    else:
        arr = np.asarray(raw_shap)
        if arr.ndim == 3:
            if arr.shape[-1] > 1 and arr.shape[0] == len(features_df):
                safe_idx = min(max(0, class_idx), arr.shape[-1] - 1)
                row_vals = arr[0, :, safe_idx]
            else:
                safe_idx = min(max(0, class_idx), arr.shape[0] - 1)
                row_vals = arr[safe_idx, 0, :]
        elif arr.ndim == 2:
            row_vals = arr[0]
        else:
            return []

    feature_names = list(features_df.columns)
    paired = [
        {
            "feature": name,
            "shap_value": round(float(val), 4),
            "abs_impact": abs(float(val)),
        }
        for name, val in zip(feature_names, row_vals)
    ]
    paired.sort(key=lambda item: item["abs_impact"], reverse=True)
    return [
        {"feature": item["feature"], "shap_value": item["shap_value"]}
        for item in paired[:top_k]
    ]


def hybrid_fusion(
    image_confidence: float,
    gb_confidence: float,
    ph: float,
    moisture: float,
    organic_matter: float,
) -> Dict[str, float]:
    cnn_score = normalize_confidence(image_confidence) * 100.0
    gb_score = normalize_confidence(gb_confidence) * 100.0

    ph_penalty = min(25.0, abs(ph - 6.5) * 8.0)
    moisture_penalty = min(20.0, abs(moisture - 35.0) * 0.4)
    om_bonus = min(10.0, max(0.0, organic_matter) * 2.0)

    telemetry_score = max(0.0, min(100.0, 75.0 - ph_penalty - moisture_penalty + om_bonus))
    health_score = 0.35 * cnn_score + 0.40 * gb_score + 0.25 * telemetry_score
    health_score = round(max(1.0, min(99.0, health_score)), 1)
    degradation_risk = round(max(1.0, min(99.0, 100.0 - health_score)), 1)

    return {
        "soil_health_score": health_score,
        "degradation_risk_index": degradation_risk,
    }


def validate_and_load_image(raw_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc


def generate_llm_advisory(
    lang: str,
    soil_type: str,
    deficiency_status: str,
    recommended_crop: str,
    fertilizer_advice: str,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    ph: float,
    moisture: float,
    organic_matter: float,
) -> Dict[str, Any]:
    lang_map = {"kn": "Kannada", "hi": "Hindi", "en": "English"}
    clean_lang = (lang or "en").strip().lower()
    target_lang = lang_map.get(clean_lang, "English")

    fallback = {
        "language": clean_lang,
        "localized_soil_type": soil_type,
        "localized_deficiency": deficiency_status,
        "localized_crops": recommended_crop,
        "advisory_text": fertilizer_advice,
        "voice_script": fertilizer_advice,
    }

    if not GEMINI_API_KEY:
        return fallback

    prompt = (
        f"You are an agricultural advisor for farmers. Write ONLY in {target_lang}. "
        f"Do not mix English words into {target_lang} text; write soil types, crops, and nutrient terms naturally in {target_lang}.\n"
        f"Inputs: soil_type={soil_type}, deficiency_status={deficiency_status}, "
        f"base_crops={recommended_crop}, base_advice={fertilizer_advice}, "
        f"N={nitrogen}, P={phosphorus}, K={potassium}, pH={ph}, moisture={moisture}, organic_matter={organic_matter}.\n"
        f"Return JSON with exact keys: "
        f'"localized_soil_type", "localized_deficiency", "localized_crops", "advisory_text", "voice_script". '
        f'"voice_script" must be concise, natural spoken {target_lang} for text-to-speech.'
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }

    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            raw_text = (
                body.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
            )
            parsed = json.loads(raw_text)
            advisory_text = parsed.get("advisory_text") or fertilizer_advice
            return {
                "language": clean_lang,
                "localized_soil_type": parsed.get("localized_soil_type") or soil_type,
                "localized_deficiency": parsed.get("localized_deficiency") or deficiency_status,
                "localized_crops": parsed.get("localized_crops") or recommended_crop,
                "advisory_text": advisory_text,
                "voice_script": parsed.get("voice_script") or advisory_text,
            }
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, ValueError):
        return fallback


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": gb_bundle is not None,
        "shap_ready": shap_explainer is not None,
        "llm_configured": bool(GEMINI_API_KEY),
    }


@app.post("/predict-soil")
async def predict_soil(
    file: UploadFile = File(...),
    nitrogen: float = Form(200.0),
    phosphorus: float = Form(25.0),
    potassium: float = Form(200.0),
    ph: float = Form(6.8),
    moisture: float = Form(30.0),
    organic_matter: float = Form(1.5),
    lang: str = Form("en"),
) -> Dict[str, Any]:
    if gb_bundle is None or "model" not in gb_bundle:
        raise HTTPException(status_code=503, detail="Gradient-boosted model bundle not loaded.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    img = validate_and_load_image(raw_bytes)
    image_label, raw_img_conf, gradcam_summary = predict_soil_image(img)
    norm_img_conf = normalize_confidence(raw_img_conf)

    model = gb_bundle["model"]
    feature_cols = gb_bundle.get(
        "feature_columns",
        ["nitrogen", "phosphorus", "potassium", "ph", "moisture", "organic_matter"],
    )
    class_names = gb_bundle.get(
        "classes",
        ["Balanced", "Nitrogen Deficient", "Phosphorus Deficient", "Potassium Deficient"],
    )

    row_map = {
        "nitrogen": nitrogen,
        "phosphorus": phosphorus,
        "potassium": potassium,
        "ph": ph,
        "moisture": moisture,
        "organic_matter": organic_matter,
    }
    features_df = pd.DataFrame([{col: row_map.get(col, 0.0) for col in feature_cols}])

    probs = model.predict_proba(features_df)[0]
    pred_idx = int(np.argmax(probs))
    gb_conf = float(probs[pred_idx])
    predicted_condition = (
        class_names[pred_idx] if pred_idx < len(class_names) else f"Class_{pred_idx}"
    )

    shap_top = extract_shap_top_features(shap_explainer, features_df, pred_idx, top_k=5)
    fusion = hybrid_fusion(norm_img_conf, gb_conf, ph, moisture, organic_matter)
    agronomy = recommend_crop_and_fertilizer(
        soil_type=image_label,
        deficiency_status=predicted_condition,
        nitrogen=nitrogen,
        phosphorus=phosphorus,
        potassium=potassium,
        ph=ph,
        moisture=moisture,
    )
    llm_advisory = generate_llm_advisory(
        lang=lang,
        soil_type=image_label,
        deficiency_status=predicted_condition,
        recommended_crop=agronomy["recommended_crop"],
        fertilizer_advice=agronomy["fertilizer_advice"],
        nitrogen=nitrogen,
        phosphorus=phosphorus,
        potassium=potassium,
        ph=ph,
        moisture=moisture,
        organic_matter=organic_matter,
    )

    overall_conf = round(((norm_img_conf + gb_conf) / 2.0) * 100.0, 1)

    return {
        "soil_type": image_label,
        "deficiency_status": predicted_condition,
        "recommended_crop": agronomy["recommended_crop"],
        "fertilizer_advice": llm_advisory["advisory_text"],
        "confidence": overall_conf,
        "soil_health_score": fusion["soil_health_score"],
        "degradation_risk_index": fusion["degradation_risk_index"],
        "gradcam_summary": gradcam_summary,
        "shap_top_features": shap_top,
        "llm_advisory": llm_advisory,
    }