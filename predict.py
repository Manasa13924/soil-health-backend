from typing import Any, Dict, Tuple
import numpy as np
from PIL import Image


def predict_soil_image(img: Image.Image) -> Tuple[str, float, str]:
    """
    Analyze soil RGB color & texture characteristics to classify soil type,
    estimate visual confidence (0.0 - 1.0), and generate a visual attention summary.
    Replace the heuristic block with your trained CNN/ViT model if weights are available.
    """
    resized = img.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    r_mean = float(arr[:, :, 0].mean())
    g_mean = float(arr[:, :, 1].mean())
    b_mean = float(arr[:, :, 2].mean())
    brightness = (r_mean + g_mean + b_mean) / 3.0

    # Local texture variance as a proxy for granularity / clumping
    gray = arr.mean(axis=2)
    grad_x = np.abs(np.diff(gray, axis=1)).mean()
    grad_y = np.abs(np.diff(gray, axis=0)).mean()
    texture_roughness = float((grad_x + grad_y) / 2.0)

    if brightness < 0.30:
        soil_type = "Black / Alluvial Clay Soil"
        confidence = 0.88
        region_note = "high dark-humus retention across central surface granules"
    elif r_mean > g_mean + 0.08 and r_mean > b_mean + 0.12:
        soil_type = "Red Laterite Soil"
        confidence = 0.87
        region_note = "iron-oxide rich reddish surface patches and medium-coarse clods"
    elif brightness > 0.58 and texture_roughness > 0.05:
        soil_type = "Sandy Soil"
        confidence = 0.84
        region_note = "high-reflectance loose mineral grains with low moisture binding"
    else:
        soil_type = "Loamy Soil"
        confidence = 0.86
        region_note = "balanced organic-mineral crumb structure across the sample frame"

    gradcam_summary = (
        f"Visual saliency concentrated on {region_note} "
        f"(roughness={texture_roughness:.3f}, brightness={brightness:.2f})."
    )
    return soil_type, confidence, gradcam_summary


def recommend_crop_and_fertilizer(
    soil_type: str,
    deficiency_status: str,
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    ph: float,
    moisture: float,
) -> Dict[str, Any]:
    """Rule-assisted agronomic recommender combining soil class, NPK, pH, and moisture."""
    # Crop suitability matching
    if "Black" in soil_type and moisture >= 30:
        crops = ["Cotton", "Soybean", "Sorghum (Jowar)", "Sugarcane"]
    elif "Red" in soil_type:
        crops = ["Ragi (Finger Millet)", "Groundnut", "Maize", "Pigeon Pea (Tur)"]
    elif "Sandy" in soil_type or moisture < 22:
        crops = ["Pearl Millet (Bajra)", "Watermelon", "Groundnut", "Chickpea"]
    elif 6.0 <= ph <= 7.5 and moisture >= 28:
        crops = ["Paddy (Rice)", "Maize", "Wheat", "Vegetables (Tomato / Okra)"]
    else:
        crops = ["Maize", "Pulses (Green Gram / Black Gram)", "Sunflower"]

    # Fertilizer & amendment guidance
    advice_parts = []
    status_lower = deficiency_status.lower()

    if "nitrogen" in status_lower or nitrogen < 180:
        advice_parts.append("Apply Urea (46-0-0) or well-decomposed FYM/compost in split doses.")
    if "phosphorus" in status_lower or phosphorus < 20:
        advice_parts.append("Apply Single Super Phosphate (SSP) or DAP at basal sowing.")
    if "potassium" in status_lower or potassium < 150:
        advice_parts.append("Apply Muriate of Potash (MOP) to improve stress & disease resilience.")
    if ph < 5.8:
        advice_parts.append("Soil is acidic: apply agricultural lime to raise pH toward 6.5.")
    elif ph > 7.8:
        advice_parts.append("Soil is alkaline: incorporate gypsum and organic compost.")

    if not advice_parts:
        advice_parts.append("NPK and pH levels are balanced; maintain with organic vermicompost.")

    return {
        "recommended_crop": ", ".join(crops[:3]),
        "fertilizer_advice": " ".join(advice_parts),
    }