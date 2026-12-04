
import threading

import torch
from transformers import CLIPModel, CLIPProcessor


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = torch.device("cpu")

print(f"CLIP device: {DEVICE}")


# These names MUST match suppression_agent.py.

CONDITION_PROMPTS = {
    "KITCHEN_OIL": (
        "A real cooking oil or grease fire in a kitchen, "
        "with burning oil in a pan."
    ),

    "FLAMMABLE_LIQUID": (
        "A real fire involving petrol, diesel, solvents "
        "or other flammable liquids."
    ),

    "ELECTRICAL": (
        "A real electrical fire involving wiring, "
        "electrical equipment or appliances."
    ),

    "ORDINARY_SOLID": (
        "A real fire involving ordinary solid materials "
        "such as wood, paper, cardboard or cloth."
    ),

    "GAS": (
        "A real fire caused by burning flammable gas "
        "or a gas leak."
    )
}

UNKNOWN_PROMPT = (
    "A scene that does not clearly show any of these "
    "specific fire types, or an unclear image."
)

CONFIDENCE_THRESHOLD = 0.30


# --------------------------------------------------
# MODEL STATE
# --------------------------------------------------

_model = None
_processor = None
_text_inputs = None

_model_lock = threading.Lock()
_inference_lock = threading.Lock()


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_clip_model():

    global _model
    global _processor
    global _text_inputs

    with _model_lock:

        if (
            _model is not None
            and _processor is not None
            and _text_inputs is not None
        ):
            return _model, _processor, _text_inputs

        print("Loading CLIP model on CPU...")

        processor = CLIPProcessor.from_pretrained(
            MODEL_NAME
        )

        model = CLIPModel.from_pretrained(
            MODEL_NAME
        )

        model.to(DEVICE)
        model.eval()

        descriptions = list(CONDITION_PROMPTS.values())
        descriptions.append(UNKNOWN_PROMPT)

        text_inputs = processor(
            text=descriptions,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        text_inputs = {
            key: value.to(DEVICE)
            for key, value in text_inputs.items()
        }

        _model = model
        _processor = processor
        _text_inputs = text_inputs

        print("CLIP model loaded successfully.")

        return _model, _processor, _text_inputs


# --------------------------------------------------
# ANALYZE FIRE CONDITION
# --------------------------------------------------

def analyze_condition(image, class_name):

    if image is None:

        return (
            "UNKNOWN",
            0.0,
            "No image supplied for condition analysis."
        )

    if class_name == "No_Fire":

        return (
            "NO_FIRE",
            1.0,
            "Normal scene detected."
        )

    if class_name == "Smoke":

        return (
            "UNKNOWN",
            0.0,
            "Smoke detected. The fire source requires inspection."
        )

    if class_name == "Artificial_Fire":

        return (
            "UNKNOWN",
            0.0,
            "Artificial flame classification. Verify the scene."
        )

    if class_name == "Safe_Fire":

        return (
            "UNKNOWN",
            0.0,
            "Safe-fire classification. Verify the scene."
        )

    if class_name != "Fire":

        return (
            "UNKNOWN",
            0.0,
            "Unsupported detection class."
        )

    try:

        model, processor, text_inputs = load_clip_model()

        image = image.convert("RGB")

        image_inputs = processor(
            images=image,
            return_tensors="pt"
        )

        pixel_values = image_inputs["pixel_values"].to(DEVICE)

        # CLIP inference is protected by a lock.
        with _inference_lock:

            with torch.inference_mode():

                outputs = model(
                    input_ids=text_inputs["input_ids"],
                    attention_mask=text_inputs["attention_mask"],
                    pixel_values=pixel_values
                )

                probabilities = torch.softmax(
                    outputs.logits_per_image,
                    dim=-1
                )

                confidence, predicted_index = torch.max(
                    probabilities,
                    dim=1
                )

                confidence_value = float(confidence.item())
                index = int(predicted_index.item())

        condition_names = list(CONDITION_PROMPTS.keys())

        # The last prompt is UNKNOWN.
        if index >= len(condition_names):

            return (
                "UNKNOWN",
                confidence_value,
                "CLIP could not identify a specific fire condition."
            )

        condition = condition_names[index]

        if confidence_value < CONFIDENCE_THRESHOLD:

            return (
                "UNKNOWN",
                confidence_value,
                "Low CLIP confidence. Fire condition requires human verification."
            )

        description = (
            f"Possible {condition.replace('_', ' ').lower()} "
            f"fire condition identified by CLIP."
        )

        print(
            f"CLIP condition: {condition} "
            f"({confidence_value * 100:.2f}%)"
        )

        return (
            condition,
            confidence_value,
            description
        )

    except Exception as error:

        print("CLIP condition analysis failed:", repr(error))

        return (
            "UNKNOWN",
            0.0,
            f"CLIP analysis failed: {error}"
        )
