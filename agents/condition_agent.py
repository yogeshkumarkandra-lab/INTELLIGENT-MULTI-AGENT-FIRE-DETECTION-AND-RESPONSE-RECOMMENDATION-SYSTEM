import torch

from transformers import CLIPProcessor, CLIPModel


# --------------------------------
# Load CLIP AI model
# --------------------------------

model_name = "openai/clip-vit-base-patch32"

processor = CLIPProcessor.from_pretrained(
    model_name
)

model = CLIPModel.from_pretrained(
    model_name
)

model.eval()


# --------------------------------
# Situation names
# --------------------------------

situation_names = [
    "ELECTRICAL",
    "GAS",
    "KITCHEN_OIL",
    "FLAMMABLE_LIQUID",
    "ORDINARY_SOLID",
    "INDUSTRIAL"
]


# --------------------------------
# Analyze fire condition
# --------------------------------

def analyze_condition(image, class_name):

    # --------------------------------
    # No fire
    # --------------------------------

    if class_name == "No_Fire":

        return (
            "NO_FIRE",
            1.0,
            "No fire condition detected"
        )


    # --------------------------------
    # Smoke
    # --------------------------------

    if class_name == "Smoke":

        return (
            "UNKNOWN",
            0.0,
            "Smoke detected - condition requires further analysis"
        )


    # --------------------------------
    # Artificial fire
    # --------------------------------

    if class_name == "Artificial_Fire":

        return (
            "UNKNOWN",
            0.0,
            "Artificial fire-like pattern detected"
        )


    # --------------------------------
    # Safe fire
    # --------------------------------

    if class_name == "Safe_Fire":

        return (
            "ORDINARY_SOLID",
            0.0,
            "Possible ordinary solid-material fire"
        )


    # --------------------------------
    # Text conditions for CLIP
    # --------------------------------

    text_labels = [

        "a photo of an electrical fire",

        "a photo of a gas fire at a gas station",

        "a photo of a kitchen cooking oil fire",

        "a photo of a flammable liquid fire",

        "a photo of an ordinary paper or wood fire",

        "a photo of a high risk industrial chemical fire"
    ]


    # --------------------------------
    # Prepare CLIP input
    # --------------------------------

    inputs = processor(
        text=text_labels,
        images=image,
        return_tensors="pt",
        padding=True
    )


    # --------------------------------
    # AI prediction
    # --------------------------------

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = (
            outputs.logits_per_image
            .softmax(dim=1)
        )


    # --------------------------------
    # Get prediction
    # --------------------------------

    confidence, index = torch.max(
        probabilities,
        dim=1
    )


    predicted_situation = situation_names[
        index.item()
    ]

    confidence_value = confidence.item()


    # --------------------------------
    # Description
    # --------------------------------

    descriptions = {

        "ELECTRICAL":
            "Possible electrical fire condition",

        "GAS":
            "Possible gas or gas-station fire condition",

        "KITCHEN_OIL":
            "Possible cooking oil fire condition",

        "FLAMMABLE_LIQUID":
            "Possible flammable liquid fire condition",

        "ORDINARY_SOLID":
            "Possible paper or wood fire condition",

        "INDUSTRIAL":
            "Possible high-risk industrial fire condition"
    }


    description = descriptions[
        predicted_situation
    ]


    # --------------------------------
    # Return result
    # --------------------------------

    return (
        predicted_situation,
        confidence_value,
        description
    )