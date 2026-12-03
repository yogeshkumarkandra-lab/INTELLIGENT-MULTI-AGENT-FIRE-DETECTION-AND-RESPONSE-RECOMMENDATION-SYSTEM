def detect_fire(class_name, confidence):

    if class_name == "Fire":
        result = "FIRE DETECTED"

    elif class_name == "Smoke":
        result = "SMOKE DETECTED"

    elif class_name == "Artificial_Fire":
        result = "ARTIFICIAL FIRE"

    elif class_name == "Safe_Fire":
        result = "SAFE FIRE"

    else:
        result = "UNKNOWN"

    return result, confidence