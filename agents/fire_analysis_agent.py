def analyze_fire(class_name, confidence):

    if class_name == "Fire":

        fire_type = "GENERAL FIRE"
        analysis = "Fire-like condition detected"
        recommendation = "DRY CHEMICAL - SIMULATION"

    elif class_name == "Smoke":

        fire_type = "POSSIBLE FIRE"
        analysis = "Smoke detected - possible developing fire"
        recommendation = "ALERT - SIMULATION"

    elif class_name == "Artificial_Fire":

        fire_type = "ARTIFICIAL FIRE"
        analysis = "Artificial fire-like pattern detected"
        recommendation = "HUMAN REVIEW - SIMULATION"

    elif class_name == "Safe_Fire":

        fire_type = "SAFE FIRE"
        analysis = "Low-risk fire-like condition detected"
        recommendation = "NO SUPPRESSION"

    elif class_name == "No_Fire":

        fire_type = "NO FIRE"
        analysis = "Normal scene detected"
        recommendation = "NO SUPPRESSION"

    else:

        fire_type = "UNKNOWN"
        analysis = "Unable to determine condition"
        recommendation = "NO ACTION"

    return fire_type, analysis, recommendation