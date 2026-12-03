def assess_risk(class_name, confidence):

    if class_name == "Fire":

        if confidence >= 0.60:
            risk = "HIGH"

        elif confidence >= 0.40:
            risk = "REVIEW"

        else:
            risk = "LOW CONFIDENCE"

    elif class_name == "Smoke":

        if confidence >= 0.60:
            risk = "WARNING"

        elif confidence >= 0.40:
            risk = "REVIEW"

        else:
            risk = "LOW CONFIDENCE"

    elif class_name == "Artificial_Fire":

        if confidence >= 0.40:
            risk = "REVIEW"

        else:
            risk = "LOW CONFIDENCE"

    elif class_name == "Safe_Fire":

        if confidence >= 0.40:
            risk = "SAFE"

        else:
            risk = "LOW CONFIDENCE"

    elif class_name == "No_Fire":

        if confidence >= 0.40:
            risk = "SAFE"

        else:
            risk = "LOW CONFIDENCE"

    else:

        risk = "LOW CONFIDENCE"

    return risk