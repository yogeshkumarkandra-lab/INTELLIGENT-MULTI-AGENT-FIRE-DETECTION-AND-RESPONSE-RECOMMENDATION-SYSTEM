
def generate_response(class_name, confidence, risk, action):

    print()
    print("================================")
    print("     FIRE SYSTEM RESPONSE")
    print("================================")

    print("Detection   :", class_name)
    print("Confidence  :", round(confidence * 100, 2), "%")
    print("Risk Level  :", risk)
    print("Action      :", action)

    if class_name == "Fire":

        response = (
            "FIRE EMERGENCY: Evacuate the affected area, "
            "alert the property owner, and contact emergency services."
        )

    elif class_name == "Smoke":

        response = (
            "SMOKE DETECTED: Investigate the source from a safe distance "
            "and prepare for evacuation if necessary."
        )

    elif class_name == "Artificial_Fire":

        response = (
            "ARTIFICIAL FIRE DETECTED: Verify the scene before initiating "
            "an emergency response."
        )

    else:

        response = "No fire detected. No emergency response required."

    print("Response    :", response)
    print("================================")

    return response
