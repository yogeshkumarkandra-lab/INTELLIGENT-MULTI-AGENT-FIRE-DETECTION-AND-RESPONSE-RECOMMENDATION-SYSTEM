from datetime import datetime


def log_event(
    class_name,
    confidence,
    risk,
    action,
    condition="UNKNOWN",
    condition_confidence=0.0
):

    time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with open("fire_log.txt", "a") as file:

        file.write("================================\n")
        file.write("Time: " + time + "\n")
        file.write("Detection: " + class_name + "\n")

        file.write(
            "Confidence: "
            + str(round(confidence * 100, 2))
            + "%\n"
        )

        file.write("Risk: " + risk + "\n")

        file.write(
            "Fire Condition: "
            + condition
            + "\n"
        )

        file.write(
            "Condition Confidence: "
            + str(round(condition_confidence * 100, 2))
            + "%\n"
        )

        file.write("Action: " + action + "\n")

        file.write("================================\n")