# --------------------------------
# Suppression Agent
# --------------------------------

def choose_suppression(
    risk,
    fire_situation="UNKNOWN"
):

    # --------------------------------
    # Safe condition
    # --------------------------------

    if risk == "SAFE":

        return "NO SUPPRESSION"


    # --------------------------------
    # Smoke / warning condition
    # --------------------------------

    if risk == "WARNING":

        return "ALERT / MONITOR - SIMULATION"


    # --------------------------------
    # Human review
    # --------------------------------

    if risk == "REVIEW":

        return "HUMAN REVIEW - SIMULATION"


    # --------------------------------
    # High-risk fire
    # --------------------------------

    if risk == "HIGH":

        if fire_situation == "ELECTRICAL":

            return "CO2 / DRY CHEMICAL - SIMULATION"

        elif fire_situation == "FLAMMABLE_LIQUID":

            return "FOAM / DRY CHEMICAL - SIMULATION"

        elif fire_situation == "GAS":

            return "DRY CHEMICAL + GAS ISOLATION ALERT - SIMULATION"

        elif fire_situation == "KITCHEN_OIL":

            return "WET CHEMICAL - SIMULATION"

        elif fire_situation == "ORDINARY_SOLID":

            return "WATER / FOAM - SIMULATION"

        elif fire_situation == "INDUSTRIAL":

            return "SPECIALIZED AGENT / HUMAN REVIEW - SIMULATION"

        else:

            return "GENERAL FIRE RESPONSE - SIMULATION"


    # --------------------------------
    # Unknown condition
    # --------------------------------

    return "NO ACTION"