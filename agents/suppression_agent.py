
# --------------------------------
# SUPPRESSION AGENT
# --------------------------------

def choose_suppression(
    risk,
    fire_situation="UNKNOWN"
):

    # --------------------------------
    # SAFE CONDITION
    # --------------------------------

    if risk == "SAFE":

        return "NO SUPPRESSION"


    # --------------------------------
    # WARNING CONDITION
    # --------------------------------

    if risk == "WARNING":

        return "ALERT / MONITOR - SIMULATION"


    # --------------------------------
    # HUMAN REVIEW
    # --------------------------------

    if risk == "REVIEW":

        return "HUMAN REVIEW - SIMULATION"


    # --------------------------------
    # HIGH-RISK FIRE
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

        else:

            return "GENERAL FIRE RESPONSE - HUMAN REVIEW"


    # --------------------------------
    # UNKNOWN CONDITION
    # --------------------------------

    return "NO ACTION"
