
import cv2
import subprocess

from PIL import Image

from fire_model import load_model, predict_image

from agents.detection_agent import detect_fire
from agents.risk_agent import assess_risk
from agents.fire_analysis_agent import analyze_fire
from agents.condition_agent import analyze_condition
from agents.suppression_agent import choose_suppression
from agents.response_agent import generate_response

from logger import log_event


# ============================================
# SYSTEM CONFIGURATION
# ============================================

REQUIRED_STABLE_FRAMES = 8
LOCAL_ALARM_THRESHOLD = 0.60

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720


# ============================================
# ALARM FUNCTIONS
# ============================================

alarm_process = None


def start_alarm():

    global alarm_process

    if alarm_process is None:

        print("!!! FIRE ALARM ACTIVATED !!!")

        try:
            alarm_process = subprocess.Popen(
                [
                    "afplay",
                    "/System/Library/Sounds/Sosumi.aiff"
                ]
            )

        except Exception as error:
            print("Unable to start alarm:", error)


def stop_alarm():

    global alarm_process

    if alarm_process is not None:

        try:
            alarm_process.terminate()
            alarm_process.wait(timeout=2)

        except Exception:
            pass

        alarm_process = None


# ============================================
# CONDITION AGENT EXECUTION
# ============================================

def run_condition_agent(pil_image, class_name):

    if class_name in [
        "Fire",
        "Smoke",
        "Artificial_Fire",
        "Safe_Fire"
    ]:

        return analyze_condition(
            pil_image,
            class_name
        )

    return (
        "NO_FIRE",
        1.0,
        "Normal scene detected"
    )


# ============================================
# DASHBOARD FUNCTION
# ============================================

def draw_dashboard(
    frame,
    class_name,
    confidence_value,
    risk,
    condition,
    condition_confidence,
    action,
    stable_count,
    alarm_active
):

    dashboard = frame.copy()

    # Dark dashboard panel
    cv2.rectangle(
        dashboard,
        (20, 20),
        (500, 690),
        (20, 20, 20),
        -1
    )

    # ========================================
    # HEADER
    # ========================================

    cv2.putText(
        dashboard,
        "MULTI-AGENT FIRE SAFETY SYSTEM",
        (40, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )

    cv2.putText(
        dashboard,
        "AI FIRE DETECTION & RESPONSE",
        (40, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1
    )

    # ========================================
    # SYSTEM STATUS
    # ========================================

    if class_name == "Fire":

        status = "FIRE DETECTED"
        status_color = (0, 0, 255)

    elif class_name == "Smoke":

        status = "SMOKE WARNING"
        status_color = (0, 165, 255)

    elif class_name == "No_Fire":

        status = "AREA SAFE"
        status_color = (0, 255, 0)

    elif class_name == "Artificial_Fire":

        status = "ARTIFICIAL FIRE"
        status_color = (255, 150, 0)

    elif class_name == "Safe_Fire":

        status = "SAFE FIRE"
        status_color = (0, 255, 255)

    else:

        status = "MONITORING"
        status_color = (255, 255, 255)

    cv2.putText(
        dashboard,
        status,
        (40, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        status_color,
        3
    )

    # ========================================
    # DETECTION
    # ========================================

    cv2.putText(
        dashboard,
        "Detection:",
        (40, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    cv2.putText(
        dashboard,
        class_name,
        (180, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ========================================
    # CONFIDENCE
    # ========================================

    cv2.putText(
        dashboard,
        "Confidence:",
        (40, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    cv2.putText(
        dashboard,
        str(round(confidence_value * 100, 2)) + "%",
        (180, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ========================================
    # RISK
    # ========================================

    cv2.putText(
        dashboard,
        "Risk Level:",
        (40, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    cv2.putText(
        dashboard,
        risk,
        (180, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        status_color,
        2
    )

    # ========================================
    # FIRE CONDITION
    # ========================================

    cv2.putText(
        dashboard,
        "Fire Condition:",
        (40, 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    cv2.putText(
        dashboard,
        condition,
        (180, 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # ========================================
    # CONDITION CONFIDENCE
    # ========================================

    cv2.putText(
        dashboard,
        "Condition Conf:",
        (40, 315),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    cv2.putText(
        dashboard,
        str(round(condition_confidence * 100, 2)) + "%",
        (180, 315),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    # ========================================
    # SUPPRESSION ACTION
    # ========================================

    cv2.putText(
        dashboard,
        "Suppression:",
        (40, 355),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    if len(action) > 28:

        action_line1 = action[:28]
        action_line2 = action[28:]

        cv2.putText(
            dashboard,
            action_line1,
            (180, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        cv2.putText(
            dashboard,
            action_line2,
            (180, 375),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

    else:

        cv2.putText(
            dashboard,
            action,
            (180, 355),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

    # ========================================
    # ALARM STATUS
    # ========================================

    if alarm_active:

        alarm_status = "ALARM: ON"
        alarm_color = (0, 0, 255)

    else:

        alarm_status = "ALARM: OFF"
        alarm_color = (0, 255, 0)

    cv2.putText(
        dashboard,
        alarm_status,
        (40, 425),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        alarm_color,
        2
    )

    # ========================================
    # STABLE FRAME COUNTER
    # ========================================

    cv2.putText(
        dashboard,
        "Stable Frames:",
        (40, 465),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1
    )

    cv2.putText(
        dashboard,
        str(stable_count) + " / " + str(REQUIRED_STABLE_FRAMES),
        (180, 465),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # ========================================
    # AI AGENTS
    # ========================================

    cv2.putText(
        dashboard,
        "AI AGENTS",
        (40, 510),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    agents = [
        "Detection Agent",
        "Risk Assessment Agent",
        "Fire Analysis Agent",
        "Condition Agent",
        "Suppression Agent",
        "Response Agent"
    ]

    y_position = 540

    for agent in agents:

        cv2.circle(
            dashboard,
            (50, y_position - 5),
            5,
            (0, 255, 0),
            -1
        )

        cv2.putText(
            dashboard,
            agent,
            (65, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1
        )

        y_position += 23

    # ========================================
    # CLIP STATUS
    # ========================================

    cv2.putText(
        dashboard,
        "Condition AI: CLIP",
        (40, 685),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (150, 150, 150),
        1
    )

    return dashboard


# ============================================
# MAIN APPLICATION
# ============================================

def main():

    global alarm_process

    camera = None

    try:

        # ====================================
        # LOAD MODEL
        # ====================================

        print("================================")
        print("MULTI-AGENT FIRE SAFETY SYSTEM")
        print("================================")

        model = load_model()

        # ====================================
        # CAMERA
        # ====================================

        camera = cv2.VideoCapture(0)

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        if not camera.isOpened():

            print("Camera could not be opened.")
            return

        print("Camera started")
        print("Press Q to exit")

        # ====================================
        # STABLE FRAME SETTINGS
        # ====================================

        last_prediction = ""
        stable_count = 0
        last_class = ""

        # Prevent repeated responses and log entries
        last_response_class = ""

        # ====================================
        # MAIN LOOP
        # ====================================

        while True:

            ret, frame = camera.read()

            if not ret:

                print("Unable to read camera.")
                break

            # =================================
            # IMAGE PREPARATION
            # =================================

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            pil_image = Image.fromarray(rgb_frame)

            # =================================
            # CNN PREDICTION
            # =================================

            predicted_class, confidence_value = predict_image(
                pil_image,
                model
            )

            # =================================
            # STABLE FRAME CHECK
            # =================================

            if predicted_class == last_prediction:

                stable_count += 1

            else:

                stable_count = 1
                last_prediction = predicted_class

            # =================================
            # ACCEPT ONLY STABLE PREDICTION
            # =================================

            if stable_count >= REQUIRED_STABLE_FRAMES:

                class_name = predicted_class
                last_class = class_name

            else:

                if last_class != "":
                    class_name = last_class

                else:
                    class_name = "No_Fire"

            # =================================
            # DETECTION AGENT
            # =================================

            detection_result, detection_confidence = detect_fire(
                class_name,
                confidence_value
            )

            # =================================
            # RISK AGENT
            # =================================

            risk = assess_risk(
                class_name,
                confidence_value
            )

            # =================================
            # FIRE ANALYSIS AGENT
            # =================================

            fire_type, analysis, recommendation = analyze_fire(
                class_name,
                confidence_value
            )

            # =================================
            # CONDITION AGENT
            # =================================

            (
                condition,
                condition_confidence,
                condition_description
            ) = run_condition_agent(
                pil_image,
                class_name
            )

            # =================================
            # SUPPRESSION AGENT
            # =================================

            action = choose_suppression(
                risk,
                condition
            )

            # =================================
            # RESPONSE + LOGGING
            # =================================

            if (
                stable_count >= REQUIRED_STABLE_FRAMES
                and class_name != last_response_class
            ):

                generate_response(
                    class_name,
                    confidence_value,
                    risk,
                    action
                )

                log_event(
                    class_name,
                    confidence_value,
                    risk,
                    action,
                    condition,
                    condition_confidence
                )

                last_response_class = class_name

            # =================================
            # ALARM LOGIC
            # =================================

            if (
                class_name == "Fire"
                and stable_count >= REQUIRED_STABLE_FRAMES
                and confidence_value >= LOCAL_ALARM_THRESHOLD
            ):

                start_alarm()

            else:

                stop_alarm()

            # =================================
            # DASHBOARD
            # =================================

            dashboard = draw_dashboard(
                frame,
                class_name,
                confidence_value,
                risk,
                condition,
                condition_confidence,
                action,
                stable_count,
                alarm_process is not None
            )

            # =================================
            # SHOW DASHBOARD
            # =================================

            cv2.imshow(
                "Multi-Agent Fire Safety System",
                dashboard
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    except KeyboardInterrupt:

        print("\nSystem interrupted by user.")

    except Exception as error:

        print("\nSYSTEM ERROR:", error)

        raise

    finally:

        # ====================================
        # CLEANUP
        # ====================================

        stop_alarm()

        if camera is not None:
            camera.release()

        cv2.destroyAllWindows()

        print()
        print("================================")
        print("SYSTEM STOPPED")
        print("================================")


# ============================================
# APPLICATION ENTRY POINT
# ============================================

if __name__ == "__main__":
    main()
