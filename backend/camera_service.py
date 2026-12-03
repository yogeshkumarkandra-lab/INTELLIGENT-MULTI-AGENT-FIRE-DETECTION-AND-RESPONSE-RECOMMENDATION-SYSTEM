
import cv2
import threading
import time

from collections import Counter, deque
from PIL import Image

from fire_model import load_model, predict_image

from agents.detection_agent import detect_fire
from agents.risk_agent import assess_risk
from agents.fire_analysis_agent import analyze_fire
from agents.condition_agent import analyze_condition
from agents.suppression_agent import choose_suppression
from agents.response_agent import generate_response
from agents.notification_service import notify_fire_emergency

from logger import log_event


# --------------------------------------------------
# DETECTION STABILITY CONFIGURATION
# --------------------------------------------------

# Dashboard-only orientation correction.
# True flips the streamed preview horizontally; set False if it looks reversed.
CAMERA_MIRROR = True

PREDICTION_WINDOW = 15

# Run MobileNetV2 inference every 150 milliseconds
PREDICTION_INTERVAL = 0.15

INITIAL_MIN_VOTES = 10

SWITCH_MIN_VOTES = 12
SWITCH_CONFIRM_FRAMES = 5

NO_FIRE_MIN_VOTES = 13
NO_FIRE_CONFIRM_FRAMES = 8

REQUIRED_STABLE_FRAMES = 8

LOCAL_ALARM_THRESHOLD = 0.60
FIRE_NOTIFICATION_THRESHOLD = 0.80

# --------------------------------------------------
# CONDITION ANALYSIS CONFIGURATION
# --------------------------------------------------

CONDITION_CHECK_INTERVAL = 2.0
REQUIRED_CONDITION_CONFIRMATIONS = 2

FIRE_CLASSES = [
    "Fire",
    "Smoke",
    "Artificial_Fire",
    "Safe_Fire"
]


class CameraService:

    def __init__(self):

        self.model = None
        self.camera = None

        self.running = False
        self.thread = None

        self.lock = threading.Lock()

        self.latest_frame = None
        self.latest_jpeg = None

        # Live browser location
        self.live_location = None
        self.live_location_updated_at = 0

        # Rolling prediction history
        self.prediction_history = deque(
            maxlen=PREDICTION_WINDOW
        )

        self.last_prediction = ""
        self.last_class = ""

        # Prediction interval control and cached detection results
        self.last_model_prediction_time = 0.0
        self.cached_detection_class = "Analyzing"
        self.cached_detection_stable = False
        self.cached_confidence = 0.0

        # Class-switch confirmation
        self.switch_candidate = ""
        self.switch_candidate_count = 0

        # Confidence averaging
        self.confidence_history = deque(
            maxlen=REQUIRED_STABLE_FRAMES
        )

        self.stable_count = 0

        # Condition stability
        self.last_condition_check = 0

        self.condition_candidate = ""
        self.condition_candidate_count = 0

        self.accepted_condition = "UNKNOWN"
        self.accepted_condition_confidence = 0

        self.accepted_condition_description = (
            "Waiting for stable detection"
        )

        # Cached analysis
        self.cached_risk = "UNKNOWN"
        self.cached_fire_type = "UNKNOWN"

        self.cached_analysis = "Waiting for stable detection"
        self.cached_recommendation = "Waiting for stable detection"
        self.cached_suppression = "Waiting"

        self.last_response_key = None
        self.last_processed_key = None

        # Fire notification tracking
        self.fire_notification_sent = False
        self.notification_status = "Not triggered"

        # Dashboard status
        self.status = {
            "camera": "Stopped",
            "detection": "Starting",
            "confidence": 0,
            "risk": "UNKNOWN",
            "fire_type": "UNKNOWN",
            "analysis": "Waiting for detection",
            "recommendation": "Waiting",
            "condition": "UNKNOWN",
            "condition_confidence": 0,
            "condition_description": "Not analyzed",
            "suppression": "Waiting",
            "stable_frames": 0,
            "required_frames": REQUIRED_STABLE_FRAMES,
            "alarm": False,
            "notification": "Not triggered",
            "agents": {
                "Detection Agent": "Ready",
                "Risk Assessment Agent": "Ready",
                "Fire Analysis Agent": "Ready",
                "Condition Agent": "Ready",
                "Suppression Agent": "Ready",
                "Response Agent": "Ready"
            }
        }

    # --------------------------------------------------
    # LIVE LOCATION METHODS
    # --------------------------------------------------

    def update_live_location(self, latitude, longitude):

        try:
            latitude = float(latitude)
            longitude = float(longitude)

            if not (-90 <= latitude <= 90):
                return False

            if not (-180 <= longitude <= 180):
                return False

            with self.lock:
                self.live_location = {
                    "latitude": latitude,
                    "longitude": longitude
                }

                self.live_location_updated_at = time.time()

            print("Live browser location updated.")

            return True

        except (TypeError, ValueError):
            return False

    def get_live_location(self):

        with self.lock:

            if self.live_location is None:
                return None

            # Reject locations older than two minutes
            if time.time() - self.live_location_updated_at > 120:
                return None

            return self.live_location.copy()

    # --------------------------------------------------
    # START CAMERA SERVICE
    # --------------------------------------------------

    def start(self):

        if self.running:
            return

        print("Loading AI model...")

        self.model = load_model()

        print("Opening camera...")

        self.camera = cv2.VideoCapture(0)

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not self.camera.isOpened():

            self.camera.release()
            self.camera = None

            raise RuntimeError("Camera could not be opened.")

        self.running = True

        with self.lock:
            self.status["camera"] = "Running"

        self.thread = threading.Thread(
            target=self._camera_loop,
            daemon=True
        )

        self.thread.start()

        print("Camera service started.")

    # --------------------------------------------------
    # STOP CAMERA SERVICE
    # --------------------------------------------------

    def stop(self):

        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=5)

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        with self.lock:
            self.status["camera"] = "Stopped"
            self.status["alarm"] = False
            self.latest_jpeg = None

        print("Camera service stopped.")

    # --------------------------------------------------
    # GET DASHBOARD STATUS
    # --------------------------------------------------

    def get_status(self):

        with self.lock:
            return {
                **self.status,
                "agents": self.status["agents"].copy()
            }

    # --------------------------------------------------
    # GET CAMERA FRAME
    # --------------------------------------------------

    def get_frame(self):

        with self.lock:
            return self.latest_jpeg

    # --------------------------------------------------
    # RESET CONDITION CANDIDATE
    # --------------------------------------------------

    def _prepare_condition_recheck(self):

        self.condition_candidate = ""
        self.condition_candidate_count = 0
        self.last_condition_check = 0

    # --------------------------------------------------
    # ROLLING-WINDOW FIRE DETECTION
    # --------------------------------------------------

    def _update_detection(self, predicted_class, confidence):

        self.prediction_history.append(
            (predicted_class, confidence)
        )

        prediction_counts = Counter(
            prediction
            for prediction, score in self.prediction_history
        )

        candidate_class, candidate_votes = (
            prediction_counts.most_common(1)[0]
        )

        # Initial detection
        if not self.last_class:

            self.stable_count = candidate_votes

            if candidate_votes >= INITIAL_MIN_VOTES:

                self.last_class = candidate_class
                self.confidence_history.clear()

                print(
                    "Initial detection confirmed:",
                    self.last_class
                )

                return self.last_class, True, True

            return "Analyzing", False, False

        # Existing class is still dominant
        if candidate_class == self.last_class:

            self.switch_candidate = ""
            self.switch_candidate_count = 0

            self.stable_count = prediction_counts.get(
                self.last_class, 0
            )

            if predicted_class == self.last_class:
                self.confidence_history.append(confidence)

            return self.last_class, True, False

        # Different class is trying to replace current class
        required_votes = SWITCH_MIN_VOTES
        required_confirmations = SWITCH_CONFIRM_FRAMES

        # Stronger confirmation before clearing fire
        if candidate_class == "No_Fire":

            required_votes = NO_FIRE_MIN_VOTES
            required_confirmations = NO_FIRE_CONFIRM_FRAMES

        if candidate_votes >= required_votes:

            if candidate_class == self.switch_candidate:
                self.switch_candidate_count += 1
            else:
                self.switch_candidate = candidate_class
                self.switch_candidate_count = 1

            if self.switch_candidate_count >= required_confirmations:

                previous_class = self.last_class

                self.last_class = candidate_class

                self.switch_candidate = ""
                self.switch_candidate_count = 0

                self.stable_count = candidate_votes
                self.confidence_history.clear()

                if predicted_class == candidate_class:
                    self.confidence_history.append(confidence)

                print(
                    "Detection changed:",
                    previous_class,
                    "->",
                    self.last_class
                )

                return self.last_class, True, True

        else:

            self.switch_candidate = ""
            self.switch_candidate_count = 0

        # Keep previous confirmed class
        self.stable_count = prediction_counts.get(
            self.last_class, 0
        )

        if predicted_class == self.last_class:
            self.confidence_history.append(confidence)

        return self.last_class, True, False

    # --------------------------------------------------
    # CONDITION ANALYSIS AGENT
    # --------------------------------------------------

    def _check_condition(self, pil_image, class_name):

        current_time = time.time()

        if (
            current_time - self.last_condition_check
            < CONDITION_CHECK_INTERVAL
        ):
            return False

        self.last_condition_check = current_time

        # Confirmed non-fire class
        if class_name == "No_Fire":

            changed = self.accepted_condition != "NO_FIRE"

            self.accepted_condition = "NO_FIRE"
            self.accepted_condition_confidence = 1.0

            self.accepted_condition_description = (
                "Normal scene detected"
            )

            self.condition_candidate = ""
            self.condition_candidate_count = 0

            if changed:
                print("Condition confirmed: NO_FIRE")

            return changed

        if class_name not in FIRE_CLASSES:
            return False

        condition, confidence, description = analyze_condition(
            pil_image,
            class_name
        )

        condition = str(condition).strip()

        # Preserve previous condition if uncertain
        if not condition or condition.upper() == "UNKNOWN":

            print(
                "Condition uncertain. Keeping previous condition."
            )

            self.condition_candidate = ""
            self.condition_candidate_count = 0

            return False

        # Confirmation tracking
        if condition == self.condition_candidate:
            self.condition_candidate_count += 1
        else:
            self.condition_candidate = condition
            self.condition_candidate_count = 1

        if (
            self.condition_candidate_count
            >= REQUIRED_CONDITION_CONFIRMATIONS
        ):

            changed = condition != self.accepted_condition

            self.accepted_condition = condition
            self.accepted_condition_confidence = confidence
            self.accepted_condition_description = description

            if changed:
                print("Confirmed fire condition:", condition)

            return changed

        return False

    # --------------------------------------------------
    # MULTI-AGENT ANALYSIS
    # --------------------------------------------------

    def _update_analysis(self, class_name, confidence):

        # Risk Assessment Agent
        self.cached_risk = assess_risk(
            class_name,
            confidence
        )

        # Fire Analysis Agent
        (
            self.cached_fire_type,
            self.cached_analysis,
            self.cached_recommendation
        ) = analyze_fire(
            class_name,
            confidence
        )

        # Suppression Agent
        self.cached_suppression = choose_suppression(
            self.cached_risk,
            self.accepted_condition
        )

        response_key = (
            class_name,
            self.cached_risk,
            self.accepted_condition
        )

        # Response Agent
        if response_key != self.last_response_key:

            response_result = generate_response(
                class_name,
                confidence,
                self.cached_risk,
                self.cached_suppression
            )

            if (
                isinstance(response_result, str)
                and response_result.strip()
            ):
                self.cached_recommendation = response_result

            # Logger
            log_event(
                class_name,
                confidence,
                self.cached_risk,
                self.cached_suppression,
                self.accepted_condition,
                self.accepted_condition_confidence
            )

            self.last_response_key = response_key

            print("Response updated:", response_key)

    # --------------------------------------------------
    # FIRE NOTIFICATION AGENT
    # --------------------------------------------------

    def _check_fire_notification(self, class_name, confidence):

        # Reset notification latch only after confirmed No_Fire
        if class_name == "No_Fire":

            if self.fire_notification_sent:
                print(
                    "Fire event cleared. Notification tracking reset."
                )

            self.fire_notification_sent = False
            self.notification_status = "Not triggered"

            return

        # Only the Fire class triggers this notification
        if class_name != "Fire":
            return

        # Do not send repeated notifications
        if self.fire_notification_sent:
            return

        # Check 80% confidence threshold
        if confidence < FIRE_NOTIFICATION_THRESHOLD:
            return

        # Obtain fresh browser location
        location = self.get_live_location()

        if location is None:

            self.notification_status = "Waiting for live location"

            print(
                "Fire detected, but waiting for fresh browser location."
            )

            return

        print("\nFire notification threshold reached.")

        try:

            result = notify_fire_emergency(
                class_name,
                confidence,
                self.cached_risk,
                location=location
            )

            self.notification_status = result.get(
                "status",
                "Unknown"
            )

            # Mark this event as processed only when the
            # notification service reports completion.
            if self.notification_status in (
                "Email sent",
                "Partially failed",
                "Dry run"
            ):
                self.fire_notification_sent = True

            print(
                "Notification status:",
                self.notification_status
            )

        except Exception as error:

            self.notification_status = "Failed"

            print(
                "Fire notification error:",
                error
            )

    # --------------------------------------------------
    # MAIN CAMERA PROCESSING LOOP
    # --------------------------------------------------

    def _camera_loop(self):

        while self.running:

            ret, frame = self.camera.read()

            if not ret:

                with self.lock:
                    self.status["camera"] = "Camera read error"

                time.sleep(0.1)

                continue

            try:

                # Convert camera frame to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                pil_image = Image.fromarray(rgb_frame)

                # Run MobileNetV2 only at the configured interval.
                # Camera capture and dashboard streaming continue every loop.
                current_time = time.time()
                class_changed = False

                if (
                    current_time - self.last_model_prediction_time
                    >= PREDICTION_INTERVAL
                ):
                    predicted_class, confidence = predict_image(
                        pil_image,
                        self.model
                    )

                    self.last_model_prediction_time = current_time
                    self.last_prediction = predicted_class

                    (
                        self.cached_detection_class,
                        self.cached_detection_stable,
                        class_changed
                    ) = self._update_detection(
                        predicted_class,
                        confidence
                    )

                    self.cached_confidence = confidence

                # Reuse the most recent prediction between inference runs.
                class_name = self.cached_detection_class
                stable = self.cached_detection_stable
                confidence = self.cached_confidence

                # Calculate average confidence
                if self.confidence_history:

                    average_confidence = (
                        sum(self.confidence_history)
                        / len(self.confidence_history)
                    )

                else:
                    average_confidence = confidence

                # ----------------------------------
                # RUN MULTI-AGENT WORKFLOW
                # ----------------------------------

                if stable:

                    if class_changed:

                        self._prepare_condition_recheck()
                        self.last_processed_key = None

                    # Detection Agent
                    detection_result, detection_confidence = detect_fire(
                        class_name,
                        average_confidence
                    )

                    # Condition Agent
                    condition_changed = self._check_condition(
                        pil_image,
                        class_name
                    )

                    state_key = (
                        class_name,
                        self.accepted_condition
                    )

                    if state_key != self.last_processed_key:

                        self._update_analysis(
                            class_name,
                            average_confidence
                        )

                        self.last_processed_key = state_key

                    elif condition_changed:

                        self._update_analysis(
                            class_name,
                            average_confidence
                        )

                        self.last_processed_key = state_key

                    # Fire notification
                    self._check_fire_notification(
                        class_name,
                        average_confidence
                    )

                else:

                    detection_result = (
                        "Waiting for stable detection"
                    )

                # ----------------------------------
                # LOCAL FIRE ALARM
                # ----------------------------------

                alarm_active = (
                    stable
                    and class_name == "Fire"
                    and average_confidence >= LOCAL_ALARM_THRESHOLD
                )

                # ----------------------------------
                # AGENT STATUS
                # ----------------------------------

                if stable:

                    agent_status = {
                        "Detection Agent": "Active",
                        "Risk Assessment Agent": "Active",
                        "Fire Analysis Agent": "Active",
                        "Condition Agent": "Active",
                        "Suppression Agent": "Active",
                        "Response Agent": "Active"
                    }

                else:

                    agent_status = {
                        "Detection Agent": "Checking",
                        "Risk Assessment Agent": "Waiting",
                        "Fire Analysis Agent": "Waiting",
                        "Condition Agent": "Waiting",
                        "Suppression Agent": "Waiting",
                        "Response Agent": "Waiting"
                    }

                # ----------------------------------
                # UPDATE DASHBOARD STATUS
                # ----------------------------------

                new_status = {

                    "camera": "Running",

                    "detection": class_name,

                    "confidence": round(
                        average_confidence * 100,
                        2
                    ),

                    "risk": self.cached_risk,

                    "fire_type": self.cached_fire_type,

                    "analysis": self.cached_analysis,

                    "recommendation": self.cached_recommendation,

                    "condition": self.accepted_condition,

                    "condition_confidence": round(
                        self.accepted_condition_confidence * 100,
                        2
                    ),

                    "condition_description": (
                        self.accepted_condition_description
                    ),

                    "suppression": self.cached_suppression,

                    "stable_frames": min(
                        self.stable_count,
                        REQUIRED_STABLE_FRAMES
                    ),

                    "required_frames": REQUIRED_STABLE_FRAMES,

                    "alarm": alarm_active,

                    "notification": self.notification_status,

                    "agents": agent_status
                }

                with self.lock:
                    self.status = new_status

                # ----------------------------------
                # ENCODE CAMERA FRAME
                # ----------------------------------

                # Correct the dashboard preview only. Keep the original
                # frame unchanged for MobileNetV2 and condition analysis.
                dashboard_frame = (
                    cv2.flip(frame, 1) if CAMERA_MIRROR else frame
                )

                success, buffer = cv2.imencode(
                    ".jpg",
                    dashboard_frame
                )

                if success:

                    with self.lock:
                        self.latest_jpeg = buffer.tobytes()

            except Exception as error:

                print(
                    "Camera processing error:",
                    error
                )

                with self.lock:
                    self.status["analysis"] = str(error)

                time.sleep(0.1)

        print("Camera processing loop ended.")


# --------------------------------------------------
# CAMERA SERVICE INSTANCE
# --------------------------------------------------

camera_service = CameraService()
