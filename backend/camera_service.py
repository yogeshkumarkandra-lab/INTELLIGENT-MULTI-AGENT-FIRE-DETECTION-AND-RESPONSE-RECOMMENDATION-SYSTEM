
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
# CONFIGURATION
# --------------------------------------------------

CAMERA_MIRROR = True

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

PREDICTION_WINDOW = 15
PREDICTION_INTERVAL = 0.15

INITIAL_MIN_VOTES = 10

SWITCH_MIN_VOTES = 12
SWITCH_CONFIRM_FRAMES = 5

NO_FIRE_MIN_VOTES = 13
NO_FIRE_CONFIRM_FRAMES = 8

REQUIRED_STABLE_FRAMES = 8

LOCAL_ALARM_THRESHOLD = 0.60
FIRE_NOTIFICATION_THRESHOLD = 0.80

CONDITION_CHECK_INTERVAL = 2.0
REQUIRED_CONDITION_CONFIRMATIONS = 2

JPEG_ENCODE_INTERVAL = 0.05
JPEG_QUALITY = 80

FIRE_CLASSES = [
    "Fire",
    "Smoke",
    "Artificial_Fire",
    "Safe_Fire"
]

VALID_CONDITIONS = [
    "KITCHEN_OIL",
    "FLAMMABLE_LIQUID",
    "ELECTRICAL",
    "ORDINARY_SOLID",
    "GAS"
]


# --------------------------------------------------
# CAMERA SERVICE
# --------------------------------------------------

class CameraService:

    def __init__(self):

        self.model = None
        self.camera = None
        self.running = False

        self.capture_thread = None
        self.processing_thread = None

        self.lock = threading.RLock()

        # ------------------------------------------
        # CAMERA FRAMES
        # ------------------------------------------

        self.latest_frame = None
        self.latest_jpeg = None

        self.frame_sequence = 0
        self.processed_sequence = -1

        # ------------------------------------------
        # LOCATION
        # ------------------------------------------

        self.live_location = None
        self.live_location_updated_at = 0

        # ------------------------------------------
        # DETECTION HISTORY
        # ------------------------------------------

        self.prediction_history = deque(
            maxlen=PREDICTION_WINDOW
        )

        self.confidence_history = deque(
            maxlen=REQUIRED_STABLE_FRAMES
        )

        self.last_class = ""
        self.last_prediction = ""

        self.last_model_prediction_time = 0

        self.cached_detection_class = "Analyzing"
        self.cached_detection_stable = False
        self.cached_confidence = 0.0

        self.stable_count = 0

        # ------------------------------------------
        # CLASS SWITCHING
        # ------------------------------------------

        self.switch_candidate = ""
        self.switch_candidate_count = 0

        # ------------------------------------------
        # CONDITION ANALYSIS
        # ------------------------------------------

        self.last_condition_check = 0

        self.condition_candidate = ""
        self.condition_candidate_count = 0

        self.accepted_condition = "UNKNOWN"
        self.accepted_condition_confidence = 0.0

        self.accepted_condition_description = (
            "Waiting for stable fire detection."
        )

        self.condition_worker_running = False
        self.condition_worker = None

        self.condition_result = None
        self.condition_generation = 0

        # ------------------------------------------
        # ANALYSIS CACHE
        # ------------------------------------------

        self.cached_risk = "UNKNOWN"
        self.cached_fire_type = "UNKNOWN"

        self.cached_analysis = "Waiting for stable detection."
        self.cached_recommendation = "Waiting for detection."
        self.cached_suppression = "Waiting"

        self.last_response_key = None
        self.last_processed_key = None

        # ------------------------------------------
        # NOTIFICATION
        # ------------------------------------------

        self.fire_notification_sent = False
        self.notification_status = "Not triggered"

        self.notification_worker_running = False
        self.notification_worker = None
        self.notification_result = None

        # ------------------------------------------
        # DASHBOARD
        # ------------------------------------------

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

    # ==================================================
    # LOCATION
    # ==================================================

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

            if time.time() - self.live_location_updated_at > 120:
                return None

            return self.live_location.copy()

    # ==================================================
    # START CAMERA
    # ==================================================

    def start(self):

        if self.running:
            return

        print("Loading AI model...")

        self.model = load_model()

        print("Opening camera...")

        camera = cv2.VideoCapture(0)

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        camera.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1
        )

        if not camera.isOpened():

            camera.release()

            raise RuntimeError(
                "Camera could not be opened."
            )

        self.camera = camera
        self.running = True

        with self.lock:

            self.status["camera"] = "Running"

        self.capture_thread = threading.Thread(
            target=self._capture_loop,
            name="FireCameraCapture",
            daemon=True
        )

        self.processing_thread = threading.Thread(
            target=self._camera_loop,
            name="FireAIProcessing",
            daemon=True
        )

        self.capture_thread.start()
        self.processing_thread.start()

        print("Camera service started.")

    # ==================================================
    # STOP CAMERA
    # ==================================================

    def stop(self):

        print("Stopping camera service...")

        self.running = False

        with self.lock:

            self.condition_generation += 1

            self.condition_result = None

        current_thread = threading.current_thread()

        workers = [
            self.capture_thread,
            self.processing_thread,
            self.condition_worker,
            self.notification_worker
        ]

        for worker in workers:

            if (
                worker is not None
                and worker.is_alive()
                and worker is not current_thread
            ):

                worker.join(timeout=5)

        camera = self.camera
        self.camera = None

        if camera is not None:
            camera.release()

        with self.lock:

            self.status["camera"] = "Stopped"
            self.status["alarm"] = False

            self.latest_jpeg = None
            self.latest_frame = None

            self.condition_worker_running = False
            self.notification_worker_running = False

        print("Camera service stopped.")

    # ==================================================
    # DASHBOARD METHODS
    # ==================================================

    def get_status(self):

        with self.lock:

            return {
                **self.status,
                "agents": self.status["agents"].copy()
            }

    def get_frame(self):

        with self.lock:

            return self.latest_jpeg

    # ==================================================
    # CAMERA CAPTURE THREAD
    # ==================================================

    def _capture_loop(self):

        print("Camera capture thread started.")

        while self.running:

            camera = self.camera

            if camera is None:
                break

            ret, frame = camera.read()

            if not ret:

                with self.lock:
                    self.status["camera"] = "Camera read error"

                time.sleep(0.05)
                continue

            with self.lock:

                self.latest_frame = frame
                self.frame_sequence += 1

        print("Camera capture thread ended.")

    # ==================================================
    # DETECTION STABILITY
    # ==================================================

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

        # ------------------------------------------
        # INITIAL DETECTION
        # ------------------------------------------

        if not self.last_class:

            self.stable_count = candidate_votes

            if candidate_votes >= INITIAL_MIN_VOTES:

                self.last_class = candidate_class
                self.confidence_history.clear()

                self.confidence_history.append(confidence)

                print(
                    "Initial detection confirmed:",
                    self.last_class
                )

                return self.last_class, True, True

            return "Analyzing", False, False

        # ------------------------------------------
        # SAME DETECTION
        # ------------------------------------------

        if candidate_class == self.last_class:

            self.switch_candidate = ""
            self.switch_candidate_count = 0

            self.stable_count = prediction_counts.get(
                self.last_class,
                0
            )

            if predicted_class == self.last_class:
                self.confidence_history.append(confidence)

            return self.last_class, True, False

        # ------------------------------------------
        # NEW DETECTION CANDIDATE
        # ------------------------------------------

        required_votes = SWITCH_MIN_VOTES
        required_confirmations = SWITCH_CONFIRM_FRAMES

        if candidate_class == "No_Fire":

            required_votes = NO_FIRE_MIN_VOTES
            required_confirmations = NO_FIRE_CONFIRM_FRAMES

        if candidate_votes >= required_votes:

            if candidate_class == self.switch_candidate:

                self.switch_candidate_count += 1

            else:

                self.switch_candidate = candidate_class
                self.switch_candidate_count = 1

            if (
                self.switch_candidate_count
                >= required_confirmations
            ):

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

        self.stable_count = prediction_counts.get(
            self.last_class,
            0
        )

        if predicted_class == self.last_class:
            self.confidence_history.append(confidence)

        return self.last_class, True, False

    # ==================================================
    # RESET CONDITION ANALYSIS
    # ==================================================

    def _prepare_condition_recheck(self):

        with self.lock:

            self.condition_generation += 1
            self.condition_result = None

        self.condition_candidate = ""
        self.condition_candidate_count = 0
        self.last_condition_check = 0

        self.accepted_condition = "UNKNOWN"
        self.accepted_condition_confidence = 0.0

        self.accepted_condition_description = (
            "New fire event detected. Waiting for CLIP analysis."
        )

        print("Fire condition analysis reset.")

    # ==================================================
    # CONDITION WORKER
    # ==================================================

    def _condition_worker_task(
        self,
        pil_image,
        class_name,
        generation
    ):

        result = None

        try:

            print(
                "Condition Agent: CLIP analysis started."
            )

            result = analyze_condition(
                pil_image,
                class_name
            )

            print(
                "Condition Agent result:",
                result
            )

            if (
                not isinstance(result, (tuple, list))
                or len(result) != 3
            ):

                raise ValueError(
                    "Condition Agent must return "
                    "(condition, confidence, description)."
                )

        except Exception as error:

            print(
                "Condition Agent worker failed:",
                repr(error)
            )

            result = (
                "UNKNOWN",
                0.0,
                f"Condition worker error: {error}"
            )

        finally:

            with self.lock:

                if (
                    self.running
                    and generation == self.condition_generation
                    and result is not None
                ):

                    self.condition_result = result

                self.condition_worker_running = False

    # ==================================================
    # CONDITION AGENT
    # ==================================================

    def _check_condition(self, pil_image, class_name):

        current_time = time.time()

        # ------------------------------------------
        # NO FIRE
        # ------------------------------------------

        if class_name == "No_Fire":

            changed = (
                self.accepted_condition != "NO_FIRE"
            )

            self.accepted_condition = "NO_FIRE"
            self.accepted_condition_confidence = 1.0

            self.accepted_condition_description = (
                "Normal scene detected."
            )

            self.condition_candidate = ""
            self.condition_candidate_count = 0
            self.last_condition_check = 0

            with self.lock:

                self.condition_result = None
                self.condition_generation += 1

            if changed:
                print("Condition confirmed: NO_FIRE")

            return changed

        # ------------------------------------------
        # UNSUPPORTED DETECTION
        # ------------------------------------------

        if class_name not in FIRE_CLASSES:
            return False

        # ------------------------------------------
        # CONSUME COMPLETED CLIP RESULT
        # ------------------------------------------

        with self.lock:

            result = self.condition_result
            self.condition_result = None

        if result is not None:

            try:

                condition, confidence, description = result

                condition = str(condition).strip().upper()
                confidence = float(confidence)
                description = str(description)

                confidence = max(
                    0.0,
                    min(1.0, confidence)
                )

                # ----------------------------------
                # UNKNOWN RESULT
                # ----------------------------------

                if condition == "UNKNOWN":

                    self.condition_candidate = ""
                    self.condition_candidate_count = 0

                    changed = (
                        self.accepted_condition != "UNKNOWN"
                        or self.accepted_condition_description != description
                    )

                    self.accepted_condition = "UNKNOWN"

                    self.accepted_condition_confidence = confidence

                    self.accepted_condition_description = description

                    print(
                        "Condition Agent returned UNKNOWN:",
                        description
                    )

                    return changed

                # ----------------------------------
                # INVALID CONDITION
                # ----------------------------------

                if condition not in VALID_CONDITIONS:

                    raise ValueError(
                        f"Unsupported CLIP condition: {condition}"
                    )

                # ----------------------------------
                # CONFIRM CONDITION TWICE
                # ----------------------------------

                if condition == self.condition_candidate:

                    self.condition_candidate_count += 1

                else:

                    self.condition_candidate = condition
                    self.condition_candidate_count = 1

                if (
                    self.condition_candidate_count
                    >= REQUIRED_CONDITION_CONFIRMATIONS
                ):

                    changed = (
                        condition != self.accepted_condition
                    )

                    self.accepted_condition = condition

                    self.accepted_condition_confidence = confidence

                    self.accepted_condition_description = description

                    self.condition_candidate = ""
                    self.condition_candidate_count = 0

                    if changed:

                        print(
                            "Confirmed fire condition:",
                            condition
                        )

                    return changed

                else:

                    self.accepted_condition_description = (
                        f"Condition candidate {condition}. "
                        f"Confirmation "
                        f"{self.condition_candidate_count}/"
                        f"{REQUIRED_CONDITION_CONFIRMATIONS}."
                    )

            except (TypeError, ValueError) as error:

                print(
                    "Invalid condition result:",
                    repr(error)
                )

                self.condition_candidate = ""
                self.condition_candidate_count = 0

                self.accepted_condition = "UNKNOWN"
                self.accepted_condition_confidence = 0.0

                self.accepted_condition_description = (
                    f"Invalid condition result: {error}"
                )

                return True

        # ------------------------------------------
        # START NEXT CLIP ANALYSIS
        # ------------------------------------------

        with self.lock:

            if (
                not self.condition_worker_running
                and current_time - self.last_condition_check
                >= CONDITION_CHECK_INTERVAL
                and self.running
            ):

                self.condition_worker_running = True

                self.last_condition_check = current_time

                generation = self.condition_generation

                worker = threading.Thread(
                    target=self._condition_worker_task,
                    args=(
                        pil_image.copy(),
                        class_name,
                        generation
                    ),
                    name="FireConditionWorker",
                    daemon=True
                )

                self.condition_worker = worker

                try:

                    worker.start()

                    self.accepted_condition_description = (
                        "CLIP is analyzing the current fire image."
                    )

                except Exception as error:

                    self.condition_worker_running = False
                    self.condition_worker = None

                    self.accepted_condition = "UNKNOWN"
                    self.accepted_condition_confidence = 0.0

                    self.accepted_condition_description = (
                        f"Could not start condition analysis: {error}"
                    )

                    print(
                        "Could not start condition worker:",
                        repr(error)
                    )

                    return True

        return False

    # ==================================================
    # MULTI-AGENT ANALYSIS
    # ==================================================

    def _update_analysis(self, class_name, confidence):

        self.cached_risk = assess_risk(
            class_name,
            confidence
        )

        (
            self.cached_fire_type,
            self.cached_analysis,
            self.cached_recommendation
        ) = analyze_fire(
            class_name,
            confidence
        )

        self.cached_suppression = choose_suppression(
            self.cached_risk,
            self.accepted_condition
        )

        response_key = (
            class_name,
            self.cached_risk,
            self.accepted_condition
        )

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

            log_event(
                class_name,
                confidence,
                self.cached_risk,
                self.cached_suppression,
                self.accepted_condition,
                self.accepted_condition_confidence
            )

            self.last_response_key = response_key

            print(
                "Response updated:",
                response_key
            )

    # ==================================================
    # NOTIFICATION WORKER
    # ==================================================

    def _notification_worker_task(
        self,
        class_name,
        confidence,
        risk,
        location
    ):

        result = None

        try:

            result = notify_fire_emergency(
                class_name,
                confidence,
                risk,
                location=location
            )

        except Exception as error:

            print(
                "Fire notification error:",
                repr(error)
            )

            result = {
                "status": "Failed",
                "message": str(error)
            }

        finally:

            with self.lock:

                if self.running:
                    self.notification_result = result

                self.notification_worker_running = False

    # ==================================================
    # NOTIFICATION AGENT
    # ==================================================

    def _check_fire_notification(self, class_name, confidence):

        with self.lock:

            result = self.notification_result
            self.notification_result = None

        if result is not None:

            if isinstance(result, dict):

                self.notification_status = result.get(
                    "status",
                    "Unknown"
                )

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

            else:

                self.notification_status = "Failed"

        # ------------------------------------------
        # RESET AFTER NO FIRE
        # ------------------------------------------

        if class_name == "No_Fire":

            if self.fire_notification_sent:

                print(
                    "Fire event cleared. "
                    "Notification tracking reset."
                )

            self.fire_notification_sent = False
            self.notification_status = "Not triggered"

            return

        if class_name != "Fire":
            return

        if self.fire_notification_sent:
            return

        if confidence < FIRE_NOTIFICATION_THRESHOLD:
            return

        with self.lock:

            if self.notification_worker_running:
                return

        location = self.get_live_location()

        if location is None:

            self.notification_status = (
                "Waiting for live location"
            )

            return

        print(
            "Fire notification threshold reached."
        )

        with self.lock:

            if self.notification_worker_running:
                return

            self.notification_worker_running = True

            worker = threading.Thread(
                target=self._notification_worker_task,
                args=(
                    class_name,
                    confidence,
                    self.cached_risk,
                    location
                ),
                name="FireNotificationWorker",
                daemon=True
            )

            self.notification_worker = worker

            try:

                worker.start()

            except Exception as error:

                self.notification_worker_running = False
                self.notification_worker = None

                self.notification_status = "Failed"

                print(
                    "Could not start notification worker:",
                    repr(error)
                )

    # ==================================================
    # DASHBOARD UPDATE
    # ==================================================

    def _update_dashboard(
        self,
        class_name,
        confidence,
        stable,
        alarm_active
    ):

        if stable:

            agent_status = {
                "Detection Agent": "Active",
                "Risk Assessment Agent": "Active",
                "Fire Analysis Agent": "Active",
                "Condition Agent": (
                    "Analyzing"
                    if self.condition_worker_running
                    else "Active"
                ),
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

        new_status = {

            "camera": "Running",

            "detection": class_name,

            "confidence": round(
                confidence * 100,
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

    # ==================================================
    # MAIN AI PROCESSING THREAD
    # ==================================================

    def _camera_loop(self):

        print("AI processing thread started.")

        last_jpeg_time = 0

        while self.running:

            # ------------------------------------------
            # GET LATEST CAMERA FRAME
            # ------------------------------------------

            with self.lock:

                if self.latest_frame is None:

                    frame = None
                    sequence = -1

                else:

                    frame = self.latest_frame.copy()
                    sequence = self.frame_sequence

            if frame is None:

                time.sleep(0.01)
                continue

            if sequence == self.processed_sequence:

                time.sleep(0.005)
                continue

            self.processed_sequence = sequence

            try:

                current_time = time.time()
                class_changed = False

                # --------------------------------------
                # MOBILENETV2 PREDICTION
                # --------------------------------------

                if (
                    current_time - self.last_model_prediction_time
                    >= PREDICTION_INTERVAL
                ):

                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    pil_image = Image.fromarray(
                        rgb_frame
                    )

                    start_time = time.time()

                    predicted_class, confidence = predict_image(
                        pil_image,
                        self.model
                    )

                    inference_time = (
                        time.time() - start_time
                    )

                    self.last_model_prediction_time = time.time()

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

                    print(
                        f"MobileNet inference: "
                        f"{inference_time:.3f}s"
                    )

                # --------------------------------------
                # REUSE DETECTION
                # --------------------------------------

                class_name = self.cached_detection_class

                stable = self.cached_detection_stable

                confidence = self.cached_confidence

                if self.confidence_history:

                    average_confidence = (
                        sum(self.confidence_history)
                        / len(self.confidence_history)
                    )

                else:

                    average_confidence = confidence

                # --------------------------------------
                # MULTI-AGENT WORKFLOW
                # --------------------------------------

                if stable:

                    if class_changed:

                        self._prepare_condition_recheck()

                        self.last_processed_key = None

                        self.last_response_key = None

                    # Detection Agent
                    detect_fire(
                        class_name,
                        average_confidence
                    )

                    # Use the latest frame for CLIP.
                    current_pil_image = Image.fromarray(
                        cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )
                    )

                    # Condition Agent
                    condition_changed = self._check_condition(
                        current_pil_image,
                        class_name
                    )

                    state_key = (
                        class_name,
                        self.accepted_condition
                    )

                    if (
                        state_key != self.last_processed_key
                        or condition_changed
                    ):

                        self._update_analysis(
                            class_name,
                            average_confidence
                        )

                        self.last_processed_key = state_key

                    # Notification Agent
                    self._check_fire_notification(
                        class_name,
                        average_confidence
                    )

                # --------------------------------------
                # LOCAL ALARM
                # --------------------------------------

                alarm_active = (
                    stable
                    and class_name == "Fire"
                    and average_confidence >= LOCAL_ALARM_THRESHOLD
                )

                # --------------------------------------
                # UPDATE DASHBOARD
                # --------------------------------------

                self._update_dashboard(
                    class_name,
                    average_confidence,
                    stable,
                    alarm_active
                )

                # --------------------------------------
                # JPEG STREAM
                # --------------------------------------

                if (
                    time.time() - last_jpeg_time
                    >= JPEG_ENCODE_INTERVAL
                ):

                    dashboard_frame = (
                        cv2.flip(frame, 1)
                        if CAMERA_MIRROR
                        else frame
                    )

                    success, buffer = cv2.imencode(
                        ".jpg",
                        dashboard_frame,
                        [
                            cv2.IMWRITE_JPEG_QUALITY,
                            JPEG_QUALITY
                        ]
                    )

                    if success:

                        with self.lock:

                            self.latest_jpeg = buffer.tobytes()

                    last_jpeg_time = time.time()

            except Exception as error:

                print(
                    "Camera processing error:",
                    repr(error)
                )

                with self.lock:

                    self.status["analysis"] = str(error)

                time.sleep(0.05)

        print("AI processing thread ended.")


# ==================================================
# SHARED CAMERA INSTANCE
# ==================================================

camera_service = CameraService()
