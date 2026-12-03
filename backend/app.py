
from pathlib import Path
import sys
import time
import threading

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from backend.camera_service import camera_service


FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Intelligent Multi-Agent Fire and Gas Safety System",
    version="2.1.0"
)


# --------------------------------------------------
# GAS SIMULATION SETTINGS
# --------------------------------------------------

gas_lock = threading.Lock()

gas_data = {
    "level": 0,
    "threshold": 60,
    "leakage_detected": False,
    "status": "Normal",
    "message": "No simulated gas leakage",
    "last_alert_time": None
}


class GasLevelRequest(BaseModel):
    level: float = Field(ge=0, le=100)


class GasThresholdRequest(BaseModel):
    threshold: float = Field(gt=0, le=100)


# --------------------------------------------------
# LIVE LOCATION REQUEST
# --------------------------------------------------

class LocationRequest(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


# --------------------------------------------------
# SERVE FRONTEND
# --------------------------------------------------

app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static"
)


@app.get("/", response_class=HTMLResponse)
def home():

    index_file = FRONTEND_DIR / "index.html"

    return index_file.read_text(encoding="utf-8")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():

    return {
        "status": "Backend running",
        "project": "Multi-Agent Fire and Gas Safety System"
    }


# --------------------------------------------------
# LIVE LOCATION API
# --------------------------------------------------

@app.post("/api/location")
def update_location(request: LocationRequest):

    success = camera_service.update_live_location(
        request.latitude,
        request.longitude
    )

    if not success:
        return {
            "success": False,
            "message": "Invalid live location"
        }

    print("Live browser location received.")

    return {
        "success": True,
        "message": "Live location updated successfully"
    }


# --------------------------------------------------
# COMBINED DASHBOARD STATUS
# --------------------------------------------------

@app.get("/api/status")
def get_status():

    fire_status = camera_service.get_status()

    with gas_lock:
        current_gas_status = gas_data.copy()

    fire_status["gas"] = current_gas_status

    return fire_status


# --------------------------------------------------
# GAS STATUS
# --------------------------------------------------

@app.get("/api/gas/status")
def get_gas_status():

    with gas_lock:
        return gas_data.copy()


# --------------------------------------------------
# UPDATE SIMULATED GAS LEVEL
# --------------------------------------------------

@app.post("/api/gas/level")
def update_gas_level(request: GasLevelRequest):

    with gas_lock:

        previous_alert = gas_data["leakage_detected"]

        gas_data["level"] = round(request.level, 2)

        if gas_data["level"] >= gas_data["threshold"]:

            gas_data["leakage_detected"] = True
            gas_data["status"] = "GAS LEAKAGE DETECTED"

            gas_data["message"] = (
                "Simulated gas level exceeded the configured threshold"
            )

            if not previous_alert:

                gas_data["last_alert_time"] = time.strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

                print("================================")
                print(" SIMULATED GAS LEAKAGE ALERT")
                print("================================")
                print("Gas Level:", gas_data["level"], "%")
                print("Threshold:", gas_data["threshold"], "%")
                print("Action: GAS SAFETY ALERT - SIMULATION")
                print("================================")

        else:

            gas_data["leakage_detected"] = False
            gas_data["status"] = "Normal"

            gas_data["message"] = (
                "Simulated gas level is below the configured threshold"
            )

    return {
        "success": True,
        "gas": gas_data.copy()
    }


# --------------------------------------------------
# CONFIGURE GAS ALERT THRESHOLD
# --------------------------------------------------

@app.post("/api/gas/threshold")
def update_gas_threshold(request: GasThresholdRequest):

    with gas_lock:

        gas_data["threshold"] = round(request.threshold, 2)

        if gas_data["level"] >= gas_data["threshold"]:

            gas_data["leakage_detected"] = True
            gas_data["status"] = "GAS LEAKAGE DETECTED"

            gas_data["message"] = (
                "Simulated gas level exceeded the configured threshold"
            )

        else:

            gas_data["leakage_detected"] = False
            gas_data["status"] = "Normal"

            gas_data["message"] = (
                "Simulated gas level is below the configured threshold"
            )

    print(
        "Gas alert threshold updated:",
        gas_data["threshold"],
        "%"
    )

    return {
        "success": True,
        "gas": gas_data.copy()
    }


# --------------------------------------------------
# CAMERA VIDEO FEED
# --------------------------------------------------

@app.get("/video_feed")
def video_feed():

    def generate_frames():

        while True:

            frame = camera_service.get_frame()

            if frame is None:

                time.sleep(0.1)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + frame
                + b"\r\n"
            )

            time.sleep(0.03)

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# --------------------------------------------------
# START CAMERA
# --------------------------------------------------

@app.on_event("startup")
def startup_event():

    try:

        camera_service.start()

    except Exception as error:

        print("Camera startup failed:", error)


# --------------------------------------------------
# STOP CAMERA
# --------------------------------------------------

@app.on_event("shutdown")
def shutdown_event():

    camera_service.stop()
