
const API_URL = "/api/status";

// --------------------------------------------------
// FIRE ALARM SOUND SYSTEM
// --------------------------------------------------

let audioContext = null;
let alarmOscillator = null;
let alarmGain = null;
let alarmInterval = null;

let soundEnabled = false;
let fireAlarmActive = false;

const soundButton = document.getElementById("soundToggle");

if (soundButton) {
    soundButton.addEventListener("click", async function () {
        try {
            if (!audioContext) {
                const AudioContextClass =
                    window.AudioContext || window.webkitAudioContext;

                audioContext = new AudioContextClass();
            }

            await audioContext.resume();

            soundEnabled = !soundEnabled;

            if (soundEnabled) {
                soundButton.textContent = "Disable Alarm Sound";
                soundButton.classList.add("enabled");

                if (fireAlarmActive) {
                    startFireAlarm();
                }
            } else {
                soundButton.textContent = "Enable Alarm Sound";
                soundButton.classList.remove("enabled");

                stopFireAlarm();
            }
        } catch (error) {
            console.error("Audio initialization failed:", error);
            alert("Unable to enable alarm sound. Check browser audio settings.");
        }
    });
}

// Start repeating fire alarm
function startFireAlarm() {
    if (!soundEnabled || !audioContext || alarmOscillator) {
        return;
    }

    alarmOscillator = audioContext.createOscillator();
    alarmGain = audioContext.createGain();

    alarmOscillator.type = "square";
    alarmOscillator.frequency.value = 880;

    alarmGain.gain.value = 0;

    alarmOscillator.connect(alarmGain);
    alarmGain.connect(audioContext.destination);

    alarmOscillator.start();

    let beepOn = false;

    alarmInterval = setInterval(() => {
        if (!alarmGain || !audioContext) return;

        beepOn = !beepOn;

        alarmGain.gain.setTargetAtTime(
            beepOn ? 0.15 : 0,
            audioContext.currentTime,
            0.02
        );
    }, 400);
}

// Stop fire alarm
function stopFireAlarm() {
    if (alarmInterval) {
        clearInterval(alarmInterval);
        alarmInterval = null;
    }

    if (alarmGain && audioContext) {
        alarmGain.gain.setTargetAtTime(
            0,
            audioContext.currentTime,
            0.02
        );
    }

    if (alarmOscillator) {
        try {
            alarmOscillator.stop();
        } catch (error) {
            console.log("Alarm already stopped");
        }

        alarmOscillator.disconnect();
        alarmOscillator = null;
    }

    if (alarmGain) {
        alarmGain.disconnect();
        alarmGain = null;
    }
}

// Receive fire alarm state from backend
function updateFireAlarm(isActive) {
    fireAlarmActive = Boolean(isActive);

    if (fireAlarmActive && soundEnabled) {
        startFireAlarm();
    } else {
        stopFireAlarm();
    }
}

// --------------------------------------------------
// LIVE BROWSER LOCATION
// --------------------------------------------------

let locationTimer = null;
let locationRequestInProgress = false;
let locationPermissionDenied = false;

async function sendLocationToBackend(latitude, longitude) {
    try {
        const response = await fetch("/api/location", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                latitude: latitude,
                longitude: longitude
            })
        });

        if (!response.ok) {
            throw new Error("Backend rejected the location");
        }

        const result = await response.json();

        if (result.success) {
            setText("locationStatus", "Live location updated");
            console.log("Live browser location sent to backend.");
        } else {
            setText("locationStatus", "Location update failed");
            console.error("Location update failed:", result.message);
        }
    } catch (error) {
        setText("locationStatus", "Unable to send location");
        console.error("Location API error:", error);
    }
}

function requestLiveLocation() {
    if (!navigator.geolocation) {
        setText("locationStatus", "Geolocation is not supported");
        return;
    }

    if (locationPermissionDenied) {
        return;
    }

    if (locationRequestInProgress) {
        return;
    }

    locationRequestInProgress = true;
    setText("locationStatus", "Requesting browser location...");

    navigator.geolocation.getCurrentPosition(
        async function (position) {
            locationRequestInProgress = false;

            const latitude = position.coords.latitude;
            const longitude = position.coords.longitude;

            console.log("Browser location received:", latitude, longitude);

            await sendLocationToBackend(latitude, longitude);
        },

        function (error) {
            locationRequestInProgress = false;

            console.error("Browser location error:", error.message);

            if (error.code === error.PERMISSION_DENIED) {
                locationPermissionDenied = true;
                setText("locationStatus", "Location permission denied");
                console.warn("Location permission was denied by the user.");
            } else if (error.code === error.TIMEOUT) {
                setText("locationStatus", "Location request timed out");
            } else {
                setText("locationStatus", "Location unavailable");
            }
        },

        {
            enableHighAccuracy: true,
            timeout: 15000,
            maximumAge: 30000
        }
    );
}

function startLiveLocationUpdates() {
    // Request location when the dashboard starts.
    requestLiveLocation();

    // Refresh the browser location every 60 seconds.
    locationTimer = setInterval(() => {
        requestLiveLocation();
    }, 60000);
}

// --------------------------------------------------
// GAS DASHBOARD AND REQUEST TIMERS
// --------------------------------------------------

let gasLevelTimer = null;
let gasThresholdTimer = null;
let gasRequestSequence = 0;
let thresholdRequestSequence = 0;

// Safely update an HTML element
function setText(id, value, fallback = "N/A") {
    const element = document.getElementById(id);

    if (element) {
        element.textContent =
            value !== undefined && value !== null && value !== ""
                ? value
                : fallback;
    }
}

// Detection stability progress
function updateProgress(stableFrames, requiredFrames) {
    const stabilityText = document.getElementById("stabilityText");
    const stabilityBar = document.getElementById("stabilityBar");

    const stable = Number(stableFrames) || 0;
    const required = Number(requiredFrames) || 8;

    if (stabilityText) {
        stabilityText.textContent = `${stable} / ${required}`;
    }

    if (stabilityBar) {
        const progress = Math.min((stable / required) * 100, 100);
        stabilityBar.style.width = `${progress}%`;
    }
}

// Update six agents
function updateAgents(agentsData) {
    const container = document.getElementById("agentsContainer");

    if (!container) return;

    container.innerHTML = "";

    if (!agentsData || typeof agentsData !== "object") {
        container.textContent = "Agent information unavailable";
        return;
    }

    for (const [agentName, agentStatus] of Object.entries(agentsData)) {
        const agentCard = document.createElement("div");

        agentCard.className =
            agentStatus === "Active"
                ? "agent active"
                : "agent";

        const name = document.createElement("span");
        name.className = "agent-name";
        name.textContent = agentName;

        const status = document.createElement("span");
        status.className = "agent-status";
        status.textContent = agentStatus;

        agentCard.appendChild(name);
        agentCard.appendChild(status);

        container.appendChild(agentCard);
    }
}

// --------------------------------------------------
// GAS DASHBOARD DISPLAY
// --------------------------------------------------

function updateGasDashboard(gas) {
    if (!gas) return;

    const level = Number(gas.level) || 0;
    const threshold = Number(gas.threshold) || 60;

    const isAlert = Boolean(gas.leakage_detected);

    setText("gasLevelValue", `${level}%`);
    setText("gasThresholdValue", `${threshold}%`);

    setText("gasCurrentLevel", `${level}%`);
    setText("gasCurrentThreshold", `${threshold}%`);

    setText(
        "gasStatus",
        isAlert ? "GAS LEAKAGE DETECTED" : "NORMAL"
    );

    setText(
        "gasMessage",
        gas.message || "No simulated gas leakage"
    );

    const levelSlider = document.getElementById("gasLevelSlider");
    const thresholdSlider = document.getElementById("gasThresholdSlider");

    if (levelSlider && document.activeElement !== levelSlider) {
        levelSlider.value = level;
    }

    if (thresholdSlider && document.activeElement !== thresholdSlider) {
        thresholdSlider.value = threshold;
    }

    const meter = document.getElementById("gasMeterFill");

    if (meter) {
        meter.style.width = `${level}%`;

        meter.style.background = isAlert
            ? "#f87171"
            : "#38bdf8";
    }

    const statusCard = document.getElementById("gasStatusCard");

    if (statusCard) {
        statusCard.classList.toggle("alert", isAlert);
    }
}

// --------------------------------------------------
// SEND SIMULATED GAS LEVEL TO BACKEND
// --------------------------------------------------

async function sendGasLevel(level) {
    const requestId = ++gasRequestSequence;

    try {
        const response = await fetch("/api/gas/level", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                level: Number(level)
            })
        });

        if (!response.ok) {
            throw new Error("Unable to update simulated gas level");
        }

        const result = await response.json();

        if (requestId === gasRequestSequence) {
            updateGasDashboard(result.gas);
        }
    } catch (error) {
        console.error("Gas level update error:", error);
    }
}

// --------------------------------------------------
// SEND GAS THRESHOLD TO BACKEND
// --------------------------------------------------

async function sendGasThreshold(threshold) {
    const requestId = ++thresholdRequestSequence;

    try {
        const response = await fetch("/api/gas/threshold", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                threshold: Number(threshold)
            })
        });

        if (!response.ok) {
            throw new Error("Unable to update gas threshold");
        }

        const result = await response.json();

        if (requestId === thresholdRequestSequence) {
            updateGasDashboard(result.gas);
        }
    } catch (error) {
        console.error("Gas threshold update error:", error);
    }
}

// --------------------------------------------------
// GAS SLIDER EVENTS
// --------------------------------------------------

const gasLevelSlider = document.getElementById("gasLevelSlider");
const gasThresholdSlider = document.getElementById("gasThresholdSlider");

if (gasLevelSlider) {
    gasLevelSlider.addEventListener("input", function () {
        const level = Number(this.value);

        setText("gasLevelValue", `${level}%`);

        const meter = document.getElementById("gasMeterFill");

        if (meter) {
            meter.style.width = `${level}%`;
        }

        clearTimeout(gasLevelTimer);

        gasLevelTimer = setTimeout(() => {
            sendGasLevel(level);
        }, 200);
    });
}

if (gasThresholdSlider) {
    gasThresholdSlider.addEventListener("input", function () {
        const threshold = Number(this.value);

        setText("gasThresholdValue", `${threshold}%`);

        clearTimeout(gasThresholdTimer);

        gasThresholdTimer = setTimeout(() => {
            sendGasThreshold(threshold);
        }, 250);
    });
}

// --------------------------------------------------
// MAIN DASHBOARD UPDATE
// --------------------------------------------------

async function updateDashboard() {
    try {
        const response = await fetch(API_URL, {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error(`Backend error: ${response.status}`);
        }

        const data = await response.json();

        // Connection
        setText("connectionStatus", "Backend Connected");
        setText("cameraStatus", data.camera);

        // Fire detection
        setText("detection", data.detection);

        setText(
            "confidence",
            data.confidence !== undefined
                ? `${Number(data.confidence).toFixed(2)}%`
                : "N/A"
        );

        setText("risk", data.risk);
        setText("alarm", data.alarm ? "ON" : "OFF");
        setText("notification", data.notification);

        // Play or stop alarm based on confirmed fire detection
        updateFireAlarm(data.alarm);

        // Fire information
        setText("fireType", data.fire_type);
        setText("condition", data.condition);

        setText(
            "conditionConfidence",
            data.condition_confidence !== undefined
                ? `${Number(data.condition_confidence).toFixed(2)}%`
                : "N/A"
        );

        setText("conditionDescription", data.condition_description);

        // Analysis and recommendations
        setText("analysis", data.analysis);
        setText("recommendation", data.recommendation);
        setText("suppression", data.suppression);

        // Detection stability
        updateProgress(
            data.stable_frames,
            data.required_frames
        );

        // Six agents
        updateAgents(data.agents);

        // Gas simulation
        updateGasDashboard(data.gas);

    } catch (error) {
        setText("connectionStatus", "Backend Disconnected");

        console.error("Dashboard update error:", error);
    }
}

// Update dashboard every second
async function startDashboard() {
    await updateDashboard();

    setTimeout(startDashboard, 1000);
}

// --------------------------------------------------
// START APPLICATION
// --------------------------------------------------

startLiveLocationUpdates();
startDashboard();
