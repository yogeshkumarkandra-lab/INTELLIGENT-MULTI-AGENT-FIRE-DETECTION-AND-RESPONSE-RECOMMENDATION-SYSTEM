# Intelligent Multi-Agent Fire Detection and Response Recommendation System

An intelligent fire safety monitoring system that combines computer vision, deep learning, multi-agent decision-making, and a real-time web dashboard to detect fire-related situations, assess risks, and recommend appropriate responses.

##  Project Overview

Fire incidents can cause severe damage to human life, infrastructure, and the environment. Early detection and appropriate response are essential for reducing these risks.

This project presents an intelligent multi-agent fire safety system that uses a trained MobileNetV2 model for visual classification and multiple specialized agents for risk assessment, fire-condition analysis, suppression recommendations, and emergency response generation.

The system also provides a web-based monitoring dashboard using FastAPI, with live camera streaming, location updates, fire-status monitoring, and simulated gas-leakage monitoring.

## 🎯 Objectives

- Detect fire and smoke from camera input.
- Classify fire-related visual conditions.
- Reduce unstable detections using consecutive-frame validation.
- Assess potential fire risk.
- Analyze possible fire categories.
- Recommend suitable suppression actions for simulation.
- Generate emergency response messages.
- Support email-based emergency notifications.
- Provide a real-time web monitoring interface.

##  System Architecture

The system consists of a visual detection pipeline, specialized decision-making agents, and a web-based monitoring backend.

```mermaid
flowchart TD
    A[Camera Input] --> B[Image Preprocessing]
    B --> C[MobileNetV2 Classification]
    C --> D[Stable Frame Validation]
    D --> E[Detection Agent]
    E --> F[Risk Assessment Agent]
    F --> G[Fire Analysis Agent]
    G --> H[Condition Agent - CLIP]
    H --> I[Suppression Agent]
    I --> J[Response Agent]
    J --> K[Emergency Notification]
    J --> L[Event Logging]
    K --> M[Monitoring Dashboard]
    L --> M
```

##  Multi-Agent Architecture

The project uses specialized agents, each responsible for a particular task.

| Agent | Responsibility |
|---|---|
| Detection Agent | Identifies the detected fire-related category. |
| Risk Assessment Agent | Evaluates the risk based on the predicted category and confidence. |
| Fire Analysis Agent | Analyzes the detected situation and generates an initial recommendation. |
| Condition Agent | Uses CLIP to estimate the possible fire condition. |
| Suppression Agent | Recommends a simulated suppression approach based on risk and condition. |
| Response Agent | Generates an appropriate emergency response message. |

### Additional Notification Service

The notification service supports Gmail-based emergency alerts to configured recipients, including the system owner, fire station contact, and emergency contact.

It also supports notification cooldowns and location information when valid browser coordinates are available.

##  Machine Learning Models

### 1. MobileNetV2

The main visual classification model is based on MobileNetV2.

It classifies images into five categories:

- Fire
- No_Fire
- Smoke
- Artificial_Fire
- Safe_Fire

The model uses image resizing to 224 × 224 pixels and RGB image preprocessing.

### 2. CLIP

The Condition Agent uses the OpenAI CLIP model:

`openai/clip-vit-base-patch32`

It compares an input image with text descriptions to estimate possible fire conditions:

- Electrical
- Gas
- Kitchen Oil
- Flammable Liquid
- Ordinary Solid
- Industrial

##  Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| PyTorch | Deep learning model execution |
| Torchvision | MobileNetV2 architecture and image transformations |
| OpenCV | Camera access and image processing |
| Pillow | Image handling |
| Hugging Face Transformers | CLIP model integration |
| FastAPI | Backend API and web application |
| Pydantic | API request validation |
| HTML | Dashboard structure |
| CSS | Dashboard styling |
| JavaScript | Frontend interactions |

##  Project Structure

```text
AiUpdated/
│
├── agents/
│   ├── condition_agent.py
│   ├── detection_agent.py
│   ├── fire_analysis_agent.py
│   ├── notification_service.py
│   ├── response_agent.py
│   ├── risk_agent.py
│   └── suppression_agent.py
│
├── backend/
│   ├── __init__.py
│   ├── app.py
│   └── camera_service.py
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
│
├── fire_model.py
├── fire_model.pth
├── yolo11n.pt
├── main.py
├── camera.py
├── camera_fire.py
├── logger.py
├── train_model.py
├── evaluate_model.py
│
├── test_agent.py
├── test_model.py
├── test_response.py
├── test_risk.py
├── test_suppression.py
├── test_yolo.py
│
├── merge_no_fire.py
├── bus.jpg
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3
- Git
- A working camera for live camera monitoring
- Internet connection for downloading pretrained CLIP components when required

### 1. Clone the Repository

```bash
git clone https://github.com/yogeshkumarkandra-lab/INTELLIGENT-MULTI-AGENT-FIRE-DETECTION-AND-RESPONSE-RECOMMENDATION-SYSTEM.git
```

### 2. Navigate to the Project

```bash
cd INTELLIGENT-MULTI-AGENT-FIRE-DETECTION-AND-RESPONSE-RECOMMENDATION-SYSTEM
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on macOS/Linux:

```bash
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

Install the required libraries:

```bash
pip install torch torchvision transformers opencv-python pillow fastapi uvicorn pydantic python-dotenv
```

##  Running the Application

### Option 1: Camera-Based Detection Application

Run:

```bash
python main.py
```

The application accesses the camera, performs image classification, processes detections through the agents, displays a monitoring dashboard, and activates a local alarm when its configured fire conditions are met.

Press `Q` to exit.

### Option 2: Web Dashboard

Run the FastAPI backend from the project root:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open the dashboard:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## Backend API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Serves the web dashboard |
| GET | `/api/health` | Checks backend status |
| GET | `/api/status` | Retrieves combined monitoring status |
| POST | `/api/location` | Updates browser location |
| GET | `/api/gas/status` | Retrieves gas simulation status |
| POST | `/api/gas/level` | Updates simulated gas level |
| POST | `/api/gas/threshold` | Configures the gas alert threshold |
| GET | `/video_feed` | Streams camera frames |

## 📧 Emergency Notification Configuration

The notification service supports configurable Gmail alerts.

Create a local `.env` file with the following variables:

```env
GMAIL_SENDER=
GMAIL_APP_PASSWORD=
OWNER_EMAIL=
FIRE_STATION_EMAIL=
EMERGENCY_CONTACT_EMAIL=
EMAIL_DRY_RUN=true
```

Use valid Gmail application credentials when enabling actual email delivery.

 `.env` private. Never upload passwords, application credentials, or personal contact information to GitHub.

##  Testing

The repository includes separate test scripts for different system components:

- `test_agent.py`
- `test_model.py`
- `test_response.py`
- `test_risk.py`
- `test_suppression.py`
- `test_yolo.py`

Model training and evaluation scripts are also included:

- `train_model.py`
- `evaluate_model.py`

Run individual tests using Python, for example:

```bash
python test_model.py
```

## Monitoring and Logging

The system provides monitoring information such as:

- Predicted fire category
- Classification confidence
- Risk level
- Possible fire condition
- Condition confidence
- Recommended suppression action
- Alarm status
- Stable-frame count

Detection events can be recorded in `fire_log.txt`.

## Dataset and Model Files

The trained model checkpoint is stored as `fire_model.pth`.

The repository also contains `yolo11n.pt`.

The original training dataset is maintained separately and excluded from the GitHub repository to avoid unnecessary repository size.

Obtain the dataset separately and place it in the expected project directory before running any scripts that require it.

##  Important Safety Notice

This project is an academic and experimental fire-safety monitoring system.

Suppression recommendations and gas-leakage monitoring are intended for demonstration and simulation. The system is not a certified fire alarm, fire suppression controller, or replacement for professional emergency services.

Always follow official emergency procedures and contact the appropriate emergency services during an actual incident.

##  Future Enhancements

- Integration with physical fire and gas sensors.
- Improved detection accuracy through larger and more diverse datasets.
- Advanced multi-camera monitoring.
- Enhanced emergency notification mechanisms.
- Historical incident analytics and reporting.
- Deployment on edge devices.
- Improved dashboard visualizations.

## Project Information

**Project:** Intelligent Multi-Agent Fire Detection and Response Recommendation System

**Repository:** [GitHub Project](https://github.com/yogeshkumarkandra-lab/INTELLIGENT-MULTI-AGENT-FIRE-DETECTION-AND-RESPONSE-RECOMMENDATION-SYSTEM)

---

*Developed as an academic project focused on intelligent fire detection, multi-agent decision-making, and emergency response recommendations.*