from agents.detection_agent import detect_fire

result, confidence = detect_fire("Fire", 0.92)

print(result)
print("Confidence:", confidence * 100, "%")