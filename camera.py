import cv2
# Open the laptop camera
camera = cv2.VideoCapture(0)
# Check if camera opened
if not camera.isOpened():
    print("Camera could not be opened")
    exit()
print("Camera started")
print("Press Q to quit")
while True:
    # Read one frame from camera
    ret, frame = camera.read()
    # Check if frame was captured
    if not ret:
        print("Could not read camera")
        break
    # Show camera frame
    cv2.imshow("Fire Detection Camera", frame)
    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
# Release camera
camera.release()
# Close all windows
cv2.destroyAllWindows()