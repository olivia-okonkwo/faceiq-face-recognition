import cv2
from deepface import DeepFace

# Connect to webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not access camera.")
    raise SystemExit

print("Emotion Detection Started!")
print("Press S to analyse facial expression.")
print("Press Q to exit.")

while True:
    success, frame = camera.read()

    if not success:
        break

    cv2.imshow("Emotion Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        print("Analysing facial expression...")

        try:
            result = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                detector_backend="opencv",
                enforce_detection=True,
                silent=True
            )

            emotion = result[0]["dominant_emotion"]
            confidence = result[0]["emotion"][emotion]

            print(f"Detected expression: {emotion}")
            print(f"Model confidence: {confidence:.2f}%")

        except Exception as error:
            print("Analysis error:", error)

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()