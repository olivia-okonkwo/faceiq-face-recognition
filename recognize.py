import cv2
import os
import json
from deepface import DeepFace

# File locations
DATABASE_FILE = "database/users.json"
FACES_FOLDER = "known_faces"

# Load registered users
with open(DATABASE_FILE, "r") as file:
    users = json.load(file)

if not users:
    print("No registered users found. Please register someone first.")
    raise SystemExit

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not access camera.")
    raise SystemExit

print("\n===== AI FACE RECOGNITION SYSTEM =====")
print("Position your face in front of the camera.")
print("Press S to recognise and analyse.")
print("Press Q to exit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Could not capture image.")
        break

    cv2.imshow("AI Face Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        print("\nAnalysing face...")

        try:
            # FACE RECOGNITION
            results = DeepFace.find(
                img_path=frame,
                db_path=FACES_FOLDER,
                model_name="VGG-Face",
                detector_backend="opencv",
                enforce_detection=True,
                silent=True
            )

            matches = results[0]

            if not matches.empty:
                identity_path = matches.iloc[0]["identity"]
                user_id = os.path.basename(
                    os.path.dirname(identity_path)
                )

                if user_id in users:
                    full_name = users[user_id]["full_name"]

                    print("\n===== PERSON IDENTIFIED =====")
                    print(f"Full Name: {full_name}")
                    print(f"User ID: {user_id}")
                else:
                    print("\nUnknown Person")

            else:
                print("\nUnknown Person")

            # EMOTION DETECTION
            emotion_result = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                detector_backend="opencv",
                enforce_detection=True,
                silent=True
            )

            emotion = emotion_result[0]["dominant_emotion"]
            confidence = emotion_result[0]["emotion"][emotion]

            print("\n===== FACIAL EXPRESSION ANALYSIS =====")
            print(f"Predicted Expression: {emotion}")
            print(f"Model Confidence: {confidence:.2f}%")

            print("\nAnalysis complete!")

        except Exception as error:
            print("\nAnalysis error:", error)

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()