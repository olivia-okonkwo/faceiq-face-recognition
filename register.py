import cv2
import os
import json
from datetime import datetime

# File locations
DATABASE_FILE = "database/users.json"
FACES_FOLDER = "known_faces"

# Load existing registered users
with open(DATABASE_FILE, "r") as file:
    users = json.load(file)

# Collect registration details
print("\n===== FACE RECOGNITION SYSTEM: REGISTRATION =====")

full_name = input("Enter your full name: ").strip()
user_id = input("Create a unique user ID: ").strip()

# Validate details
if not full_name or not user_id:
    print("Name and User ID cannot be empty.")
    raise SystemExit

if user_id in users:
    print("This User ID is already registered.")
    raise SystemExit

# Request consent
consent = input(
    "\nDo you consent to having your facial image captured "
    "and stored for this project? (yes/no): "
).strip().lower()

if consent != "yes":
    print("Registration cancelled. Consent is required.")
    raise SystemExit

# Create a folder for the person's face images
person_folder = os.path.join(FACES_FOLDER, user_id)
os.makedirs(person_folder, exist_ok=True)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not access camera.")
    raise SystemExit

print("\nCamera opened!")
print("Position your face clearly in the camera.")
print("Press S to capture your face.")
print("Press Q to cancel.")

captured = False

while True:
    success, frame = camera.read()

    if not success:
        print("Could not capture image.")
        break

    cv2.imshow("Face Registration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        image_path = os.path.join(person_folder, "photo.jpg")

        saved = cv2.imwrite(image_path, frame)

        if saved:
            captured = True
            print("Face captured successfully!")
        else:
            print("Could not save the image.")

        break

    elif key == ord("q"):
        print("Registration cancelled.")
        break

camera.release()
cv2.destroyAllWindows()

# Save user details only after successful capture
if captured:
    users[user_id] = {
        "full_name": full_name,
        "user_id": user_id,
        "consent": True,
        "registration_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(DATABASE_FILE, "w") as file:
        json.dump(users, file, indent=4)

    print("\n===== REGISTRATION SUCCESSFUL =====")
    print(f"Name: {full_name}")
    print(f"User ID: {user_id}")
    print("Your details and facial image have been saved.")
else:
    print("\nNo registration details were saved.")