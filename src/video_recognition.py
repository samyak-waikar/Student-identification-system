import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import face_recognition
from recognizer import Recognizer

# ----------------------------
# CONFIGURATION
# ----------------------------
known_faces_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces"
video_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\videos\video4.mp4"
yolo_weights = "yolov8n-face.pt"  # using general YOLOv8n for face detection

# ----------------------------
# INITIALIZATION
# ----------------------------
print("Loading YOLOv8 model...")
model = YOLO(yolo_weights)

print("Loading Recognizer (Facenet)...")
recognizer = Recognizer(known_faces_path)

print("Opening video:", video_path)
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("❌ Failed to open video. Check the path.")
    exit()

# ----------------------------
# PROCESS VIDEO
# ----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, stream=True)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Crop detected region
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            # Try to align using face_recognition
            try:
                face_locations = face_recognition.face_locations(face_img)
                if face_locations:
                    top, right, bottom, left = face_locations[0]
                    face_img = face_img[top:bottom, left:right]
            except Exception as e:
                print("⚠️ Alignment error:", e)
                continue

            # Convert to PIL and resize to 160x160 (Facenet requirement)
            face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)).resize((160, 160))

            # Recognize the person
            name, score = recognizer.recognize(face_pil)

            # Threshold to avoid false positives
            if score < 0.45:
                name = "Unknown"

            # Draw bounding box and name
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, f"{name} ({score:.2f})", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )

            # Optional: Show cropped face for debugging
            # cv2.imshow("Detected Face", np.array(face_pil))
            # cv2.waitKey(1)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Finished processing video.")
