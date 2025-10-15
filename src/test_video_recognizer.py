# test_video_recognizer.py
import cv2
from PIL import Image
from detector import YOLODetector
from recognizer import Recognizer

# Paths
video_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\videos\video1.mp4"
known_faces_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces"

# Initialize detector and recognizer
detector = YOLODetector(weights_path='yolov8n-face.pt')
recognizer = Recognizer(known_faces_path)

# Open video
cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect faces
    boxes = detector.detect(frame)

    for x1, y1, x2, y2 in boxes:
        # Crop face and convert to PIL
        face_crop = frame[y1:y2, x1:x2]
        face_pil = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))

        # Recognize
        name, score = recognizer.recognize(face_pil)

        # Draw box and name
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} {score:.2f}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show frame
    cv2.imshow("Face Recognition Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
