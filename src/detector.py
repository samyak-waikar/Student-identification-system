from ultralytics import YOLO
import cv2

class YOLODetector:
    def __init__(self, weights_path='yolov8n-face.pt', conf_threshold=0.5):
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        """
        Detect faces in a frame.
        Returns a list of bounding boxes in [x1, y1, x2, y2] format.
        """
        results = self.model(frame)
        boxes = []
        for r in results:
            for box in r.boxes:
                conf = float(box.conf)
                if conf >= self.conf_threshold:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    boxes.append([x1, y1, x2, y2])
        return boxes


if __name__ == '__main__':
    # Quick test on a video

    cap = cv2.VideoCapture(r'C:\Users\samci\OneDrive\Desktop\newnew\data\videos\video2.mp4')
    if not cap.isOpened():
        print("Failed to open video!")
    else:
        print("Video opened successfully!")

    weights_path = 'yolov8n-face.pt'
    detector = YOLODetector(weights_path=weights_path)


    while True:
        ret, frame = cap.read()
        if not ret:
            break
        boxes = detector.detect(frame)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imshow('YOLOv8-face Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
