import os
import torch
import numpy as np
from PIL import Image
from facenet_pytorch import InceptionResnetV1, MTCNN
from sklearn.metrics.pairwise import cosine_similarity

class Recognizer:
    def __init__(self, known_faces_path="data/known_faces"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Using device: {self.device}")

        # 🔹 Load face alignment model (MTCNN)
        self.mtcnn = MTCNN(image_size=160, margin=20, post_process=True, device=self.device)

        # 🔹 Load FaceNet model
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # 🔹 Known faces
        self.known_faces_path = known_faces_path
        self.embeddings = []
        self.names = []

        # 🔹 Load embeddings
        self.load_known_faces()

    def load_known_faces(self):
        """Generate and store embeddings for all known faces."""
        print("[INFO] Loading known faces...")
        for person_name in os.listdir(self.known_faces_path):
            person_folder = os.path.join(self.known_faces_path, person_name)
            if not os.path.isdir(person_folder):
                continue

            for img_name in os.listdir(person_folder):
                img_path = os.path.join(person_folder, img_name)
                try:
                    img = Image.open(img_path).convert('RGB')
                    aligned = self.mtcnn(img)
                    if aligned is None:
                        print(f"[WARN] No face found in {img_path}")
                        continue
                    with torch.no_grad():
                        emb = self.model(aligned.unsqueeze(0).to(self.device)).cpu().numpy().flatten()
                    self.embeddings.append(emb)
                    self.names.append(person_name)
                except Exception as e:
                    print(f"[ERROR] Skipping {img_path}: {e}")

        if self.embeddings:
            self.embeddings = np.array(self.embeddings)
            print(f"[INFO] Loaded embeddings for {len(set(self.names))} people, {len(self.embeddings)} images total.")
            print(f"[DEBUG] Known names: {sorted(set(self.names))}")
        else:
            print("[WARN] No valid embeddings found!")

    def recognize(self, face_img):
        """
        Recognize a single face image (PIL or np.array).
        Returns: (name, score)
        """
        if isinstance(face_img, np.ndarray):
            face_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

        aligned = self.mtcnn(face_img)
        if aligned is None:
            return ("Unknown", 0.0)

        with torch.no_grad():
            emb = self.model(aligned.unsqueeze(0).to(self.device)).cpu().numpy().flatten()

        if len(self.embeddings) == 0:
            return ("Unknown", 0.0)

        sims = cosine_similarity([emb], self.embeddings)[0]
        max_idx = np.argmax(sims)
        best_score = sims[max_idx]
        best_name = self.names[max_idx]

        # Confidence threshold
        if best_score < 0.5:
            best_name = "Unknown"

        return best_name, float(best_score)
