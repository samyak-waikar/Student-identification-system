# test_single_face.py
from PIL import Image
from recognizer import Recognizer

# 🔹 Path to your known_faces folder
known_faces_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces"

# Initialize recognizer
recognizer = Recognizer(known_faces_path)

# 🔹 Test image (choose one reference image)
test_img_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces\sarthak\sarthak4.jpeg"
test_img = Image.open(test_img_path).convert('RGB')

# Recognize
name, score = recognizer.recognize(test_img)
print(f"Recognized as {name} with similarity {score:.2f}")
