# debug_embeddings.py
from PIL import Image
from recognizer import Recognizer
import torch

known_faces_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces"
recognizer = Recognizer(known_faces_path)

# Load two images manually
img1 = Image.open(r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces\Samyak\image1.jpeg").convert('RGB')
img2 = Image.open(r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces\pawar\image1.jpeg").convert('RGB')

emb1 = recognizer.get_embedding(img1)
emb2 = recognizer.get_embedding(img2)

print("Embedding 1 (first 10):", emb1[:10].cpu().numpy())
print("Embedding 2 (first 10):", emb2[:10].cpu().numpy())

similarity = torch.nn.functional.cosine_similarity(emb1.unsqueeze(0), emb2.unsqueeze(0)).item()
print(f"Cosine similarity between faces: {similarity:.4f}")
