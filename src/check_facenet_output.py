from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from PIL import Image
import torch

# Paths to two clearly different faces
img1_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces\sarthak\sarthak1.jpeg"
img2_path = r"C:\Users\samci\OneDrive\Desktop\newnew\data\known_faces\pawar\image1.jpeg"

# Load model
model = InceptionResnetV1(pretrained='vggface2').eval()

# Preprocess
transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

img1 = transform(Image.open(img1_path).convert("RGB")).unsqueeze(0)
img2 = transform(Image.open(img2_path).convert("RGB")).unsqueeze(0)

with torch.no_grad():
    emb1 = model(img1)
    emb2 = model(img2)

similarity = torch.nn.functional.cosine_similarity(emb1, emb2).item()
print(f"Cosine similarity: {similarity:.4f}")
print("Emb1 first 5:", emb1[0][:5])
print("Emb2 first 5:", emb2[0][:5])
