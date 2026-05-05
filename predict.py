"""
predict.py — Tek görsel için kimlik tahmini
Kullanım: python predict.py <gorsel_yolu>
"""
import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import core.config as cfg
from models.siamese_model import EmbeddingModel
from agents.preprocessor_agent import TurtleDataset
from torch.utils.data import DataLoader

def load_model(num_classes=cfg.NUM_TURTLES):
    model = EmbeddingModel(num_classes=num_classes)
    model.load(cfg.CHECKPOINTS_PATH / "best_model.pth")
    model.eval()
    return model

def get_transform():
    return transforms.Compose([
        transforms.Resize(cfg.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(cfg.IMAGE_MEAN, cfg.IMAGE_STD),
    ])

def extract_gallery(model, processed_dir, transform):
    """Train görsellerinden gallery oluştur"""
    gallery = {}  # turtle_id -> [embedding listesi]
    device = torch.device("cpu")
    
    for turtle_dir in sorted(Path(processed_dir).iterdir()):
        if not turtle_dir.is_dir():
            continue
        turtle_id = turtle_dir.name
        embeddings = []
        for img_path in sorted(turtle_dir.iterdir()):
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model(tensor).squeeze().numpy()
            embeddings.append(emb)
        # Her birey için ortalama embedding
        gallery[turtle_id] = np.mean(embeddings, axis=0)
    return gallery

def predict(image_path, model, gallery, transform):
    """Verilen görsel için en benzer 3 kaplumbağayı döndür"""
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        query_emb = model(tensor).squeeze().numpy()
    
    # Her gallery embedding ile cosine similarity
    scores = {}
    for turtle_id, gallery_emb in gallery.items():
        similarity = float(np.dot(query_emb, gallery_emb) / 
                          (np.linalg.norm(query_emb) * np.linalg.norm(gallery_emb)))
        scores[turtle_id] = similarity
    
    # En yüksek 3 sonuç
    top3 = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
    
    print(f"\n=== Kimlik Tahmini: {Path(image_path).name} ===")
    for rank, (turtle_id, score) in enumerate(top3, 1):
        pct = (score + 1) / 2 * 100  # [-1,1] → [0,100]
        print(f"  #{rank} Kaplumbağa ID: {turtle_id:>4} | Benzerlik: {pct:.1f}%")
    print(f"\n  Tahmin: Kaplumbağa #{top3[0][0]}")
    return top3

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python predict.py <gorsel_yolu>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    processed_dir = cfg.DATA_PATH / "processed"
    
    print("Model yükleniyor...")
    model = load_model()
    transform = get_transform()
    
    print("Gallery oluşturuluyor...")
    gallery = extract_gallery(model, processed_dir, transform)
    
    predict(image_path, model, gallery, transform)
