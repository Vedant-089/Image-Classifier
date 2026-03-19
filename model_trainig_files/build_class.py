# ╒═════════════════════════════════════════════════════════╕
#  BUILD class.json (no training, just class extraction)
# ╘═════════════════════════════════════════════════════════╛
import json, torch
from pathlib import Path
from torchvision import datasets, transforms

DATA_DIR = Path("FILE_PATH")   # ← adjust if your images are elsewhere
IMG_SIZE = 224                       # match whatever you used in training

# ── transforms don't matter much for class discovery,
#    but ImageFolder needs *some* transform function
dummy_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# 1) Load the dataset
dataset = datasets.ImageFolder(DATA_DIR, transform=dummy_tf)
classes = dataset.classes            # list[str] in alphabetical order

# 2) Show a quick preview
print(f"Found {len(classes)} classes:")
print(classes[:10], "..." if len(classes) > 10 else "")

# 3) Write class.json
class_map = {name: idx for idx, name in enumerate(classes)}
with open("class.json", "w", encoding="utf-8") as f:
    json.dump(class_map, f, indent=2, ensure_ascii=False)

print("\n✅  class.json saved in", Path('class.json').resolve())
