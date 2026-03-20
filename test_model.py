import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
import timm
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

########################################
# 1) 설정
########################################

DATA_ROOT = Path(r"C:\Green_hackton\strawberry_growth\strawberry_cls_geumsil_split")
TEST_DIR = DATA_ROOT / "test"
IMAGE_SIZE = 224
BATCH_SIZE = 32
MODEL_NAME = "efficientnet_b3"
MODEL_PATH = "best_efficientnet_b3_split_v2.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔥 Using device: {device}")

########################################
# 2) 데이터 로드
########################################

mean = [0.5, 0.5, 0.5]
std  = [0.5, 0.5, 0.5]

test_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

test_ds = datasets.ImageFolder(TEST_DIR, transform=test_tf)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

num_classes = len(test_ds.classes)
class_names = test_ds.classes

print(f"📌 Classes: {class_names}")
print(f"📌 Test samples: {len(test_ds)}")

########################################
# 3) 모델 로드
########################################

model = timm.create_model(
    MODEL_NAME,
    pretrained=False,
    num_classes=num_classes
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

print(f"✅ Model loaded: {MODEL_PATH}")

########################################
# 4) 평가
########################################

all_preds = []
all_labels = []

print("\n🧪 Testing on test dataset...")

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        preds = outputs.argmax(1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

########################################
# 5) 성능 지표 출력
########################################

print("\n" + "="*60)
print("📊 Test Set Performance Metrics")
print("="*60)

# Accuracy
accuracy = (all_preds == all_labels).mean()
print(f"\n🎯 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Classification Report (Precision, Recall, F1-Score)
print("\n📈 Detailed Classification Report:")
print(classification_report(
    all_labels, 
    all_preds, 
    target_names=class_names,
    digits=4
))

# Confusion Matrix
print("\n🔢 Confusion Matrix:")
cm = confusion_matrix(all_labels, all_preds)
print(cm)

########################################
# 6) Confusion Matrix 시각화
########################################

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title('Confusion Matrix - Test Set', fontsize=16, pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix_test.png', dpi=150, bbox_inches='tight')
print(f"\n💾 Confusion matrix saved: confusion_matrix_test.png")

########################################
# 7) 클래스별 정확도
########################################

print("\n📊 Per-Class Accuracy:")
print("-" * 40)
for i, class_name in enumerate(class_names):
    class_mask = all_labels == i
    class_acc = (all_preds[class_mask] == all_labels[class_mask]).mean()
    class_total = class_mask.sum()
    print(f"{class_name:12s}: {class_acc:.4f} ({class_acc*100:.2f}%) - {class_total} samples")

print("\n✅ Evaluation Complete!")
