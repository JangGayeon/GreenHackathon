import os
from pathlib import Path
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

########################################
# 1) 기본 설정
########################################

# 데이터 루트 (절대경로 사용)
DATA_ROOT = Path(r"C:\Green_hackton\strawberry_growth\strawberry_cls_geumsil_split")

TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR   = DATA_ROOT / "val"

IMAGE_SIZE = 224
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 20
MODEL_NAME = "efficientnet_b3"  # convnext_tiny 로 바꿔도 됨

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔥 Using device: {device}")

########################################
# 2) Transform & Dataset
########################################

mean = [0.5, 0.5, 0.5]
std  = [0.5, 0.5, 0.5]

train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

val_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
val_ds   = datasets.ImageFolder(VAL_DIR,   transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)


num_classes = len(train_ds.classes)

print("📌 Classes:", train_ds.classes)
print("📌 num_classes:", num_classes)
print("📌 Train samples:", len(train_ds))
print("📌 Val samples:", len(val_ds))

########################################
# 3) 모델 초기화
########################################

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=num_classes
)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = AdamW(model.parameters(), lr=LR)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

########################################
# 4) Train / Eval
########################################

def train_one_epoch(epoch):
    print(f"\n===== [Epoch {epoch}] Train Start =====\n")   # 개행 추가

    model.train()
    total, correct, loss_sum = 0, 0, 0.0

    loop = tqdm(
        train_loader,
        desc=f"[Epoch {epoch}] Train\n",
        ncols=100,
        leave=True      # 진행률바 깔끔하게 1줄로 유지
    )

    for imgs, labels in loop:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loss_sum += loss.item()

        loop.set_postfix({
            "loss": f"{loss_sum / (total/BATCH_SIZE):.3f}",
            "acc": f"{correct/total:.3f}"
        })

    acc = correct / total
    loss = loss_sum / len(train_loader)

    print(f"→ [Epoch {epoch}] Train End | loss={loss:.4f}, acc={acc:.4f}\n")  # 깔끔한 요약
    return loss, acc

    model.train()
    total, correct, loss_sum = 0, 0, 0.0

    loop = tqdm(train_loader, desc=f"[Epoch {epoch}] Train\n", ncols=100)

    for imgs, labels in loop:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loss_sum += loss.item()

        # 진행 중인 배치의 평균 loss/acc를 tqdm 위에 표시
        curr_acc = correct / total
        curr_loss = loss_sum / (total / BATCH_SIZE)
        loop.set_postfix(loss=curr_loss, acc=curr_acc)

    acc = correct / total
    loss = loss_sum / len(train_loader)
    print(f"\n[Epoch {epoch}] Train Done → Loss: {loss:.4f} | Acc: {acc:.4f}")
    return loss, acc

    model.train()
    total, correct, loss_sum = 0, 0, 0.0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        preds = outputs.argmax(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loss_sum += loss.item()

    acc = correct / total
    loss = loss_sum / len(train_loader)
    print(f"[{epoch}] Train Loss: {loss:.4f} | Acc: {acc:.4f}")
    return loss, acc


def eval_one_epoch(epoch):
    print(f"\n===== [Epoch {epoch}] Validation Start =====\n")

    model.eval()
    total, correct, loss_sum = 0, 0, 0.0

    loop = tqdm(
        val_loader,
        desc=f"[Epoch {epoch}] Val",
        ncols=100,
        leave=True
    )

    with torch.no_grad():
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            loss_sum += loss.item()

            loop.set_postfix({
                "loss": f"{loss_sum / (total/BATCH_SIZE):.3f}",
                "acc": f"{correct/total:.3f}"
            })

    acc = correct / total
    loss = loss_sum / len(val_loader)

    print(f"→ [Epoch {epoch}] Val End   | loss={loss:.4f}, acc={acc:.4f}\n")
    return loss, acc

    model.eval()
    total, correct, loss_sum = 0, 0, 0.0

    loop = tqdm(val_loader, desc=f"[Epoch {epoch}] Val  ", ncols=100)

    with torch.no_grad():
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            loss_sum += loss.item()

            curr_acc = correct / total
            curr_loss = loss_sum / (total / BATCH_SIZE)
            loop.set_postfix(loss=curr_loss, acc=curr_acc)

    acc = correct / total
    loss = loss_sum / len(val_loader)
    print(f"\n[Epoch {epoch}] Val   Done → Loss: {loss:.4f} | Acc: {acc:.4f}")
    return loss, acc

    model.eval()
    total, correct, loss_sum = 0, 0, 0.0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            loss_sum += loss.item()

    acc = correct / total
    loss = loss_sum / len(val_loader)
    print(f"[{epoch}]  Val  Loss: {loss:.4f} | Acc: {acc:.4f}")
    return loss, acc

########################################
# 5) Training Loop
########################################

best_acc = 0.0
SAVE_PATH = f"best_{MODEL_NAME}_split_v2.pth"

for epoch in range(1, EPOCHS + 1):
    print("=" * 60)
    train_loss, train_acc = train_one_epoch(epoch)
    val_loss, val_acc = eval_one_epoch(epoch)
    scheduler.step()

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"💾 Saved Best Model! (acc={val_acc:.4f}) → {SAVE_PATH}")

print("\n🎉 Training completed!")
print("Best Val Acc:", best_acc)
