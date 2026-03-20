import os
import shutil
import random
from pathlib import Path

# 기존 데이터 루트 (지금 쓰고 있는 폴더)
SRC_ROOT = Path(r"C:\Green_hackton\strawberry_growth\strawberry_cls_geumsil")

# 새로 만들 엄밀 버전 데이터 루트
DST_ROOT = Path(r"C:\Green_hackton\strawberry_growth\strawberry_cls_geumsil_split")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# 비율 설정
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15   # 세 개 합이 1.0 이면 됨

def collect_all_images_for_class(cls_name: str):
    """
    기존 train/val 폴더에 있는 cls별 이미지를 모두 모아서
    하나의 리스트로 리턴.
    """
    paths = []

    for split in ["train", "val"]:
        cls_dir = SRC_ROOT / split / cls_name
        if not cls_dir.exists():
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(cls_dir / fname)

    return paths

def main():
    # 클래스 목록은 기존 train 폴더 기준으로 가져옴
    train_dir = SRC_ROOT / "train"
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    print("Classes:", class_names)

    # 새 구조 만들기
    for split in ["train", "val", "test"]:
        for cls in class_names:
            out_dir = DST_ROOT / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)

    # 클래스별로 이미지 모아서 split
    for cls in class_names:
        all_imgs = collect_all_images_for_class(cls)
        random.shuffle(all_imgs)

        n_total = len(all_imgs)
        n_train = int(n_total * TRAIN_RATIO)
        n_val   = int(n_total * VAL_RATIO)
        n_test  = n_total - n_train - n_val

        train_imgs = all_imgs[:n_train]
        val_imgs   = all_imgs[n_train:n_train + n_val]
        test_imgs  = all_imgs[n_train + n_val:]

        print(f"\n[{cls}] total={n_total}, train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")

        # 복사(copy2: 메타데이터 포함)
        for src in train_imgs:
            dst = DST_ROOT / "train" / cls / src.name
            shutil.copy2(src, dst)

        for src in val_imgs:
            dst = DST_ROOT / "val" / cls / src.name
            shutil.copy2(src, dst)

        for src in test_imgs:
            dst = DST_ROOT / "test" / cls / src.name
            shutil.copy2(src, dst)

    print("\n✅ Done! 새 데이터셋이 여기 만들어졌어:")
    print(DST_ROOT)

if __name__ == "__main__":
    main()
