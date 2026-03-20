import tarfile
import os
import glob

# === 1. AI Hub 원본 데이터 위치 (Y 드라이브) ===
AIHUB_ROOT = r"Y:\#recycle\딸기 데이터\099.지능형 수직농장 통합 데이터(딸기)"

TRAIN_RAW_SRC   = os.path.join(AIHUB_ROOT, "01.데이터", "1.Training", "원천데이터")
TRAIN_LABEL_SRC = os.path.join(AIHUB_ROOT, "01.데이터", "1.Training", "라벨링데이터")

print("원천데이터 폴더:", TRAIN_RAW_SRC)
print("라벨링데이터 폴더:", TRAIN_LABEL_SRC)

# === 2. 우리가 쓸 통합 데이터셋 위치 ===
DATASET_ROOT = r"C:\Green_hackton\strawberry_growth\strawberry_dataset"
OUTPUT_IMG   = os.path.join(DATASET_ROOT, "images")
OUTPUT_JSON  = os.path.join(DATASET_ROOT, "annotations")

os.makedirs(OUTPUT_IMG, exist_ok=True)
os.makedirs(OUTPUT_JSON, exist_ok=True)

def extract_tars(source_dir, target_dir):
    tars = glob.glob(os.path.join(source_dir, "*.tar"))
    print(f"[{source_dir}] 에서 찾은 TAR 파일 수: {len(tars)}")

    if not tars:
        print("⚠️ TAR 파일이 없습니다. 경로를 다시 확인하세요.")
        return

    for t in tars:
        print(f"  ▶ 추출 중: {os.path.basename(t)}")
        with tarfile.open(t) as tar:
            tar.extractall(target_dir)

# 3. Training 원천데이터(JPG) 풀기
print("\n=== Training 원천데이터 풀기 ===")
extract_tars(TRAIN_RAW_SRC, OUTPUT_IMG)

# 4. Training 라벨링데이터(JSON) 풀기
print("\n=== Training 라벨링데이터 풀기 ===")
extract_tars(TRAIN_LABEL_SRC, OUTPUT_JSON)

print("\n✅ 모든 TAR 추출 완료!")
print("이미지 폴더:", OUTPUT_IMG)
print("라벨링(JSON) 폴더:", OUTPUT_JSON)
