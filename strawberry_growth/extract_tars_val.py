import tarfile
import os
import glob

# === 1. AI Hub Validation 데이터 위치 (Downloads) ===
AIHUB_ROOT = r"C:\Users\Gayeon\Downloads\099.지능형 수직농장 통합 데이터(딸기)"

VAL_RAW_SRC   = os.path.join(AIHUB_ROOT, "01.데이터", "2.Validation", "원천데이터")
VAL_LABEL_SRC = os.path.join(AIHUB_ROOT, "01.데이터", "2.Validation", "라벨링데이터")

print("원천데이터 폴더:", VAL_RAW_SRC)
print("라벨링데이터 폴더:", VAL_LABEL_SRC)

# === 2. 통합 데이터셋 위치 (구조 A) ===
DATASET_ROOT = r"C:\Green_hackton\strawberry_growth\strawberry_dataset"
OUTPUT_IMG   = os.path.join(DATASET_ROOT, "val", "images_val")
OUTPUT_JSON  = os.path.join(DATASET_ROOT, "val", "annotations_val")

os.makedirs(OUTPUT_IMG, exist_ok=True)
os.makedirs(OUTPUT_JSON, exist_ok=True)

def extract_tars(source_dir, target_dir):
    tars = glob.glob(os.path.join(source_dir, "*.tar"))
    print(f"[{source_dir}] 에서 찾은 TAR 파일 수: {len(tars)}")

    if not tars:
        print("⚠️ TAR 파일이 없습니다. 경로를 다시 확인하세요.")
        return

    for t in tars:
        size_mb = os.path.getsize(t) / 1024 / 1024
        print(f"  ▶ 추출 중: {os.path.basename(t)} ({size_mb:.2f} MB)")
        try:
            with tarfile.open(t) as tar:
                tar.extractall(target_dir)
        except Exception as e:
            print(f"  ❌ 추출 실패: {os.path.basename(t)} / 오류: {e}")

print("\n=== Validation 원천데이터(JPG) 풀기 ===")
extract_tars(VAL_RAW_SRC, OUTPUT_IMG)

print("\n=== Validation 라벨링데이터(JSON) 풀기 ===")
extract_tars(VAL_LABEL_SRC, OUTPUT_JSON)

print("\n✅ Validation TAR 추출 완료!")
print("이미지 폴더:", OUTPUT_IMG)
print("라벨링(JSON) 폴더:", OUTPUT_JSON)
