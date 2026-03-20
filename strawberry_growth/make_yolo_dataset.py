import os
import json
import glob
from collections import defaultdict
from shutil import copy2
from pathlib import Path

# =========================================================
# 1. 원본 데이터 경로 설정
# =========================================================
DATASET_ROOT = r"C:\Green_hackton\strawberry_growth\strawberry_dataset"

TRAIN_IMG_DIR  = os.path.join(DATASET_ROOT, "train", "images_train")
TRAIN_JSON_DIR = os.path.join(DATASET_ROOT, "train", "annotations_train")

VAL_IMG_DIR  = os.path.join(DATASET_ROOT, "val", "images_val")
VAL_JSON_DIR = os.path.join(DATASET_ROOT, "val", "annotations_val")

# =========================================================
# 2. 출력(분류용) 데이터셋 경로
# =========================================================
CLS_ROOT = r"C:\Green_hackton\strawberry_growth\strawberry_cls_geumsil"

# 사용할 생육 단계
VALID_STAGES = ["정식기", "출뢰기", "개화기", "과실비대기", "수확기"]


# =========================================================
# 3. 유틸 함수들
# =========================================================
def build_fname_index(img_dir):
    """
    img_dir 아래를 전부 돌면서
    {파일이름: 풀경로} 딕셔너리 생성.
    train(flat), val(하위 폴더 있음) 모두 대응.
    """
    index = {}
    for root, _, files in os.walk(img_dir):
        for f in files:
            if f in index:
                # 같은 파일명이 여러 곳에 있다면 첫 번째만 사용
                continue
            index[f] = os.path.join(root, f)
    print(f"[index] {img_dir} 에서 이미지 {len(index)}개 인덱싱 완료")
    return index


def collect_stage_paths(json_dir, img_dir, split_name):
    """
    json_dir 안의 json들을 읽어서
    kind_type == 금실 & growth_stage ∈ VALID_STAGES 인 이미지 경로를
    {stage: [img_path, ...]} 형태로 모은다.
    """
    stage_to_paths = defaultdict(list)

    # 1) 이미지 인덱스 먼저 생성 (파일이름 -> 경로)
    fname_index = build_fname_index(img_dir)

    # 2) json 파일 모으기 (train/val 모두 재귀)
    json_files = glob.glob(os.path.join(json_dir, "**", "*.json"), recursive=True)
    print(f"[{split_name}] JSON 파일 개수:", len(json_files))

    missing_count = 0

    for jp in json_files:
        with open(jp, "r", encoding="utf-8") as f:
            data = json.load(f)

        img = data.get("images")
        if not img:
            continue

        # 품종: 금실만 사용
        kind_type = img.get("kind_type") or img.get("Kind_Type")
        if kind_type != "금실":
            continue

        stage = img.get("growth_stage")
        if stage not in VALID_STAGES:
            continue

        # JSON 파일명에서 이미지 파일명 추출 (fname 필드는 실제 파일과 다름)
        json_basename = os.path.basename(jp)  # C22_B02_001_414449.json
        fname = json_basename.replace(".json", ".jpg")  # C22_B02_001_414449.jpg

        img_path = fname_index.get(fname)
        if not img_path:
            # print(f"[{split_name}] 이미지 못 찾음: {fname}")  # 경고 메시지 숨김
            missing_count += 1
            continue

        stage_to_paths[stage].append(img_path)

    print(f"[{split_name}] 생육단계별 금실 이미지 수:")
    total = 0
    for stg, paths in stage_to_paths.items():
        print(f"  {stg}: {len(paths)}")
        total += len(paths)
    print(f"[{split_name}] 총 금실 이미지 수: {total}")
    print(f"[{split_name}] 매칭 실패(이미지 없음) 개수: {missing_count}\n")

    return stage_to_paths


# =========================================================
# 4. 메인 로직
# =========================================================
def main():
    print("=== 금실 생육단계 분류용 데이터셋 생성 시작 ===\n")
    print("원본 데이터 루트:", DATASET_ROOT)
    print("출력 루트:", CLS_ROOT)
    print("사용 생육단계:", VALID_STAGES, "\n")

    # 1) train/val에서 금실 이미지 경로 수집
    train_stage_paths = collect_stage_paths(TRAIN_JSON_DIR, TRAIN_IMG_DIR, "train")
    val_stage_paths   = collect_stage_paths(VAL_JSON_DIR,   VAL_IMG_DIR,   "val")

    # 2) 출력 폴더 생성
    for split in ["train", "val"]:
        for stage in VALID_STAGES:
            out_dir = os.path.join(CLS_ROOT, split, stage)
            os.makedirs(out_dir, exist_ok=True)

    # 3) 이미지 복사 함수
    def copy_split(stage_paths, split):
        for stage, paths in stage_paths.items():
            out_dir = os.path.join(CLS_ROOT, split, stage)
            for src in paths:
                dst = os.path.join(out_dir, os.path.basename(src))
                if not os.path.exists(dst):
                    copy2(src, dst)

    print("이미지 복사 시작 (train)...")
    copy_split(train_stage_paths, "train")
    print("이미지 복사 시작 (val)...")
    copy_split(val_stage_paths, "val")

    print("\n✅ 금실 생육단계 분류용 데이터셋 생성 완료!")
    print("최종 경로:", CLS_ROOT)


# =========================================================
# 엔트리 포인트
# =========================================================
if __name__ == "__main__":
    main()
