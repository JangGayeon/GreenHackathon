import os

TRAIN_IMG_DIR = r"C:\Green_hackton\strawberry_growth\strawberry_dataset\train\images_train"
TRAIN_JSON_DIR = r"C:\Green_hackton\strawberry_growth\strawberry_dataset\train\annotations_train"

def get_stems(folder, ext_list):
    stems = set()
    for f in os.listdir(folder):
        lower = f.lower()
        if any(lower.endswith(ext) for ext in ext_list):
            stem = os.path.splitext(f)[0]
            stems.add(stem)
    return stems

def main():
    img_stems = get_stems(TRAIN_IMG_DIR, [".jpg", ".jpeg", ".png"])
    json_stems = get_stems(TRAIN_JSON_DIR, [".json"])

    print("=== Train 데이터셋 파일 매칭 검사 ===\n")

    print(f"📸 이미지 개수: {len(img_stems)}")
    print(f"📄 JSON 개수:   {len(json_stems)}\n")

    # 교집합 = 이름이 정확히 같은 pair
    matched = img_stems & json_stems

    # 이미지에는 있는데 JSON에 없는 파일
    img_only = img_stems - json_stems

    # JSON에는 있는데 이미지에 없는 파일
    json_only = json_stems - img_stems

    print(f"✔ 매칭되는 파일 수: {len(matched)}")
    print(f"❌ 이미지만 있고 JSON 없는 수: {len(img_only)}")
    print(f"❌ JSON만 있고 이미지 없는 수: {len(json_only)}\n")

    # 일부만 예시로 출력
    print("이미지만 있고 JSON은 없는 예시 (최대 10개):")
    for f in list(img_only)[:10]:
        print("   ", f)

    print("\nJSON만 있고 이미지는 없는 예시 (최대 10개):")
    for f in list(json_only)[:10]:
        print("   ", f)

    print("\n=== 검사 완료 ===")

if __name__ == "__main__":
    main()
