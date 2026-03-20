# 외부 테스트 데이터로 생육단계 분류 모델 검증
# EfficientNet-B3 모델의 실전 성능 평가

import os
import json
import torch
import timm
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("🔍 외부 데이터로 생육단계 분류 모델 검증")
print("="*60)

########################################
# 1) 경로 설정
########################################

# 외부 테스트 데이터
IMAGE_DIR = Path(r"C:\Users\Gayeon\Downloads\Sample\01.원천데이터\딸기\시계열생육(온실전체)")
LABEL_DIR = Path(r"C:\Users\Gayeon\Downloads\Sample\02.라벨링데이터\딸기\시계열생육(온실전체)")

# 학습된 모델
MODEL_PATH = Path(r"C:\Green_hackton\best_efficientnet_b3_split_v2.pth")

print(f"\n📂 이미지 경로: {IMAGE_DIR}")
print(f"📂 라벨 경로: {LABEL_DIR}")
print(f"📂 모델 경로: {MODEL_PATH}")

# 경로 존재 확인
if not IMAGE_DIR.exists():
    print(f"❌ 이미지 경로가 없습니다: {IMAGE_DIR}")
    exit(1)

if not LABEL_DIR.exists():
    print(f"❌ 라벨 경로가 없습니다: {LABEL_DIR}")
    exit(1)

if not MODEL_PATH.exists():
    print(f"❌ 모델 파일이 없습니다: {MODEL_PATH}")
    exit(1)

########################################
# 2) 클래스 정의
########################################

# 학습 시 사용한 클래스 순서 (알파벳 순서)
CLASS_NAMES = ['개화기', '과실비대기', '수확기', '정식기', '출뢰기']
NUM_CLASSES = len(CLASS_NAMES)

print(f"\n📋 클래스 ({NUM_CLASSES}개): {CLASS_NAMES}")

########################################
# 3) 모델 로드
########################################

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🖥️ Device: {device}")

# 모델 생성
model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=NUM_CLASSES)

# 가중치 로드
checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint)
model = model.to(device)
model.eval()

print("✅ 모델 로드 완료!")

########################################
# 4) 전처리 정의
########################################

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

########################################
# 5) 라벨 데이터 수집
########################################

print(f"\n📊 라벨 파일 수집 중...")

# 생육단계 매핑 (외부 데이터 → 우리 모델 클래스)
STAGE_MAPPING = {
    '유묘기': '정식기',           # 본포 정식 이전
    '생장기': '출뢰기',           # 본포 정식 이후
    '착과/과실기': '개화기',      # 개화기 이후 (임시 매핑)
    # 착과/과실기는 개화기/과실비대기/수확기를 포함하는 개념
    # 정확한 분류는 이미지를 보고 모델이 판단
}

print(f"📋 생육단계 매핑:")
for old, new in STAGE_MAPPING.items():
    print(f"  {old} → {new}")

# JSON 파일 찾기
json_files = list(LABEL_DIR.rglob("*.json"))
print(f"\n✅ JSON 파일 {len(json_files):,}개 발견")

# 이미지-라벨 매칭
test_data = []

for json_path in tqdm(json_files, desc="라벨 파싱"):
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 이미지 파일명
        image_filename = data.get('description', {}).get('image', '')
        
        if not image_filename:
            continue
        
        # metadata에서 생육단계 찾기
        growth_stage_raw = None
        kind_type = None
        
        for meta in data.get('metadata', []):
            if meta.get('name') == '생육단계코드':
                growth_stage_raw = meta.get('value', '')
            elif meta.get('name') == '작물종류코드':
                kind_type = meta.get('value', '')
        
        # 매핑된 생육단계
        growth_stage = STAGE_MAPPING.get(growth_stage_raw, '')
        
        if not growth_stage:
            # 착과/과실기는 모델이 알아서 분류하도록 추가
            if growth_stage_raw == '착과/과실기':
                growth_stage = growth_stage_raw  # 원본 유지
        
        # 이미지 파일 찾기
        image_path = None
        for img_file in IMAGE_DIR.rglob(image_filename):
            image_path = img_file
            break
        
        if image_path and image_path.exists():
            test_data.append({
                'image_path': str(image_path),
                'true_label': growth_stage,  # 매핑된 라벨 or 원본
                'true_label_raw': growth_stage_raw,  # 원본 라벨
                'kind_type': kind_type,
                'json_path': str(json_path)
            })
    
    except Exception as e:
        continue

print(f"\n✅ 매칭 완료: {len(test_data):,}개 샘플")

if len(test_data) == 0:
    print("❌ 테스트 데이터가 없습니다!")
    exit(1)

# DataFrame 변환
df_test = pd.DataFrame(test_data)

# 원본 생육단계별 분포
print(f"\n📊 원본 생육단계별 분포:")
print(df_test['true_label_raw'].value_counts())

# 매핑된 생육단계별 분포
print(f"\n📊 매핑된 생육단계별 분포:")
print(df_test['true_label'].value_counts())

# 품종별 분포
if df_test['kind_type'].notna().any():
    print(f"\n📊 품종별 분포:")
    print(df_test['kind_type'].value_counts())

# 착과/과실기 데이터는 모델 예측으로만 평가
df_test_eval = df_test[df_test['true_label'].isin(CLASS_NAMES)].copy()
df_test_predict_only = df_test[~df_test['true_label'].isin(CLASS_NAMES)].copy()

print(f"\n✅ 평가 가능 샘플: {len(df_test_eval):,}개")
print(f"✅ 예측만 수행 (착과/과실기): {len(df_test_predict_only):,}개")

if len(df_test_eval) == 0 and len(df_test_predict_only) == 0:
    print("❌ 사용 가능한 데이터가 없습니다!")
    exit(1)

########################################
# 6) 추론 수행
########################################

print(f"\n🔮 추론 시작...")

predictions = []
true_labels = []
can_evaluate = []

with torch.no_grad():
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="추론 중"):
        try:
            # 이미지 로드
            img = Image.open(row['image_path']).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)
            
            # 예측
            outputs = model(img_tensor)
            _, pred_idx = torch.max(outputs, 1)
            pred_class = CLASS_NAMES[pred_idx.item()]
            
            predictions.append(pred_class)
            true_labels.append(row['true_label'])
            can_evaluate.append(row['true_label'] in CLASS_NAMES)
        
        except Exception as e:
            print(f"\n⚠️ 오류 ({row['image_path']}): {e}")
            predictions.append('')
            true_labels.append(row['true_label'])
            can_evaluate.append(False)

print("\n✅ 추론 완료!")

# DataFrame에 추가
df_test['predicted_label'] = predictions
df_test['can_evaluate'] = can_evaluate

########################################
# 7) 성능 평가
########################################

print("\n" + "="*60)
print("📊 성능 평가 결과")
print("="*60)

# 평가 가능한 샘플만 필터링
eval_df = df_test[df_test['can_evaluate'] & (df_test['predicted_label'] != '')].copy()

if len(eval_df) == 0:
    print("⚠️ 평가 가능한 샘플이 없습니다 (착과/과실기만 있음)")
    print("\n📊 전체 예측 결과:")
    print(df_test['predicted_label'].value_counts())
else:
    # 전체 정확도
    accuracy = accuracy_score(eval_df['true_label'], eval_df['predicted_label'])
    print(f"\n✅ Test Accuracy: {accuracy*100:.2f}% ({len(eval_df):,}개 샘플)")
    
    # 클래스별 리포트
    print("\n📋 Classification Report:")
    print(classification_report(eval_df['true_label'], eval_df['predicted_label'], 
                              target_names=None,  # 실제 있는 클래스만
                              zero_division=0))
    
    # Confusion Matrix
    cm = confusion_matrix(eval_df['true_label'], eval_df['predicted_label'])
    
    # 실제 사용된 클래스
    actual_classes = sorted(eval_df['true_label'].unique())
    
    ########################################
    # 8) 시각화
    ########################################
    
    # Confusion Matrix 그래프
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=actual_classes, yticklabels=actual_classes)
    plt.xlabel('예측 (Predicted)')
    plt.ylabel('실제 (True)')
    plt.title(f'외부 테스트 데이터 Confusion Matrix\n(Accuracy: {accuracy*100:.2f}%, N={len(eval_df)})')
    plt.tight_layout()
    plt.savefig('external_test_confusion_matrix.png', dpi=150, bbox_inches='tight')
    print("\n💾 Confusion Matrix 저장: external_test_confusion_matrix.png")
    
    # 클래스별 정확도
    class_accuracies = []
    for i, class_name in enumerate(actual_classes):
        class_mask = eval_df['true_label'] == class_name
        class_correct = (eval_df[class_mask]['true_label'] == eval_df[class_mask]['predicted_label']).sum()
        class_total = class_mask.sum()
        class_acc = (class_correct / class_total * 100) if class_total > 0 else 0
        class_accuracies.append(class_acc)
        print(f"  {class_name}: {class_acc:.2f}% ({class_correct}/{class_total})")
    
    # 클래스별 정확도 막대 그래프
    plt.figure(figsize=(10, 6))
    bars = plt.bar(actual_classes, class_accuracies, color='steelblue')
    plt.axhline(y=accuracy*100, color='red', linestyle='--', label=f'전체 평균: {accuracy*100:.2f}%')
    plt.xlabel('생육단계')
    plt.ylabel('정확도 (%)')
    plt.title('외부 테스트 데이터 - 생육단계별 정확도')
    plt.ylim([0, 105])
    plt.legend()
    
    # 막대 위에 값 표시
    for bar, acc in zip(bars, class_accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('external_test_accuracy_by_class.png', dpi=150, bbox_inches='tight')
    print("💾 클래스별 정확도 저장: external_test_accuracy_by_class.png")

########################################
# 9) 결과 저장
########################################

# 예측 결과를 DataFrame에 추가
df_test['is_correct'] = df_test.apply(
    lambda row: row['predicted_label'] == row['true_label'] if row['can_evaluate'] else None,
    axis=1
)

# 결과 CSV 저장
result_path = Path("external_test_results.csv")
df_test.to_csv(result_path, index=False, encoding='utf-8-sig')
print(f"\n💾 결과 CSV 저장: {result_path}")

########################################
# 10) 틀린 샘플 분석
########################################

if len(eval_df) > 0:
    print("\n" + "="*60)
    print("🔍 오분류 샘플 분석")
    print("="*60)
    
    incorrect = eval_df[eval_df['predicted_label'] != eval_df['true_label']].copy()
    print(f"\n틀린 샘플: {len(incorrect):,}개 / {len(eval_df):,}개 ({len(incorrect)/len(eval_df)*100:.2f}%)")
    
    if len(incorrect) > 0:
        print(f"\n주요 오분류 패턴 (상위 10개):")
        error_patterns = incorrect.groupby(['true_label', 'predicted_label']).size().sort_values(ascending=False).head(10)
        for (true_label, pred_label), count in error_patterns.items():
            print(f"  {true_label} → {pred_label}: {count}건")

########################################
# 11) 착과/과실기 예측 분석
########################################

fruit_df = df_test[df_test['true_label_raw'] == '착과/과실기'].copy()

if len(fruit_df) > 0:
    print("\n" + "="*60)
    print("🍓 착과/과실기 샘플 예측 분석")
    print("="*60)
    
    print(f"\n총 {len(fruit_df):,}개 샘플")
    print(f"\n모델 예측 분포:")
    print(fruit_df['predicted_label'].value_counts())
    
    # 착과/과실기 예측 분포 그래프
    pred_counts = fruit_df['predicted_label'].value_counts()
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(pred_counts.index, pred_counts.values, color='coral')
    plt.xlabel('예측 생육단계')
    plt.ylabel('샘플 수')
    plt.title(f'착과/과실기 데이터의 모델 예측 분포 (N={len(fruit_df)})')
    plt.grid(axis='y', alpha=0.3)
    
    # 막대 위에 값 표시
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('external_test_fruit_prediction.png', dpi=150, bbox_inches='tight')
    print("\n💾 착과/과실기 예측 분포 저장: external_test_fruit_prediction.png")

########################################
# 12) 기존 모델과 비교
########################################

if len(eval_df) > 0:
    print("\n" + "="*60)
    print("📊 기존 모델과 성능 비교")
    print("="*60)
    
    print(f"""
기존 내부 테스트 (4,111개, 금실):
  - Accuracy: 97.86%
  - 정식기: 99.36%
  - 수확기: 98.23%
  - 출뢰기: 97.44%
  - 과실비대기: 97.20%
  - 개화기: 95.27%

외부 테스트 ({len(eval_df):,}개, 설향):
  - Accuracy: {accuracy*100:.2f}%
""")
    
    for class_name, class_acc in zip(actual_classes, class_accuracies):
        print(f"  - {class_name}: {class_acc:.2f}%")

print("\n🎉 외부 테스트 검증 완료!")
