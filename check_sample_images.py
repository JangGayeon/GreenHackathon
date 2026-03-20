# 오분류 샘플 이미지 확인 스크립트
# 실제로 출뢰기가 맞는지, 모델 예측이 맞는지 육안 확인

import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import random

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 결과 로드
df = pd.read_csv('external_test_results.csv')

# 각 예측 클래스별로 샘플 추출
predictions = ['정식기', '출뢰기', '개화기', '과실비대기', '수확기']

fig, axes = plt.subplots(5, 5, figsize=(20, 20))

for i, pred_class in enumerate(predictions):
    # 해당 클래스로 예측된 샘플들
    samples = df[df['predicted_label'] == pred_class].sample(min(5, len(df[df['predicted_label'] == pred_class])))
    
    for j, (idx, row) in enumerate(samples.iterrows()):
        if j >= 5:
            break
        
        try:
            img = Image.open(row['image_path'])
            axes[i, j].imshow(img)
            axes[i, j].axis('off')
            axes[i, j].set_title(f"예측: {pred_class}\n실제: {row['true_label']}", fontsize=10)
        except:
            axes[i, j].text(0.5, 0.5, '이미지 로드 실패', ha='center', va='center')
            axes[i, j].axis('off')

plt.suptitle('생장기(출뢰기) 데이터의 모델 예측 샘플\n(각 행: 모델이 해당 클래스로 예측한 샘플들)', fontsize=16)
plt.tight_layout()
plt.savefig('sample_images_by_prediction.png', dpi=150, bbox_inches='tight')
print("💾 샘플 이미지 저장: sample_images_by_prediction.png")
print("\n이미지를 열어서 확인해보세요!")
print("- 모델이 수확기로 예측한 이미지에 실제로 빨간 열매가 있나요?")
print("- 모델이 개화기로 예측한 이미지에 꽃이 있나요?")
print("- 출뢰기로 예측한 이미지가 진짜 출뢰기처럼 보이나요?")
