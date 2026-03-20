import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer
from scipy.stats import randint, uniform
import joblib
import time
from datetime import datetime

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*70)
print("🎲 RandomizedSearchCV로 Random Forest 하이퍼파라미터 튜닝")
print("="*70)

########################################
# 1) 데이터 로드
########################################

data_path = Path("data/strawberry_environment_data.csv")
df = pd.read_csv(data_path)

print(f"\n📊 전체 데이터: {len(df):,}개")

# 광량이 0이 아닌 데이터만 사용
df_with_light = df[df['irradiance'] > 0].copy()
print(f"✅ 광량 데이터 있는 샘플: {len(df_with_light):,}개")

########################################
# 2) 특성 엔지니어링
########################################

# 생육단계 인코딩
le = LabelEncoder()
df_with_light['growth_stage_encoded'] = le.fit_transform(df_with_light['growth_stage'])

# 날짜/시간 특성 추출
df_with_light['date_captured'] = pd.to_datetime(df_with_light['date_captured'])
df_with_light['hour'] = df_with_light['date_captured'].dt.hour
df_with_light['month'] = df_with_light['date_captured'].dt.month
df_with_light['day_of_year'] = df_with_light['date_captured'].dt.dayofyear

# 🔥 이전 분석에서 최고 성능을 보인 전체 특성 세트 사용
features = [
    'growth_stage_encoded',  # 생육단계
    'temperature',           # 온도
    'humidity',             # 습도 (중요도 52.96%)
    'co2',                  # CO2
    'leaf_temp',           # 잎온도
    'hour',                # 시간 (중요도 23.14%)
    'month',               # 월
    'day_of_year'          # 연중 일수
]

target_col = 'irradiance'

# 결측치 제거
all_cols = features + [target_col]
df_clean = df_with_light[all_cols].dropna()
print(f"✅ 학습 가능 데이터: {len(df_clean):,}개")

########################################
# 3) 학습/테스트 분리
########################################

X = df_clean[features]
y = df_clean[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n📌 Train: {len(X_train):,}개 | Test: {len(X_test):,}개")

# 스케일링
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

########################################
# 4) 베이스라인 모델 (비교용)
########################################

print("\n" + "="*70)
print("📊 베이스라인 모델 (현재 하이퍼파라미터)")
print("="*70)

baseline_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

baseline_model.fit(X_train_scaled, y_train)
y_pred_baseline = baseline_model.predict(X_test_scaled)

baseline_mae = mean_absolute_error(y_test, y_pred_baseline)
baseline_rmse = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
baseline_r2 = r2_score(y_test, y_pred_baseline)

print(f"\n베이스라인 성능:")
print(f"  MAE:  {baseline_mae:.2f}")
print(f"  RMSE: {baseline_rmse:.2f}")
print(f"  R²:   {baseline_r2:.4f}")

########################################
# 5) RandomizedSearchCV 하이퍼파라미터 튜닝
########################################

print("\n" + "="*70)
print("🎲 RandomizedSearchCV 시작")
print("="*70)

# 🔥 파라미터 분포 정의 (Random Search 방식)
param_distributions = {
    'max_depth': randint(5, 35),                    # 5~35 사이 정수 (균일 분포)
    'n_estimators': randint(50, 500),               # 50~500 사이 정수
    'max_features': randint(2, len(features)+1),    # 2~8 사이 정수
    'min_samples_leaf': randint(1, 10),             # 1~10 사이 정수
    'min_samples_split': randint(2, 20)             # 2~20 사이 정수
}

print(f"\n파라미터 분포:")
print(f"  max_depth: 5~35 사이 균일 분포")
print(f"  n_estimators: 50~500 사이 균일 분포")
print(f"  max_features: 2~{len(features)} 사이 균일 분포")
print(f"  min_samples_leaf: 1~10 사이 균일 분포")
print(f"  min_samples_split: 2~20 사이 균일 분포")

# RandomizedSearchCV 설정
n_iter = 100  # 랜덤 샘플링 횟수

print(f"\n🎯 랜덤 샘플링 횟수: {n_iter}개")
print(f"💡 GridSearch 대비 장점:")
print(f"   - GridSearch(320개 조합) vs RandomSearch({n_iter}개 샘플링)")
print(f"   - 더 넓은 범위를 빠르게 탐색 가능")
print(f"   - 연속적인 값 탐색으로 더 나은 성능 발견 가능")

rf_random = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

# MAE를 최소화하는 것이 목표
mae_scorer = make_scorer(mean_absolute_error, greater_is_better=False)

random_search = RandomizedSearchCV(
    estimator=rf_random,
    param_distributions=param_distributions,
    n_iter=n_iter,           # 랜덤 샘플링 횟수
    cv=3,                    # 3-fold 교차검증
    scoring=mae_scorer,      # MAE 기준으로 최적화
    verbose=2,               # 진행 상황 출력
    n_jobs=-1,               # 모든 CPU 사용
    random_state=42,
    return_train_score=True
)

print("\n⏳ RandomizedSearchCV 실행 중... (예상 소요 시간: 3~10분)")
print("   ※ verbose=2로 설정하여 진행 상황을 실시간으로 볼 수 있습니다.\n")

start_time = time.time()
random_search.fit(X_train_scaled, y_train)
end_time = time.time()

training_time = end_time - start_time
print(f"\n✅ RandomizedSearchCV 완료! (소요 시간: {training_time/60:.1f}분)")

########################################
# 6) 최적 하이퍼파라미터 결과
########################################

print("\n" + "="*70)
print("🏆 최적 하이퍼파라미터")
print("="*70)

best_params = random_search.best_params_
print("\n최적 파라미터:")
for key, value in sorted(best_params.items()):
    print(f"  {key}: {value}")

print(f"\n최고 CV MAE: {-random_search.best_score_:.2f}")

# 최적 모델로 테스트 세트 평가
best_model = random_search.best_estimator_
y_pred_best = best_model.predict(X_test_scaled)

best_mae = mean_absolute_error(y_test, y_pred_best)
best_rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))
best_r2 = r2_score(y_test, y_pred_best)

print(f"\n최적 모델 테스트 성능:")
print(f"  MAE:  {best_mae:.2f}")
print(f"  RMSE: {best_rmse:.2f}")
print(f"  R²:   {best_r2:.4f}")

########################################
# 7) 성능 향상 비교
########################################

print("\n" + "="*70)
print("📊 베이스라인 vs RandomSearch 모델 비교")
print("="*70)

comparison_df = pd.DataFrame({
    'Model': ['Baseline', 'RandomSearch'],
    'MAE': [baseline_mae, best_mae],
    'RMSE': [baseline_rmse, best_rmse],
    'R²': [baseline_r2, best_r2]
})

print("\n", comparison_df.to_string(index=False))

# 개선율 계산
mae_improvement = ((baseline_mae - best_mae) / baseline_mae) * 100
rmse_improvement = ((baseline_rmse - best_rmse) / baseline_rmse) * 100
r2_improvement = ((best_r2 - baseline_r2) / baseline_r2) * 100

print(f"\n📈 성능 개선:")
print(f"  MAE:  {mae_improvement:+.2f}% {'✅ 개선' if mae_improvement > 0 else '❌ 악화'}")
print(f"  RMSE: {rmse_improvement:+.2f}% {'✅ 개선' if rmse_improvement > 0 else '❌ 악화'}")
print(f"  R²:   {r2_improvement:+.2f}% {'✅ 개선' if r2_improvement > 0 else '❌ 악화'}")

########################################
# 8) RandomizedSearchCV 결과 시각화
########################################

# CV 결과를 DataFrame으로 변환
cv_results = pd.DataFrame(random_search.cv_results_)

# 상위 20개 조합의 파라미터 분포 시각화
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

params = ['max_depth', 'n_estimators', 'max_features', 'min_samples_leaf', 'min_samples_split']
colors_list = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

for idx, (param, color) in enumerate(zip(params, colors_list)):
    ax = axes[idx // 3, idx % 3]
    
    # 모든 시도한 값들
    param_col = f'param_{param}'
    values = cv_results[param_col].values
    scores = -cv_results['mean_test_score'].values  # MAE로 변환
    
    # Scatter plot
    ax.scatter(values, scores, alpha=0.6, c=color, s=50)
    
    # 최적값 표시
    best_val = best_params[param]
    best_score = -random_search.best_score_
    ax.scatter([best_val], [best_score], color='red', s=200, marker='*', 
               edgecolors='black', linewidths=2, label=f'Best: {best_val}', zorder=5)
    
    ax.set_xlabel(param, fontsize=11, fontweight='bold')
    ax.set_ylabel('MAE', fontsize=11, fontweight='bold')
    ax.set_title(f'{param} vs MAE', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

# 6번째 서브플롯: 전체 성능 분포
ax = axes[1, 2]
all_scores = -cv_results['mean_test_score'].values
ax.hist(all_scores, bins=30, color='#34495e', alpha=0.7, edgecolor='black')
ax.axvline(x=best_mae, color='red', linestyle='--', linewidth=2, label=f'Best: {best_mae:.2f}')
ax.axvline(x=baseline_mae, color='blue', linestyle='--', linewidth=2, label=f'Baseline: {baseline_mae:.2f}')
ax.set_xlabel('MAE', fontsize=11, fontweight='bold')
ax.set_ylabel('빈도', fontsize=11, fontweight='bold')
ax.set_title('MAE 분포', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('data/randomsearch_results.png', dpi=150, bbox_inches='tight')
print("\n💾 RandomSearch 결과 저장: data/randomsearch_results.png")

# 베이스라인 vs RandomSearch 비교 그래프
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

models = ['Baseline', 'RandomSearch']
colors = ['#3498db', '#9b59b6']

# MAE 비교
x_pos = np.arange(len(models))
axes[0].bar(x_pos, [baseline_mae, best_mae], color=colors)
axes[0].set_ylabel('MAE (낮을수록 좋음)', fontsize=12, fontweight='bold')
axes[0].set_title('평균 절대 오차 비교', fontsize=14, fontweight='bold')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(models)
axes[0].set_ylim([0, max(baseline_mae, best_mae) * 1.2])
for i, v in enumerate([baseline_mae, best_mae]):
    axes[0].text(i, v + 0.1, f'{v:.2f}', ha='center', fontweight='bold')

# RMSE 비교
axes[1].bar(x_pos, [baseline_rmse, best_rmse], color=colors)
axes[1].set_ylabel('RMSE (낮을수록 좋음)', fontsize=12, fontweight='bold')
axes[1].set_title('평균 제곱근 오차 비교', fontsize=14, fontweight='bold')
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(models)
axes[1].set_ylim([0, max(baseline_rmse, best_rmse) * 1.2])
for i, v in enumerate([baseline_rmse, best_rmse]):
    axes[1].text(i, v + 0.2, f'{v:.2f}', ha='center', fontweight='bold')

# R² 비교
axes[2].bar(x_pos, [baseline_r2, best_r2], color=colors)
axes[2].set_ylabel('R² (높을수록 좋음)', fontsize=12, fontweight='bold')
axes[2].set_title('결정계수 비교', fontsize=14, fontweight='bold')
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(models)
axes[2].set_ylim([0, 1])
for i, v in enumerate([baseline_r2, best_r2]):
    axes[2].text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('data/baseline_vs_randomsearch.png', dpi=150, bbox_inches='tight')
print("💾 비교 그래프 저장: data/baseline_vs_randomsearch.png")

########################################
# 9) Feature Importance
########################################

feature_importance = pd.DataFrame({
    'feature': features,
    'importance': best_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "="*70)
print("🔍 Feature Importance (RandomSearch 모델)")
print("="*70)
print("\n", feature_importance.to_string(index=False))

# Feature Importance 시각화
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'], color='#9b59b6')
plt.xlabel('Importance', fontsize=12, fontweight='bold')
plt.ylabel('Feature', fontsize=12, fontweight='bold')
plt.title(f'Feature Importance - RandomSearch (R² = {best_r2:.4f})', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('data/feature_importance_randomsearch.png', dpi=150, bbox_inches='tight')
print("\n💾 Feature Importance 저장: data/feature_importance_randomsearch.png")

########################################
# 10) 최적 모델 저장
########################################

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

# RandomSearch 모델이 더 좋으면 저장
if best_r2 > baseline_r2:
    joblib.dump(best_model, model_dir / "light_predictor_rf_randomsearch.pkl")
    joblib.dump(scaler, model_dir / "scaler_randomsearch.pkl")
    joblib.dump(le, model_dir / "label_encoder_randomsearch.pkl")
    
    # 하이퍼파라미터 저장
    with open(model_dir / "best_params_randomsearch.txt", "w", encoding="utf-8") as f:
        f.write("="*70 + "\n")
        f.write("RandomizedSearchCV 최적 하이퍼파라미터\n")
        f.write("="*70 + "\n\n")
        f.write(f"학습 시간: {training_time/60:.1f}분\n")
        f.write(f"CV 폴드 수: 3\n")
        f.write(f"랜덤 샘플링 횟수: {n_iter}개\n\n")
        
        f.write("최적 파라미터:\n")
        for key, value in sorted(best_params.items()):
            f.write(f"  {key}: {value}\n")
        
        f.write(f"\n성능:\n")
        f.write(f"  Test MAE:  {best_mae:.2f}\n")
        f.write(f"  Test RMSE: {best_rmse:.2f}\n")
        f.write(f"  Test R²:   {best_r2:.4f}\n")
        
        f.write(f"\n베이스라인 대비 개선:\n")
        f.write(f"  MAE:  {mae_improvement:+.2f}%\n")
        f.write(f"  RMSE: {rmse_improvement:+.2f}%\n")
        f.write(f"  R²:   {r2_improvement:+.2f}%\n")
        
        f.write(f"\nFeatures ({len(features)}개):\n")
        for feat in features:
            imp = feature_importance[feature_importance['feature'] == feat]['importance'].values[0]
            f.write(f"  - {feat}: {imp:.4f}\n")
    
    print("\n" + "="*70)
    print("✅ RandomSearch 모델 저장 완료!")
    print("="*70)
    print("\n저장된 파일:")
    print("  - models/light_predictor_rf_randomsearch.pkl")
    print("  - models/scaler_randomsearch.pkl")
    print("  - models/label_encoder_randomsearch.pkl")
    print("  - models/best_params_randomsearch.txt")
    print("  - data/randomsearch_results.png")
    print("  - data/baseline_vs_randomsearch.png")
    print("  - data/feature_importance_randomsearch.png")
else:
    print("\n" + "="*70)
    print("⚠️ 베이스라인 모델이 더 좋은 성능을 보입니다.")
    print("="*70)
    print("\nRandomSearch 모델을 저장하지 않습니다.")

# 상위 10개 조합 출력
print("\n" + "="*70)
print("🏅 상위 10개 하이퍼파라미터 조합")
print("="*70)

top_10 = cv_results.nsmallest(10, 'rank_test_score')[
    ['rank_test_score', 'mean_test_score', 'std_test_score', 
     'param_n_estimators', 'param_max_depth', 'param_max_features', 
     'param_min_samples_leaf', 'param_min_samples_split']
].copy()

top_10['mean_test_score'] = -top_10['mean_test_score']  # MAE로 변환
top_10.columns = ['Rank', 'CV_MAE', 'Std', 'n_estimators', 'max_depth', 
                  'max_features', 'min_samples_leaf', 'min_samples_split']

print("\n", top_10.to_string(index=False))

print("\n🎉 RandomizedSearchCV 튜닝 완료!")
print(f"\n최종 결과: {'✅ 성능 향상!' if best_r2 > baseline_r2 else '⚠️ 베이스라인 유지'}")
print(f"\n💡 RandomSearch vs GridSearch:")
print(f"   - RandomSearch: {n_iter}개 샘플링, 더 넓은 범위 탐색")
print(f"   - GridSearch: 320개 조합, 정해진 격자 탐색")
print(f"   - RandomSearch는 연속적인 값을 탐색하여 더 나은 조합 발견 가능!")
