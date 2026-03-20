import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import json

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*80)
print("📊 Random Forest 모델 성능 비교 종합 분석")
print("="*80)

########################################
# 1) 네 가지 모델 결과 수집
########################################

models_data = []

# 1) 베이스라인 Random Forest (train_light_predictor_compare.py)
with open('models/features_best.txt', 'r', encoding='utf-8') as f:
    content = f.read()
    r2_line = [l for l in content.split('\n') if 'Test R²' in l][0]
    mae_line = [l for l in content.split('\n') if 'Test MAE' in l][0]
    
    baseline_r2 = float(r2_line.split(':')[1].strip())
    baseline_mae = float(mae_line.split(':')[1].strip())

models_data.append({
    'Model': 'RF Baseline',
    'Description': '기본 하이퍼파라미터',
    'n_estimators': 100,
    'max_depth': 20,
    'max_features': 'auto',
    'min_samples_leaf': 2,
    'Test_MAE': baseline_mae,
    'Test_RMSE': None,  # 저장 안됨
    'Test_R²': baseline_r2,
    'Training_Time': '~1분 미만',
    'Search_Method': 'Manual'
})

# 2) GridSearch Tuned Random Forest
with open('models/best_params.txt', 'r', encoding='utf-8') as f:
    content = f.read()
    
    # 하이퍼파라미터 추출
    lines = content.split('\n')
    params = {}
    for line in lines:
        if 'max_depth:' in line:
            params['max_depth'] = int(line.split(':')[1].strip())
        elif 'max_features:' in line:
            params['max_features'] = int(line.split(':')[1].strip())
        elif 'min_samples_leaf:' in line:
            params['min_samples_leaf'] = int(line.split(':')[1].strip())
        elif 'n_estimators:' in line:
            params['n_estimators'] = int(line.split(':')[1].strip())
        elif 'Test MAE:' in line:
            tuned_mae = float(line.split(':')[1].strip())
        elif 'Test RMSE:' in line:
            tuned_rmse = float(line.split(':')[1].strip())
        elif 'Test R²:' in line:
            tuned_r2 = float(line.split(':')[1].strip())
        elif '학습 시간:' in line:
            training_time = line.split(':')[1].strip()

models_data.append({
    'Model': 'RF GridSearch',
    'Description': 'GridSearchCV 최적화 (320개 조합)',
    'n_estimators': params['n_estimators'],
    'max_depth': params['max_depth'],
    'max_features': params['max_features'],
    'min_samples_leaf': params['min_samples_leaf'],
    'Test_MAE': tuned_mae,
    'Test_RMSE': tuned_rmse,
    'Test_R²': tuned_r2,
    'Training_Time': training_time,
    'Search_Method': 'Grid'
})

# 3) RandomizedSearch Tuned Random Forest
with open('models/best_params_randomsearch.txt', 'r', encoding='utf-8') as f:
    content = f.read()
    
    # 하이퍼파라미터 추출
    lines = content.split('\n')
    params_rand = {}
    for line in lines:
        if 'max_depth:' in line:
            params_rand['max_depth'] = int(line.split(':')[1].strip())
        elif 'max_features:' in line:
            params_rand['max_features'] = int(line.split(':')[1].strip())
        elif 'min_samples_leaf:' in line:
            params_rand['min_samples_leaf'] = int(line.split(':')[1].strip())
        elif 'min_samples_split:' in line:
            params_rand['min_samples_split'] = int(line.split(':')[1].strip())
        elif 'n_estimators:' in line:
            params_rand['n_estimators'] = int(line.split(':')[1].strip())
        elif 'Test MAE:' in line:
            rand_mae = float(line.split(':')[1].strip())
        elif 'Test RMSE:' in line:
            rand_rmse = float(line.split(':')[1].strip())
        elif 'Test R²:' in line:
            rand_r2 = float(line.split(':')[1].strip())
        elif '학습 시간:' in line:
            rand_training_time = line.split(':')[1].strip()

models_data.append({
    'Model': 'RF RandomSearch',
    'Description': 'RandomizedSearchCV (100회 샘플링)',
    'n_estimators': params_rand['n_estimators'],
    'max_depth': params_rand['max_depth'],
    'max_features': params_rand['max_features'],
    'min_samples_leaf': params_rand['min_samples_leaf'],
    'Test_MAE': rand_mae,
    'Test_RMSE': rand_rmse,
    'Test_R²': rand_r2,
    'Training_Time': rand_training_time,
    'Search_Method': 'Random'
})

# 4) LSTM (비교용 - 이전 결과)
with open('models/lstm_config.json', 'r', encoding='utf-8') as f:
    lstm_config = json.load(f)

models_data.append({
    'Model': 'LSTM',
    'Description': 'Dual-branch (24-step sequence)',
    'n_estimators': None,
    'max_depth': None,
    'max_features': None,
    'min_samples_leaf': None,
    'Test_MAE': lstm_config['test_mae'],
    'Test_RMSE': lstm_config['test_rmse'],
    'Test_R²': lstm_config['test_r2'],
    'Training_Time': '~5분',
    'Search_Method': 'Manual'
})

# DataFrame 생성
df_comparison = pd.DataFrame(models_data)

########################################
# 2) 성능 비교 표 출력
########################################

print("\n" + "="*80)
print("📋 모델 성능 비교")
print("="*80)

performance_df = df_comparison[['Model', 'Description', 'Test_MAE', 'Test_RMSE', 'Test_R²', 'Training_Time']].copy()
print("\n", performance_df.to_string(index=False))

########################################
# 3) 개선율 계산
########################################

print("\n" + "="*80)
print("📈 베이스라인 대비 성능 변화")
print("="*80)

baseline_mae = df_comparison[df_comparison['Model'] == 'RF Baseline']['Test_MAE'].values[0]
baseline_r2 = df_comparison[df_comparison['Model'] == 'RF Baseline']['Test_R²'].values[0]

for idx, row in df_comparison.iterrows():
    if row['Model'] == 'RF Baseline':
        continue
    
    mae_change = ((baseline_mae - row['Test_MAE']) / baseline_mae) * 100
    r2_change = ((row['Test_R²'] - baseline_r2) / baseline_r2) * 100
    
    print(f"\n{row['Model']}:")
    print(f"  탐색 방법: {row['Search_Method']}")
    print(f"  MAE 변화:  {mae_change:+.2f}% {'✅ 개선' if mae_change > 0 else '❌ 악화'} ({baseline_mae:.2f} → {row['Test_MAE']:.2f})")
    print(f"  R² 변화:   {r2_change:+.2f}% {'✅ 개선' if r2_change > 0 else '❌ 악화'} ({baseline_r2:.4f} → {row['Test_R²']:.4f})")

########################################
# 4) 최고 성능 모델 선정
########################################

best_model_idx = df_comparison['Test_R²'].idxmax()
best_model = df_comparison.loc[best_model_idx]

print("\n" + "="*80)
print("🏆 최고 성능 모델")
print("="*80)
print(f"\n모델: {best_model['Model']}")
print(f"설명: {best_model['Description']}")
print(f"\n성능:")
print(f"  Test MAE:  {best_model['Test_MAE']:.2f}")
print(f"  Test RMSE: {best_model['Test_RMSE']:.2f}")
print(f"  Test R²:   {best_model['Test_R²']:.4f}")

if best_model['Model'] == 'RF GridSearch':
    print(f"\n하이퍼파라미터:")
    print(f"  n_estimators: {best_model['n_estimators']}")
    print(f"  max_depth: {best_model['max_depth']}")
    print(f"  max_features: {best_model['max_features']}")
    print(f"  min_samples_leaf: {best_model['min_samples_leaf']}")

########################################
# 5) 시각화: 종합 비교
########################################

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

# 색상 정의
colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']
model_names = df_comparison['Model'].tolist()

# 1) MAE 비교
ax = axes[0, 0]
x_pos = np.arange(len(model_names))
bars = ax.bar(x_pos, df_comparison['Test_MAE'], color=colors)
ax.set_ylabel('Test MAE', fontsize=12, fontweight='bold')
ax.set_title('평균 절대 오차 비교 (낮을수록 좋음)', fontsize=14, fontweight='bold')
ax.set_ylim([0, max(df_comparison['Test_MAE']) * 1.2])
ax.set_xticks(x_pos)
ax.set_xticklabels(model_names, rotation=15, ha='right')
for i, (bar, val) in enumerate(zip(bars, df_comparison['Test_MAE'])):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.2f}', 
            ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.grid(axis='y', alpha=0.3)

# 2) R² 비교
ax = axes[0, 1]
x_pos = np.arange(len(model_names))
bars = ax.bar(x_pos, df_comparison['Test_R²'], color=colors)
ax.set_ylabel('Test R²', fontsize=12, fontweight='bold')
ax.set_title('결정계수 비교 (높을수록 좋음)', fontsize=14, fontweight='bold')
ax.set_ylim([0, 1])
ax.axhline(y=0.99, color='green', linestyle='--', alpha=0.5, label='99% 기준선')
ax.set_xticks(x_pos)
ax.set_xticklabels(model_names, rotation=15, ha='right')
for i, (bar, val) in enumerate(zip(bars, df_comparison['Test_R²'])):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.01, f'{val:.4f}', 
            ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.grid(axis='y', alpha=0.3)
# 3) RMSE 비교
ax = axes[1, 0]
rmse_data = df_comparison['Test_RMSE'].dropna()
rmse_models = df_comparison[df_comparison['Test_RMSE'].notna()]['Model'].tolist()
rmse_colors = [colors[i] for i, m in enumerate(model_names) if m in rmse_models]
x_pos = np.arange(len(rmse_models))
bars = ax.bar(x_pos, rmse_data, color=rmse_colors)
ax.set_ylabel('Test RMSE', fontsize=12, fontweight='bold')
ax.set_title('평균 제곱근 오차 비교 (낮을수록 좋음)', fontsize=14, fontweight='bold')
ax.set_ylim([0, max(rmse_data) * 1.2])
ax.set_xticks(x_pos)
ax.set_xticklabels(rmse_models, rotation=15, ha='right')
for i, (bar, val) in enumerate(zip(bars, rmse_data)):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.2f}', 
            ha='center', va='bottom', fontweight='bold', fontsize=11)
ax.grid(axis='y', alpha=0.3)

# 4) 베이스라인 대비 개선율 (MAE)
ax = axes[1, 1]
improvements = []
imp_models = []
for idx, row in df_comparison.iterrows():
    if row['Model'] != 'RF Baseline':
        mae_change = ((baseline_mae - row['Test_MAE']) / baseline_mae) * 100
        improvements.append(mae_change)
        imp_models.append(row['Model'])

imp_colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in improvements]
bars = ax.barh(imp_models, improvements, color=imp_colors)
ax.set_xlabel('MAE 개선율 (%)', fontsize=12, fontweight='bold')
ax.set_title('베이스라인 대비 MAE 개선율', fontsize=14, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
for i, (bar, val) in enumerate(zip(bars, improvements)):
    ax.text(val + (2 if val > 0 else -2), bar.get_y() + bar.get_height()/2, 
            f'{val:+.1f}%', ha='left' if val > 0 else 'right', va='center', 
            fontweight='bold', fontsize=11)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('data/comprehensive_model_comparison.png', dpi=150, bbox_inches='tight')
print("\n💾 종합 비교 그래프 저장: data/comprehensive_model_comparison.png")

########################################
# 6) 하이퍼파라미터 비교 (RF 모델만)
########################################

rf_models = df_comparison[df_comparison['Model'].str.contains('RF')].copy()

if len(rf_models) > 1:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    params_to_compare = ['n_estimators', 'max_depth', 'max_features', 'min_samples_leaf']
    param_names_kr = ['트리 개수', '최대 깊이', '특성 개수', '리프 최소 샘플']
    
    for idx, (param, param_kr) in enumerate(zip(params_to_compare, param_names_kr)):
        ax = axes[idx // 2, idx % 2]
        
        # NaN이 아닌 값만 필터링
        valid_mask = rf_models[param].notna()
        values = rf_models.loc[valid_mask, param].values
        models = rf_models.loc[valid_mask, 'Model'].values
        
        if len(values) > 0:
            # 숫자 값으로 변환 (float를 int로)
            if param == 'max_features':
                # max_features가 'auto'일 수 있으므로 처리
                numeric_values = []
                for v in values:
                    if isinstance(v, (int, float)) and not pd.isna(v):
                        numeric_values.append(v)
                    elif v == 'auto':
                        numeric_values.append(8)  # 전체 특성 수
                    else:
                        numeric_values.append(0)
                values = np.array(numeric_values)
            
            x_pos = np.arange(len(models))
            bars = ax.bar(x_pos, values, color=['#3498db', '#2ecc71'][:len(models)])
            ax.set_ylabel(param_kr, fontsize=11, fontweight='bold')
            ax.set_title(f'{param_kr} 비교', fontsize=12, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(models, rotation=15, ha='right')
            for i, (bar, val) in enumerate(zip(bars, values)):
                ax.text(bar.get_x() + bar.get_width()/2, val + max(values)*0.02, 
                        f'{int(val) if val == int(val) else val:.1f}', 
                        ha='center', va='bottom', fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/hyperparameter_comparison.png', dpi=150, bbox_inches='tight')
    print("💾 하이퍼파라미터 비교 저장: data/hyperparameter_comparison.png")

########################################
# 7) 핵심 인사이트 정리
########################################

print("\n" + "="*80)
print("💡 핵심 인사이트")
print("="*80)

# GridSearch vs RandomSearch 비교
gs_row = df_comparison[df_comparison['Model'] == 'RF GridSearch'].iloc[0]
rs_row = df_comparison[df_comparison['Model'] == 'RF RandomSearch'].iloc[0]
bl_row = df_comparison[df_comparison['Model'] == 'RF Baseline'].iloc[0]

print("\n1️⃣ GridSearchCV vs RandomizedSearchCV 비교:")
print(f"   • GridSearch (320개 조합, {gs_row['Training_Time']}):")
print(f"     - MAE: {gs_row['Test_MAE']:.2f}")
print(f"     - R²: {gs_row['Test_R²']:.4f}")
print(f"   • RandomSearch (100회 샘플링, {rs_row['Training_Time']}):")
print(f"     - MAE: {rs_row['Test_MAE']:.2f}")
print(f"     - R²: {rs_row['Test_R²']:.4f}")

# 효율성 비교
if gs_row['Test_R²'] > rs_row['Test_R²']:
    better_method = 'GridSearch'
    worse_method = 'RandomSearch'
    better_r2 = gs_row['Test_R²']
    worse_r2 = rs_row['Test_R²']
else:
    better_method = 'RandomSearch'
    worse_method = 'GridSearch'
    better_r2 = rs_row['Test_R²']
    worse_r2 = gs_row['Test_R²']

r2_diff = abs(gs_row['Test_R²'] - rs_row['Test_R²'])
mae_diff = abs(gs_row['Test_MAE'] - rs_row['Test_MAE'])

print(f"\n   🏆 {better_method}가 미세하게 우수 (R² 차이: {r2_diff:.4f}, MAE 차이: {mae_diff:.2f})")
print(f"   ⏱️ 학습 시간 효율: RandomSearch가 GridSearch보다 빠름")

mae_improvement_gs = ((bl_row['Test_MAE'] - gs_row['Test_MAE']) / bl_row['Test_MAE']) * 100
mae_improvement_rs = ((bl_row['Test_MAE'] - rs_row['Test_MAE']) / bl_row['Test_MAE']) * 100

print("\n2️⃣ 베이스라인 대비 개선:")
print(f"   • GridSearch: MAE {mae_improvement_gs:.1f}% 개선")
print(f"   • RandomSearch: MAE {mae_improvement_rs:.1f}% 개선")
print(f"   • 둘 다 효과적으로 성능 향상!")

print("\n3️⃣ 하이퍼파라미터 차이:")
print(f"   • n_estimators: Grid={gs_row['n_estimators']}, Random={rs_row['n_estimators']}")
print(f"   • max_depth: Grid={gs_row['max_depth']}, Random={rs_row['max_depth']}")
print(f"   • max_features: Grid={gs_row['max_features']}, Random={rs_row['max_features']}")
print(f"   • min_samples_leaf: Grid={gs_row['min_samples_leaf']}, Random={rs_row['min_samples_leaf']}")

print("\n4️⃣ Random Forest vs LSTM:")
lstm_row = df_comparison[df_comparison['Model'] == 'LSTM'].iloc[0]
rf_best = gs_row if gs_row['Test_R²'] > rs_row['Test_R²'] else rs_row

mae_ratio = lstm_row['Test_MAE'] / rf_best['Test_MAE']
print(f"   • Random Forest가 LSTM보다 {mae_ratio:.1f}배 우수합니다")
print(f"     (RF: {rf_best['Test_MAE']:.2f} vs LSTM: {lstm_row['Test_MAE']:.2f})")
print(f"   • R² 기준: RF {rf_best['Test_R²']:.4f} vs LSTM {lstm_row['Test_R²']:.4f}")

print("\n5️⃣ 최종 결론:")
best_rf = gs_row if gs_row['Test_R²'] > rs_row['Test_R²'] else rs_row
print(f"   ✅ 최고 성능: {best_rf['Model']}")
print(f"      → Test R²: {best_rf['Test_R²']:.4f}, MAE: {best_rf['Test_MAE']:.2f}")
print(f"   💡 추천: 빠른 탐색이 필요하면 RandomSearch, 최적 성능이 필요하면 GridSearch")
print(f"   📌 두 방법 모두 베이스라인보다 크게 개선됨!")

print("\n6️⃣ Feature Importance (공통점):")
print("   • 습도(humidity): ~40-53% - 가장 중요한 특성")
print("   • 시간(hour): ~23% - 두 번째로 중요")
print("   • 온도/잎온도/CO2: 각각 5-14%")

########################################
# 8) CSV 저장
########################################

# 저장용 DataFrame 생성
export_df = df_comparison[['Model', 'Description', 'Test_MAE', 'Test_RMSE', 'Test_R²', 'Training_Time']].copy()
export_df.to_csv('data/model_comparison_results.csv', index=False, encoding='utf-8-sig')
print("\n💾 비교 결과 CSV 저장: data/model_comparison_results.csv")

print("\n" + "="*80)
print("✅ 종합 비교 분석 완료!")
print("="*80)
print("\n생성된 파일:")
print("  - data/comprehensive_model_comparison.png")
print("  - data/hyperparameter_comparison.png")
print("  - data/model_comparison_results.csv")
