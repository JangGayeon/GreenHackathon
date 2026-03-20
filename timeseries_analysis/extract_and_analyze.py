import json
import glob
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

########################################
# 1) JSON 데이터 추출
########################################

DATA_ROOT = Path(r"C:\Green_hackton\strawberry_growth\strawberry_dataset")
TRAIN_JSON_DIR = DATA_ROOT / "train" / "annotations_train"
VAL_JSON_DIR = DATA_ROOT / "val" / "annotations_val"

print("="*60)
print("📊 딸기 생육 환경 데이터 추출 및 상관관계 분석")
print("="*60)

def extract_data_from_json(json_path):
    """JSON 파일에서 필요한 데이터 추출"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        img = data.get('images', {})
        envs = data.get('envrionments', [])
        growth = data.get('growth_index', {})
        
        # 환경 데이터 평균 (여러 시간대 있으면 평균)
        if envs:
            avg_env = {
                'ti_value': np.mean([float(e.get('ti_value', 0) or 0) for e in envs]),
                'hi_value': np.mean([float(e.get('hi_value', 0) or 0) for e in envs]),
                'ci_value': np.mean([float(e.get('ci_value', 0) or 0) for e in envs]),
                'ir_value': np.mean([float(e.get('ir_value', 0) or 0) for e in envs]),
                'tl_value': np.mean([float(e.get('tl_value', 0) or 0) for e in envs]),
            }
        else:
            avg_env = {}
        
        record = {
            # 기본 정보
            'date_captured': img.get('date_captured'),
            'farm_id': img.get('farm_id'),
            'crops_id': img.get('crops_id'),
            'kind_type': img.get('kind_type'),
            'growth_stage': img.get('growth_stage'),
            
            # 환경 데이터
            'temperature': avg_env.get('ti_value'),  # 온도
            'humidity': avg_env.get('hi_value'),      # 습도
            'co2': avg_env.get('ci_value'),          # CO2
            'irradiance': avg_env.get('ir_value'),   # 광량 ⭐
            'leaf_temp': avg_env.get('tl_value'),    # 잎 온도
            
            # 생장 지표
            'stem_length': growth.get('stem_length'),
            'leaf_cnt': growth.get('leaf_cnt'),
            'leaf_width': growth.get('leaf_width'),
            'leaf_length': growth.get('leaf_length'),
            'stem_thick': growth.get('stem_thick'),
            'fr_weight': growth.get('fr_weight'),
        }
        
        return record
    
    except Exception as e:
        return None

print("\n📁 JSON 파일 수집 중...")
json_files = glob.glob(str(TRAIN_JSON_DIR / "*.json")) + glob.glob(str(VAL_JSON_DIR / "*.json"))
print(f"총 {len(json_files):,}개 JSON 파일 발견")

print("\n📊 데이터 추출 중...")
records = []
for json_path in tqdm(json_files, desc="추출 진행"):
    record = extract_data_from_json(json_path)
    if record:
        records.append(record)

df = pd.DataFrame(records)

# 데이터 저장
output_dir = Path("data")
output_dir.mkdir(exist_ok=True)
csv_path = output_dir / "strawberry_environment_data.csv"
df.to_csv(csv_path, index=False, encoding='utf-8-sig')
print(f"\n✅ 데이터 저장 완료: {csv_path}")
print(f"📌 총 {len(df):,}개 레코드")

########################################
# 2) 기초 통계
########################################

print("\n" + "="*60)
print("📊 기초 통계 분석")
print("="*60)

print("\n▶ 품종별 데이터 분포:")
print(df['kind_type'].value_counts())

print("\n▶ 생육단계별 데이터 분포:")
print(df['growth_stage'].value_counts())

print("\n▶ 환경 변수 기초 통계:")
env_cols = ['temperature', 'humidity', 'co2', 'irradiance', 'leaf_temp']
print(df[env_cols].describe())

########################################
# 3) 금실 품종만 필터링
########################################

df_geumsil = df[df['kind_type'] == '금실'].copy()
print(f"\n✅ 금실 품종 데이터: {len(df_geumsil):,}개")

########################################
# 4) 상관관계 분석
########################################

print("\n" + "="*60)
print("🔗 상관관계 분석 (금실 품종)")
print("="*60)

# 숫자형 컬럼만 선택
numeric_cols = ['temperature', 'humidity', 'co2', 'irradiance', 'leaf_temp']
df_corr = df_geumsil[numeric_cols].dropna()

if len(df_corr) > 0:
    print(f"\n분석 샘플 수: {len(df_corr):,}개")
    
    # 상관계수 계산
    corr_matrix = df_corr.corr()
    
    print("\n▶ 상관계수 행렬:")
    print(corr_matrix.round(3))
    
    # 시각화
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt='.3f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=1,
        cbar_kws={"shrink": 0.8}
    )
    plt.title('환경 변수 간 상관관계 (금실 품종)', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('data/correlation_matrix.png', dpi=150, bbox_inches='tight')
    print(f"\n💾 상관관계 히트맵 저장: data/correlation_matrix.png")
else:
    print("\n⚠️ 상관관계 분석에 충분한 데이터가 없습니다.")

########################################
# 5) 생육단계별 환경 변수 평균
########################################

print("\n" + "="*60)
print("📈 생육단계별 환경 변수 평균")
print("="*60)

stage_means = df_geumsil.groupby('growth_stage')[numeric_cols].mean()
print("\n", stage_means.round(2))

# 시각화
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    stage_data = df_geumsil.groupby('growth_stage')[col].mean().sort_values(ascending=False)
    axes[idx].bar(range(len(stage_data)), stage_data.values, color='steelblue')
    axes[idx].set_xticks(range(len(stage_data)))
    axes[idx].set_xticklabels(stage_data.index, rotation=45, ha='right')
    axes[idx].set_title(f'{col} by 생육단계', fontsize=12)
    axes[idx].set_ylabel('평균값')
    axes[idx].grid(axis='y', alpha=0.3)

# 마지막 subplot 제거
fig.delaxes(axes[-1])

plt.tight_layout()
plt.savefig('data/environment_by_stage.png', dpi=150, bbox_inches='tight')
print(f"\n💾 생육단계별 환경 그래프 저장: data/environment_by_stage.png")

########################################
# 6) 광량과 다른 변수들의 관계
########################################

print("\n" + "="*60)
print("💡 광량(Irradiance)과 다른 환경 변수의 관계")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

scatter_vars = ['temperature', 'humidity', 'co2', 'leaf_temp']
for idx, var in enumerate(scatter_vars):
    df_plot = df_geumsil[[var, 'irradiance']].dropna()
    if len(df_plot) > 0:
        axes[idx].scatter(df_plot[var], df_plot['irradiance'], alpha=0.5, s=10)
        axes[idx].set_xlabel(var)
        axes[idx].set_ylabel('광량 (irradiance)')
        axes[idx].set_title(f'광량 vs {var}')
        axes[idx].grid(alpha=0.3)
        
        # 상관계수 표시
        corr_val = df_plot[[var, 'irradiance']].corr().iloc[0, 1]
        axes[idx].text(0.05, 0.95, f'상관계수: {corr_val:.3f}', 
                      transform=axes[idx].transAxes, 
                      verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('data/irradiance_relationships.png', dpi=150, bbox_inches='tight')
print(f"\n💾 광량 관계 그래프 저장: data/irradiance_relationships.png")

print("\n" + "="*60)
print("✅ 분석 완료!")
print("="*60)
print("\n생성된 파일:")
print("  - data/strawberry_environment_data.csv")
print("  - data/correlation_matrix.png")
print("  - data/environment_by_stage.png")
print("  - data/irradiance_relationships.png")
