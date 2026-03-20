# 딸기 최적 광량 예측 - LSTM 모델
# Random Forest (R² 0.9977)와 성능 비교

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import joblib

# TensorFlow 임포트 (조용히)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding, Input, concatenate, TimeDistributed, Flatten
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("🔥 LSTM 기반 최적 광량 예측 모델")
print("="*60)

########################################
# 1) 데이터 로드
########################################

data_path = Path("data/strawberry_environment_data.csv")
df = pd.read_csv(data_path)

print(f"\n📊 전체 데이터: {len(df):,}개")

# 광량이 0이 아닌 데이터만 사용
df = df[df['irradiance'] > 0].copy()
print(f"✅ 광량 데이터 있는 샘플: {len(df):,}개")

########################################
# 2) 특성 엔지니어링
########################################

# 날짜/시간 파싱
df['date_captured'] = pd.to_datetime(df['date_captured'])
df = df.sort_values('date_captured').reset_index(drop=True)

# 시간 특성 추출
df['hour'] = df['date_captured'].dt.hour
df['dayofweek'] = df['date_captured'].dt.dayofweek
df['month'] = df['date_captured'].dt.month
df['day_of_year'] = df['date_captured'].dt.dayofyear

# 생육단계 Label Encoding
le = LabelEncoder()
df['growth_stage_encoded'] = le.fit_transform(df['growth_stage'])

print(f"\n✅ 특성 추출 완료: {len(df):,}개")

# 연속형 특성 (Random Forest의 all_features와 동일 - light_prev 제외)
CONT_FEATURES = [
    'temperature',
    'humidity',
    'co2',
    'leaf_temp',
    'hour',
    'month',
    'day_of_year'
]

# 범주형 특성
CAT_FEATURE = ['growth_stage_encoded']

# 타겟
TARGET = 'irradiance'

########################################
# 3) 데이터 분할 (시계열 순서 유지)
########################################

SEQ_LENGTH = 24  # 과거 24시간(샘플) 참고
TRAIN_SPLIT = 0.8

split_idx = int(len(df) * TRAIN_SPLIT)

# Train/Test 분리
df_train = df.iloc[:split_idx].copy()
df_test = df.iloc[split_idx:].copy()

print(f"\n📌 Train: {len(df_train):,}개 | Test: {len(df_test):,}개")

########################################
# 4) 스케일링 (Train에만 fit)
########################################

# 연속형 특성 스케일러
scaler_cont = MinMaxScaler()
df_train[CONT_FEATURES] = scaler_cont.fit_transform(df_train[CONT_FEATURES])
df_test[CONT_FEATURES] = scaler_cont.transform(df_test[CONT_FEATURES])

# 타겟 스케일러
scaler_y = MinMaxScaler()
df_train[[TARGET]] = scaler_y.fit_transform(df_train[[TARGET]])
df_test[[TARGET]] = scaler_y.transform(df_test[[TARGET]])

########################################
# 5) 시계열 시퀀스 생성 (Sliding Window)
########################################

def create_sequences(df, cont_features, cat_feature, target, seq_length):
    """
    과거 seq_length 시간의 데이터로 다음 시점의 target 예측
    """
    X_cont, X_cat, y = [], [], []
    
    for i in range(len(df) - seq_length):
        # 연속형 특성: [i:i+seq_length] 시퀀스
        X_cont.append(df.iloc[i:i+seq_length][cont_features].values)
        
        # 범주형 특성: [i:i+seq_length] 시퀀스
        X_cat.append(df.iloc[i:i+seq_length][cat_feature].values)
        
        # 타겟: i+seq_length 시점 (미래값)
        y.append(df.iloc[i+seq_length][target])
    
    return np.array(X_cont), np.array(X_cat), np.array(y)

print(f"\n🔄 시계열 시퀀스 생성 중 (SEQ_LENGTH={SEQ_LENGTH})...")

X_cont_train, X_cat_train, y_train = create_sequences(
    df_train, CONT_FEATURES, CAT_FEATURE, TARGET, SEQ_LENGTH
)
X_cont_test, X_cat_test, y_test = create_sequences(
    df_test, CONT_FEATURES, CAT_FEATURE, TARGET, SEQ_LENGTH
)

print(f"\n[데이터 형태]")
print(f"  연속형 Train: {X_cont_train.shape}")  # (samples, 24, 8)
print(f"  범주형 Train: {X_cat_train.shape}")  # (samples, 24, 1)
print(f"  타겟 Train:   {y_train.shape}")      # (samples,)
print(f"  연속형 Test:  {X_cont_test.shape}")
print(f"  범주형 Test:  {X_cat_test.shape}")
print(f"  타겟 Test:    {y_test.shape}")

########################################
# 6) LSTM 모델 구축 (함수형 API)
########################################

NUM_CONT_FEATURES = X_cont_train.shape[2]
NUM_CAT_VOCAB = len(le.classes_)  # 생육단계 개수
EMBEDDING_DIM = 4

print(f"\n🏗️ LSTM 모델 구축 중...")
print(f"  연속형 특성: {NUM_CONT_FEATURES}개")
print(f"  범주형 Vocab: {NUM_CAT_VOCAB}개")

# 1. 연속형 특성 입력 브랜치 (LSTM)
cont_input = Input(shape=(SEQ_LENGTH, NUM_CONT_FEATURES), name='continuous_input')
lstm_out = LSTM(units=64, return_sequences=True)(cont_input)
lstm_out = Dropout(0.3)(lstm_out)
lstm_out = LSTM(units=32, return_sequences=False)(lstm_out)
lstm_out = Dropout(0.3)(lstm_out)

# 2. 범주형 특성 입력 브랜치 (Embedding)
cat_input = Input(shape=(SEQ_LENGTH,), name='categorical_input')
embed_out = Embedding(input_dim=NUM_CAT_VOCAB, output_dim=EMBEDDING_DIM, input_length=SEQ_LENGTH)(cat_input)
embed_out = LSTM(units=16, return_sequences=False)(embed_out)

# 3. 두 브랜치 결합
merged = concatenate([lstm_out, embed_out])
final_dense = Dense(units=32, activation='relu')(merged)
final_dense = Dropout(0.2)(final_dense)
output = Dense(units=1, activation='linear', name='output')(final_dense)

# 모델 정의
model = Model(inputs=[cont_input, cat_input], outputs=output)

# 컴파일
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mean_squared_error',
    metrics=['mae']
)

model.summary()

########################################
# 7) 모델 학습
########################################

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

checkpoint = ModelCheckpoint(
    filepath=str(model_dir / "light_predictor_lstm_best.keras"),
    monitor='val_loss',
    save_best_only=True,
    verbose=0
)

print("\n" + "="*60)
print("🚀 LSTM 모델 학습 시작")
print("="*60)

# 범주형 입력 reshape: (samples, 24, 1) → (samples, 24)
X_cat_train_flat = X_cat_train.squeeze(-1)
X_cat_test_flat = X_cat_test.squeeze(-1)

history = model.fit(
    [X_cont_train, X_cat_train_flat], y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

print("\n✅ 학습 완료!")

########################################
# 8) 예측 및 평가
########################################

print("\n" + "="*60)
print("📊 모델 성능 평가")
print("="*60)

# 예측
y_train_pred = model.predict([X_cont_train, X_cat_train_flat], verbose=0)
y_test_pred = model.predict([X_cont_test, X_cat_test_flat], verbose=0)

# 역변환
y_train_real = scaler_y.inverse_transform(y_train.reshape(-1, 1))
y_train_pred_real = scaler_y.inverse_transform(y_train_pred)

y_test_real = scaler_y.inverse_transform(y_test.reshape(-1, 1))
y_test_pred_real = scaler_y.inverse_transform(y_test_pred)

# Train 성능
train_mae = mean_absolute_error(y_train_real, y_train_pred_real)
train_rmse = np.sqrt(mean_squared_error(y_train_real, y_train_pred_real))
train_r2 = r2_score(y_train_real, y_train_pred_real)

print(f"\n▶ Train Set:")
print(f"  MAE:  {train_mae:.2f}")
print(f"  RMSE: {train_rmse:.2f}")
print(f"  R²:   {train_r2:.4f}")

# Test 성능
test_mae = mean_absolute_error(y_test_real, y_test_pred_real)
test_rmse = np.sqrt(mean_squared_error(y_test_real, y_test_pred_real))
test_r2 = r2_score(y_test_real, y_test_pred_real)

print(f"\n▶ Test Set:")
print(f"  MAE:  {test_mae:.2f}")
print(f"  RMSE: {test_rmse:.2f}")
print(f"  R²:   {test_r2:.4f}")

########################################
# 9) Random Forest와 비교
########################################

print("\n" + "="*60)
print("🏆 Random Forest vs LSTM 비교")
print("="*60)

rf_results = {
    'Test MAE': 1.78,
    'Test RMSE': 5.15,
    'Test R²': 0.9977
}

print(f"\n{'Model':<20} {'MAE':<10} {'RMSE':<10} {'R²':<10}")
print("-" * 50)
print(f"{'Random Forest':<20} {rf_results['Test MAE']:<10.2f} {rf_results['Test RMSE']:<10.2f} {rf_results['Test R²']:<10.4f}")
print(f"{'LSTM':<20} {test_mae:<10.2f} {test_rmse:<10.2f} {test_r2:<10.4f}")

mae_diff = test_mae - rf_results['Test MAE']
r2_diff = test_r2 - rf_results['Test R²']

if mae_diff < 0:
    print(f"\n✅ LSTM이 MAE에서 {abs(mae_diff):.2f} 더 좋음!")
else:
    print(f"\n⚠️ Random Forest가 MAE에서 {mae_diff:.2f} 더 좋음")

if r2_diff > 0:
    print(f"✅ LSTM이 R²에서 {r2_diff:.4f} 더 좋음!")
else:
    print(f"⚠️ Random Forest가 R²에서 {abs(r2_diff):.4f} 더 좋음")

########################################
# 10) 시각화
########################################

# Loss Curve
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['loss'], label='Train Loss')
axes[0].plot(history.history['val_loss'], label='Val Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (MSE)')
axes[0].set_title('학습 곡선')
axes[0].legend()
axes[0].grid(True)

# Actual vs Predicted
axes[1].scatter(y_test_real, y_test_pred_real, alpha=0.5, s=10)
axes[1].plot([y_test_real.min(), y_test_real.max()], 
             [y_test_real.min(), y_test_real.max()], 'r--', lw=2)
axes[1].set_xlabel('실제 광량 (Actual)')
axes[1].set_ylabel('예측 광량 (Predicted)')
axes[1].set_title(f'LSTM 예측 성능 (R² = {test_r2:.4f})')
axes[1].grid(True)

plt.tight_layout()
plt.savefig('data/lstm_performance.png', dpi=150, bbox_inches='tight')
print("\n💾 성능 그래프 저장: data/lstm_performance.png")

# 시계열 예측 비교 (최근 300개)
plt.figure(figsize=(15, 6))
range_view = min(300, len(y_test_real))
plt.plot(y_test_real[-range_view:], label='실제 광량', color='blue', linewidth=2)
plt.plot(y_test_pred_real[-range_view:], label='LSTM 예측', color='red', linestyle='--', linewidth=2)
plt.xlabel('Time Step')
plt.ylabel('광량 (Irradiance)')
plt.title(f'시계열 광량 예측 (최근 {range_view}개 시점)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('data/lstm_timeseries.png', dpi=150, bbox_inches='tight')
print("💾 시계열 그래프 저장: data/lstm_timeseries.png")

# 오차 분포
residuals = y_test_real - y_test_pred_real
plt.figure(figsize=(10, 5))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='steelblue')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
plt.xlabel('오차 (실제 - 예측)')
plt.ylabel('빈도')
plt.title(f'예측 오차 분포 (평균: {residuals.mean():.2f}, 표준편차: {residuals.std():.2f})')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('data/lstm_residuals.png', dpi=150, bbox_inches='tight')
print("💾 오차 분포 그래프 저장: data/lstm_residuals.png")

########################################
# 11) 모델 저장
########################################

# 스케일러 저장
joblib.dump(scaler_cont, model_dir / "scaler_lstm_cont.pkl")
joblib.dump(scaler_y, model_dir / "scaler_lstm_y.pkl")
joblib.dump(le, model_dir / "label_encoder_lstm.pkl")

# 설정 저장
config = {
    'seq_length': SEQ_LENGTH,
    'cont_features': CONT_FEATURES,
    'cat_feature': CAT_FEATURE,
    'target': TARGET,
    'test_mae': float(test_mae),
    'test_rmse': float(test_rmse),
    'test_r2': float(test_r2)
}

import json
with open(model_dir / "lstm_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2, ensure_ascii=False)

print("\n" + "="*60)
print("✅ LSTM 모델 저장 완료!")
print("="*60)
print("\n저장된 파일:")
print("  - models/light_predictor_lstm_best.keras")
print("  - models/scaler_lstm_cont.pkl")
print("  - models/scaler_lstm_y.pkl")
print("  - models/label_encoder_lstm.pkl")
print("  - models/lstm_config.json")
print("  - data/lstm_performance.png")
print("  - data/lstm_timeseries.png")
print("  - data/lstm_residuals.png")

print("\n🎉 LSTM 학습 및 비교 완료!")
