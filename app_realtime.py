# 딸기 생육단계 진단 및 최적 광량 예측 Web UI - 실시간 시뮬레이션
# Streamlit 기반 자동 갱신 시스템

import streamlit as st
import torch
import timm
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import random
import time
import glob

# 페이지 설정
st.set_page_config(
    page_title="🍓 딸기 스마트팜 AI 진단",
    page_icon="🍓",
    layout="wide"
)

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

########################################
# 실시간 데이터 관리
########################################

# 세션 스테이트 초기화
if 'current_image_idx' not in st.session_state:
    st.session_state.current_image_idx = 0
if 'current_stage_idx' not in st.session_state:
    st.session_state.current_stage_idx = 0
if 'auto_refresh' not in st.session_state:
    st.session_state.auto_refresh = False
if 'last_prediction' not in st.session_state:
    st.session_state.last_prediction = None
if 'last_env_data' not in st.session_state:
    st.session_state.last_env_data = None

# 테스트 이미지 경로 (순서대로)
TEST_IMAGE_DIRS = [
    Path("strawberry_growth/strawberry_cls_geumsil_split/test/정식기"),
    Path("strawberry_growth/strawberry_cls_geumsil_split/test/출뢰기"),
    Path("strawberry_growth/strawberry_cls_geumsil_split/test/개화기"),
    Path("strawberry_growth/strawberry_cls_geumsil_split/test/과실비대기"),
    Path("strawberry_growth/strawberry_cls_geumsil_split/test/수확기")
]

# JSON 어노테이션 경로
ANNOTATION_DIRS = [
    Path("strawberry_growth/strawberry_dataset/train/annotations_train"),
    Path("strawberry_growth/strawberry_dataset/val/annotations_val")
]

def get_all_test_images():
    """모든 테스트 이미지를 순서대로 가져오기"""
    all_images = []
    for stage_dir in TEST_IMAGE_DIRS:
        if stage_dir.exists():
            images = sorted(stage_dir.glob("*.jpg"))
            all_images.extend(images)
    return all_images

def find_json_for_image(image_path):
    """이미지 파일명에 해당하는 JSON 찾기"""
    image_name = image_path.stem  # 확장자 제외
    
    # train과 val 폴더에서 검색
    for ann_dir in ANNOTATION_DIRS:
        if not ann_dir.exists():
            continue
            
        # train: 직접 검색
        json_path = ann_dir / f"{image_name}.json"
        if json_path.exists():
            return json_path
        
        # val: 하위 폴더 포함 검색
        for json_file in ann_dir.rglob(f"{image_name}.json"):
            return json_file
    
    return None

def extract_env_data_from_json(json_path):
    """JSON에서 환경 데이터 추출"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # JSON 구조에 따라 환경 데이터 추출
        env_data = {}
        
        # 환경 데이터 추출 (실제 JSON 구조에 맞게 조정 필요)
        if 'environment' in data:
            env = data['environment']
            env_data = {
                'temperature': env.get('temperature', 23.0),
                'humidity': env.get('humidity', 52.0),
                'co2': env.get('co2', 458),
                'leaf_temp': env.get('leaf_temp', 21.0)
            }
        else:
            # 기본값 사용 (JSON에 환경 데이터가 없는 경우)
            env_data = {
                'temperature': random.uniform(20.0, 26.0),
                'humidity': random.uniform(45.0, 65.0),
                'co2': random.randint(400, 600),
                'leaf_temp': random.uniform(18.0, 24.0)
            }
        
        return env_data
    except Exception as e:
        print(f"JSON 파싱 오류: {e}")
        # 기본값 반환
        return {
            'temperature': 23.0,
            'humidity': 52.0,
            'co2': 458,
            'leaf_temp': 21.0
        }

########################################
# 모델 로드 (캐싱)
########################################

@st.cache_resource
def load_classification_model():
    """생육단계 분류 모델 로드"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=5)
    checkpoint = torch.load('best_efficientnet_b3_split_v2.pth', map_location=device)
    model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()
    
    return model, device

@st.cache_resource
def load_light_predictor():
    """광량 예측 모델 로드"""
    model_dir = Path("timeseries_analysis/models")
    
    rf_model = joblib.load(model_dir / "light_predictor_rf_all_stages.pkl")
    scaler = joblib.load(model_dir / "scaler_all_stages.pkl")
    label_encoder = joblib.load(model_dir / "label_encoder_all_stages.pkl")
    
    return rf_model, scaler, label_encoder

@st.cache_data
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

########################################
# 예측 함수
########################################

def predict_growth_stage(image, model, device, transform):
    """이미지로 생육단계 예측"""
    class_names = ['개화기', '과실비대기', '수확기', '정식기', '출뢰기']
    
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)
    
    pred_class = class_names[pred_idx.item()]
    confidence_score = confidence.item() * 100
    
    class_probs = {name: prob.item() * 100 for name, prob in zip(class_names, probs[0])}
    
    return pred_class, confidence_score, class_probs

def predict_optimal_light(growth_stage, temperature, humidity, co2, leaf_temp, 
                         rf_model, scaler, label_encoder):
    """환경 변수로 최적 광량 예측"""
    now = datetime.now()
    hour = now.hour
    month = now.month
    day_of_year = now.timetuple().tm_yday
    
    growth_stage_encoded = label_encoder.transform([growth_stage])[0]
    
    features = np.array([[
        growth_stage_encoded,
        temperature,
        humidity,
        co2,
        leaf_temp,
        hour,
        month,
        day_of_year
    ]])
    
    features_scaled = scaler.transform(features)
    predicted_light = rf_model.predict(features_scaled)[0]
    
    return predicted_light

########################################
# UI 레이아웃
########################################

st.title("🍓 딸기 스마트팜 AI 진단 시스템 (실시간 시뮬레이션)")
st.markdown("---")

# 사이드바
with st.sidebar:
    st.header("⚙️ 시뮬레이션 설정")
    
    # 자동 갱신 토글
    auto_mode = st.toggle("🔄 자동 갱신 모드", value=st.session_state.auto_refresh)
    st.session_state.auto_refresh = auto_mode
    
    if auto_mode:
        refresh_interval = st.slider("갱신 주기 (초)", 5, 30, 10)
        st.info(f"✅ 자동 갱신 활성화\n{refresh_interval}초마다 새 이미지 로드")
    
    st.markdown("---")
    
    # 수동 갱신 버튼
    if st.button("🔄 다음 이미지", use_container_width=True):
        st.session_state.current_image_idx += 1
        st.rerun()
    
    st.markdown("---")
    
    st.header("📊 시스템 정보")
    st.info("""
    **생육단계 분류**
    - 모델: EfficientNet-B3
    - 정확도: 97.86%
    
    **최적 광량 예측**
    - 모델: Random Forest
    - R² Score: 0.9958
    """)

# 메인 컨텐츠
col_left, col_right = st.columns([0.8, 1.2])

########################################
# 왼쪽: 생육단계 진단
########################################

with col_left:
    st.header("📸 생육단계 자동 진단")
    
    # 테스트 이미지 로드
    all_images = get_all_test_images()
    
    if len(all_images) == 0:
        st.error("❌ 테스트 이미지를 찾을 수 없습니다.")
        st.stop()
    
    # 현재 이미지 인덱스
    current_idx = st.session_state.current_image_idx % len(all_images)
    current_image_path = all_images[current_idx]
    
    # 실제 레이블 (폴더명)
    actual_stage = current_image_path.parent.name
    
    # 이미지 로드
    image = Image.open(current_image_path).convert('RGB')
    
    # 이미지 표시
    st.image(image, caption=f"이미지 {current_idx + 1}/{len(all_images)}: {current_image_path.name}", 
             use_container_width=True)
    
    # 예측 수행
    with st.spinner("AI 분석 중..."):
        model, device = load_classification_model()
        transform = get_transform()
        
        pred_class, confidence, class_probs = predict_growth_stage(
            image, model, device, transform
        )
        
        # 세션에 저장
        st.session_state.last_prediction = pred_class
    
    # 결과 표시
    st.markdown("---")
    
    st.metric("AI 신뢰도", f"{confidence:.1f}%")
    
    # 확률 분포
    st.write("**각 단계별 확률:**")
    for stage, prob in sorted(class_probs.items(), key=lambda x: x[1], reverse=True):
        st.progress(prob / 100, text=f"{stage}: {prob:.1f}%")
    
    # 이전 이미지 히스토리 (작은 썸네일)
    st.markdown("---")
    st.caption("📜 최근 진단 기록")
    
    # 최근 7개 이미지만 표시
    history_count = min(7, current_idx + 1)
    start_idx = max(0, current_idx - history_count + 1)
    
    cols = st.columns(7)
    
    for i, col_idx in enumerate(range(start_idx, current_idx + 1)):
        if col_idx < len(all_images):
            hist_img_path = all_images[col_idx]
            hist_img = Image.open(hist_img_path).convert('RGB')
            
            with cols[i]:
                # 작은 썸네일로 표시
                st.image(hist_img, use_container_width=True)
                
                # 현재 이미지 표시
                is_current = (col_idx == current_idx)
                if is_current:
                    st.markdown("<p style='text-align: center; color: red; font-size: 8px; margin: 0;'>●</p>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<p style='text-align: center; font-size: 7px; margin: 0; color: gray;'>#{col_idx + 1}</p>", unsafe_allow_html=True)

########################################
# 오른쪽: 최적 광량 예측
########################################

with col_right:
    st.markdown("#### 💡 최적 광량 자동 예측")
    
    # JSON에서 환경 데이터 로드
    json_path = find_json_for_image(current_image_path)
    
    if json_path:
        env_data = extract_env_data_from_json(json_path)
    else:
        env_data = {
            'temperature': random.uniform(20.0, 26.0),
            'humidity': random.uniform(45.0, 65.0),
            'co2': random.randint(400, 600),
            'leaf_temp': random.uniform(18.0, 24.0)
        }
    
    # 세션에 저장
    st.session_state.last_env_data = env_data
    
    # 환경 데이터 표시
    st.markdown("##### 🌡️ 현재 환경 센서 값")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("온도", f"{env_data['temperature']:.1f}°C")
        st.metric("습도", f"{env_data['humidity']:.1f}%")
    with col2:
        st.metric("CO2", f"{env_data['co2']} ppm")
        st.metric("잎온도", f"{env_data['leaf_temp']:.1f}°C")
    
    st.markdown("---")
    
    # 광량 예측
    if st.session_state.last_prediction:
        with st.spinner("최적 광량 계산 중..."):
            rf_model, scaler, label_encoder = load_light_predictor()
            
            optimal_light = predict_optimal_light(
                st.session_state.last_prediction,
                env_data['temperature'],
                env_data['humidity'],
                env_data['co2'],
                env_data['leaf_temp'],
                rf_model, scaler, label_encoder
            )
        
        # 결과 표시
        st.markdown("##### 📊 예측 결과")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("🌟 최적 광량", f"{optimal_light:.1f} μmol/m²/s")
        with col2:
            now = datetime.now()
            st.info(f"**예측 시각**\n{now.strftime('%H:%M:%S')}")
        
        # 생육단계별 평균과 비교
        avg_lights = {
            '정식기': 195.5,
            '출뢰기': 191.7,
            '개화기': 192.8,
            '과실비대기': 220.0,
            '수확기': 150.0
        }
        
        avg = avg_lights.get(st.session_state.last_prediction, optimal_light)
        diff = optimal_light - avg
        
        st.markdown("---")
        st.caption(f"**{st.session_state.last_prediction} 평균:** {avg:.1f}")
        st.caption(f"**현재 추천:** {optimal_light:.1f}")
        
        if abs(diff) < 5:
            st.success("✅ 최적 상태!")
            st.success(f"**예측 생육단계: {st.session_state.last_prediction}**")
        elif diff > 0:
            st.warning(f"⚠️ 평균보다 {diff:.1f} 높음 → 조명 강도 증가")
        else:
            st.info(f"ℹ️ 평균보다 {abs(diff):.1f} 낮음 → 환경 최적화")
        
        # ICT 제어 시스템 상태 표시
        st.markdown("---")
        st.markdown("##### 🎛️ ICT 제어 시스템")
        
        control_col1, control_col2 = st.columns(2)
        
        with control_col1:
            # LED 조명 제어
            led_status = "🟢 작동 중" if abs(diff) < 10 else "🟡 조정 중"
            st.metric("LED 조명", f"{optimal_light:.0f} μmol/m²/s", 
                     delta=f"{diff:+.1f}" if diff != 0 else "최적")
            st.caption(f"상태: {led_status}")
            
            # CO2 발생기
            co2_target = 450 if st.session_state.last_prediction != "과실비대기" else 500
            co2_diff = env_data['co2'] - co2_target
            st.metric("CO2 발생기", f"{env_data['co2']} ppm",
                     delta=f"{co2_diff:+.0f}")
            st.caption("상태: 🟢 정상")
        
        with control_col2:
            # 냉난방 시스템
            temp_target = 23.0
            temp_diff = env_data['temperature'] - temp_target
            temp_status = "🟢 정상" if abs(temp_diff) < 2 else "🟡 조정 중"
            st.metric("냉난방 시스템", f"{env_data['temperature']:.1f}°C",
                     delta=f"{temp_diff:+.1f}")
            st.caption(f"상태: {temp_status}")
            
            # 환기 시스템
            humid_target = 60.0
            humid_diff = env_data['humidity'] - humid_target
            humid_status = "🟢 정상" if abs(humid_diff) < 10 else "🟡 조정 중"
            st.metric("환기 시스템", f"{env_data['humidity']:.0f}%",
                     delta=f"{humid_diff:+.0f}")
            st.caption(f"상태: {humid_status}")

########################################
# 자동 갱신
########################################

if st.session_state.auto_refresh:
    # 자동으로 다음 이미지로
    time.sleep(refresh_interval)
    st.session_state.current_image_idx += 1
    st.rerun()

########################################
# 하단 통계
########################################

st.markdown("---")

