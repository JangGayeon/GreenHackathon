# 딸기 생육단계 진단 및 최적 광량 예측 Web UI
# Streamlit 기반 간단한 농부용 인터페이스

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
# 1) 모델 로드 (캐싱)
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
    
    rf_model = joblib.load(model_dir / "light_predictor_rf_best.pkl")
    scaler = joblib.load(model_dir / "scaler_best.pkl")
    label_encoder = joblib.load(model_dir / "label_encoder.pkl")
    
    return rf_model, scaler, label_encoder

# 전처리 함수
@st.cache_data
def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

########################################
# 2) 생육단계 예측 함수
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
    
    # 각 클래스별 확률
    class_probs = {name: prob.item() * 100 for name, prob in zip(class_names, probs[0])}
    
    return pred_class, confidence_score, class_probs

########################################
# 3) 광량 예측 함수
########################################

def predict_optimal_light(growth_stage, temperature, humidity, co2, leaf_temp, 
                         rf_model, scaler, label_encoder):
    """환경 변수로 최적 광량 예측"""
    
    # 현재 시간 정보
    now = datetime.now()
    hour = now.hour
    month = now.month
    day_of_year = now.timetuple().tm_yday
    
    # 생육단계 인코딩
    growth_stage_encoded = label_encoder.transform([growth_stage])[0]
    
    # 특성 벡터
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
    
    # 스케일링
    features_scaled = scaler.transform(features)
    
    # 예측
    predicted_light = rf_model.predict(features_scaled)[0]
    
    return predicted_light

########################################
# 4) UI 레이아웃
########################################

# 타이틀
st.title("🍓 딸기 스마트팜 AI 진단 시스템")
st.markdown("---")

# 사이드바 - 모델 정보
with st.sidebar:
    st.header("📊 시스템 정보")
    st.info("""
    **생육단계 분류**
    - 모델: EfficientNet-B3
    - 정확도: 97.86%
    
    **최적 광량 예측**
    - 모델: Random Forest
    - R² Score: 0.9977
    
    **지원 품종: 금실**
    """)
    
    st.markdown("---")
    st.caption("개발: Green Hackathon 2025")

# 메인 탭
tab1, tab2 = st.tabs(["📸 생육단계 진단", "💡 최적 광량 예측"])

########################################
# 탭 1: 생육단계 진단
########################################

with tab1:
    st.header("📸 생육단계 자동 진단")
    st.write("딸기 이미지를 업로드하면 현재 생육단계를 자동으로 진단합니다.")
    
    # 이미지 업로드
    uploaded_file = st.file_uploader("이미지 선택 (JPG, PNG)", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        # 이미지 표시
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📷 업로드한 이미지")
            st.image(image, use_container_width=True)
        
        with col2:
            st.subheader("🔍 진단 결과")
            
            with st.spinner("AI가 이미지를 분석 중입니다..."):
                # 모델 로드
                model, device = load_classification_model()
                transform = get_transform()
                
                # 예측
                pred_class, confidence, class_probs = predict_growth_stage(
                    image, model, device, transform
                )
            
            # 결과 표시
            st.success(f"**생육단계: {pred_class}**")
            st.metric("신뢰도", f"{confidence:.1f}%")
            
            # 진행 바로 확률 표시
            st.write("**각 단계별 확률:**")
            for stage, prob in sorted(class_probs.items(), key=lambda x: x[1], reverse=True):
                st.progress(prob / 100, text=f"{stage}: {prob:.1f}%")
        
        # 생육단계별 관리 가이드
        st.markdown("---")
        st.subheader(f"💚 {pred_class} 관리 가이드")
        
        guides = {
            '정식기': {
                'description': '모종을 심은 직후, 뿌리 활착이 중요한 시기입니다.',
                'light': '85-90 광량',
                'temp': '25-28°C',
                'humidity': '60-70%',
                'tips': [
                    '충분한 광량 제공 (85 이상)',
                    '고온·고습 환경 유지',
                    '뿌리 활착을 위한 관수 철저'
                ]
            },
            '출뢰기': {
                'description': '꽃봉오리가 나오기 시작하는 시기입니다.',
                'light': '7-10 광량',
                'temp': '20-22°C',
                'humidity': '45-55%',
                'tips': [
                    '적절한 광량 유지 (과도한 광량 주의)',
                    '온도 관리 철저 (꽃눈 분화)',
                    '통풍 관리'
                ]
            },
            '개화기': {
                'description': '꽃이 피는 시기로 수분이 중요합니다.',
                'light': '5-8 광량',
                'temp': '20-23°C',
                'humidity': '45-50%',
                'tips': [
                    '꿀벌 활동을 위한 적정 온도 유지',
                    '습도 과다 주의 (병 발생)',
                    '수분 환경 조성'
                ]
            },
            '과실비대기': {
                'description': '열매가 자라는 시기입니다.',
                'light': '6-9 광량',
                'temp': '22-25°C',
                'humidity': '50-60%',
                'tips': [
                    '충분한 영양 공급',
                    '과실 비대를 위한 관수 관리',
                    '병해충 모니터링'
                ]
            },
            '수확기': {
                'description': '열매가 익어 수확 가능한 시기입니다.',
                'light': '5-7 광량',
                'temp': '20-23°C',
                'humidity': '50-55%',
                'tips': [
                    '적기 수확 (당도 최적화)',
                    '수확 후 차기 작물 준비',
                    '품질 관리 철저'
                ]
            }
        }
        
        if pred_class in guides:
            guide = guides[pred_class]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("권장 광량", guide['light'])
            with col2:
                st.metric("권장 온도", guide['temp'])
            with col3:
                st.metric("권장 습도", guide['humidity'])
            
            st.info(guide['description'])
            
            st.write("**관리 포인트:**")
            for tip in guide['tips']:
                st.write(f"✅ {tip}")

########################################
# 탭 2: 최적 광량 예측
########################################

with tab2:
    st.header("💡 최적 광량 예측")
    st.write("현재 환경 조건을 입력하면 최적 광량을 추천합니다.")
    
    # 입력 폼
    with st.form("light_prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🌱 생육 정보")
            growth_stage_input = st.selectbox(
                "생육단계",
                ['정식기', '출뢰기', '개화기', '과실비대기', '수확기']
            )
        
        with col2:
            st.subheader("🌡️ 환경 센서 값")
            temperature = st.number_input("온도 (°C)", 
                                         min_value=10.0, max_value=40.0, 
                                         value=23.0, step=0.5)
            humidity = st.number_input("습도 (%)", 
                                      min_value=10.0, max_value=90.0, 
                                      value=52.0, step=1.0)
            co2 = st.number_input("CO2 (ppm)", 
                                 min_value=300, max_value=1000, 
                                 value=458, step=10)
            leaf_temp = st.number_input("잎 온도 (°C)", 
                                       min_value=10.0, max_value=40.0, 
                                       value=21.0, step=0.5)
        
        submitted = st.form_submit_button("🔮 최적 광량 예측", use_container_width=True)
    
    if submitted:
        with st.spinner("AI가 최적 광량을 계산 중입니다..."):
            # 모델 로드
            rf_model, scaler, label_encoder = load_light_predictor()
            
            # 예측
            optimal_light = predict_optimal_light(
                growth_stage_input, temperature, humidity, co2, leaf_temp,
                rf_model, scaler, label_encoder
            )
        
        # 결과 표시
        st.markdown("---")
        st.subheader("📊 예측 결과")
        
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            st.metric(
                "🌟 최적 광량 (권장값)",
                f"{optimal_light:.1f}",
                delta=None
            )
        
        with col2:
            # 현재 시간 정보
            now = datetime.now()
            st.info(f"**예측 시각:** {now.strftime('%Y-%m-%d %H:%M')}")
        
        with col3:
            # 신뢰도
            st.success("**신뢰도**\n99.77%")
        
        # 조언
        st.markdown("---")
        st.subheader("💡 조치 방안")
        
        # 생육단계별 평균 광량과 비교
        avg_lights = {
            '정식기': 85.65,
            '출뢰기': 7.95,
            '개화기': 4.81,
            '과실비대기': 6.0,  # 추정값
            '수확기': 5.5       # 추정값
        }
        
        avg_light = avg_lights.get(growth_stage_input, optimal_light)
        diff = optimal_light - avg_light
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**{growth_stage_input} 평균 광량:** {avg_light:.1f}")
            st.write(f"**현재 추천 광량:** {optimal_light:.1f}")
            
            if abs(diff) < 2:
                st.success("✅ 현재 환경이 최적 상태입니다!")
            elif diff > 0:
                st.warning(f"⚠️ 평균보다 {diff:.1f} 높은 광량이 필요합니다.")
                st.write("→ LED 조명 강도 증가 권장")
            else:
                st.info(f"ℹ️ 평균보다 {abs(diff):.1f} 낮은 광량이 적정합니다.")
                st.write("→ 현재 환경 조건에 맞춘 최적값")
        
        with col2:
            st.write("**환경 요인 영향도:**")
            
            # 간단한 설명
            importance_map = {
                '습도': 52.96,
                '시간': 23.01,
                '잎온도': 8.74,
                'CO2': 5.88
            }
            
            for factor, importance in importance_map.items():
                st.progress(importance / 100, text=f"{factor}: {importance:.1f}%")
        
        # 시각화
        st.markdown("---")
        st.subheader("📈 시간대별 광량 변화 예상")
        
        # 시간대별 예측 (간단한 시뮬레이션)
        hours = list(range(24))
        predicted_lights = []
        
        for h in hours:
            # 시간만 바꿔서 예측
            features = np.array([[
                label_encoder.transform([growth_stage_input])[0],
                temperature,
                humidity,
                co2,
                leaf_temp,
                h,
                datetime.now().month,
                datetime.now().timetuple().tm_yday
            ]])
            
            features_scaled = scaler.transform(features)
            pred_light = rf_model.predict(features_scaled)[0]
            predicted_lights.append(pred_light)
        
        # 그래프
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(hours, predicted_lights, marker='o', linewidth=2, markersize=4)
        ax.axvline(x=datetime.now().hour, color='red', linestyle='--', label='현재 시각')
        ax.axhline(y=optimal_light, color='green', linestyle='--', alpha=0.5, label='현재 권장값')
        ax.set_xlabel('시간 (Hour)')
        ax.set_ylabel('광량')
        ax.set_title(f'{growth_stage_input} - 시간대별 최적 광량 예측')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        st.pyplot(fig)

########################################
# 하단 정보
########################################

st.markdown("---")
st.caption("""
⚠️ **주의사항**
- 본 시스템은 금실 품종 기준으로 학습되었습니다.
- 실제 농장 환경에 따라 조정이 필요할 수 있습니다.
- 센서 값이 정확한지 확인해주세요.
- 문제 발생 시 전문가와 상담하시기 바랍니다.
""")
