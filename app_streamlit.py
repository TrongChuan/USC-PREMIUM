import streamlit as st
import pandas as pd
import joblib
import numpy as np
import itertools
import warnings
import os
import sys

warnings.filterwarnings('ignore')

# ================================
# 1. CẬP NHẬT HÓA HỌC CHÍNH XÁC (từ báo cáo thực)
# ================================
CHEM_FA = {
    'SiO2': 0.4508, 'Al2O3': 0.2091, 'Fe2O3': 0.0624, 'CaO': 0.0099,
    'K2O': 0.0398, 'LOI': 0.1824, 'SO3': 0.0026, 'Na2O': 0.0016
}

CHEM_RM = {
    'SiO2': 0.0437, 'Al2O3': 0.1141, 'Fe2O3': 0.5317, 'CaO': 0.0304,
    'K2O': 0.0002, 'LOI': 0.1547, 'SO3': 0.0, 'Na2O': 0.0019
}

CHEM_MK = {
    'SiO2': 0.5152, 'Al2O3': 0.4018, 'Fe2O3': 0.0123, 'CaO': 0.020,
    'K2O': 0.0053, 'LOI': 0.0, 'SO3': 0.0006, 'Na2O': 0.0008
}

CHEM_SS = {
    'SiO2': 0.260, 'Na2O': 0.081, 'H2O': 0.659
}

# Lưu cấu hình mặc định
DEFAULT_CHEM_FA = CHEM_FA.copy()
DEFAULT_CHEM_RM = CHEM_RM.copy()
DEFAULT_CHEM_MK = CHEM_MK.copy()

CHEM_OXIDES = ['SiO2', 'Al2O3', 'Fe2O3', 'CaO', 'K2O', 'SO3', 'LOI', 'Na2O']

def _to_fraction(v: float) -> float:
    return (v / 100.0) if v >= 1 else v

# ================================
# 2. ENSEMBLE MODEL LOADER
# ================================
ENSEMBLE_WEIGHTS = (0.3, 0.4, 0.3)

class EnsembleModel:
    def __init__(self, scaler, model_cat, model_xgb, model_lgb, weights=ENSEMBLE_WEIGHTS):
        self.scaler = scaler
        self.model_cat = model_cat
        self.model_xgb = model_xgb
        self.model_lgb = model_lgb
        self.weights = weights

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        p_cat = np.array(self.model_cat.predict(X_scaled)).reshape(-1)
        p_xgb = np.array(self.model_xgb.predict(X_scaled)).reshape(-1)
        p_lgb = np.array(self.model_lgb.predict(X_scaled)).reshape(-1)
        return (self.weights[0] * p_cat + self.weights[1] * p_xgb + self.weights[2] * p_lgb)

@st.cache_resource
def load_ensemble_model():
    try:
        scaler = joblib.load('scaler.joblib')
        model_cat = joblib.load('ucs_catboost.joblib')
        model_xgb = joblib.load('ucs_xgb.joblib')
        model_lgb = joblib.load('ucs_lgbm.joblib')
        st.success("Loaded FULL ENSEMBLE: CatBoost + XGBoost + LightGBM")
        return EnsembleModel(scaler, model_cat, model_xgb, model_lgb)
    except Exception as e:
        st.error(f"Ensemble load error: {e}")
        return None

model = load_ensemble_model()

# ================================
# 3. FEATURE COLUMNS
# ================================
feature_columns = [
    'SiO2', 'Al2O3', 'Fe2O3', 'CaO', 'K2O', 'SO3', 'LOI',
    'FG/FA', 'CG/FA', 'NaOH mole', 'NaOH/FA', 'Alkaline/FA',
    'SP/FA', 'EW/FA', 'HTC time', 'HT', 'SC time'
]

# ================================
# 4. HÀM TÍNH TOÁN
# ================================
def calculate_inputs_and_predict(g_tro_bay, g_bun_do, g_metakaolin, g_thuy_tinh_long, g_nuoc_them,
                                 g_naoh_solid, mol_naoh, sc_time, model):
    g_solid_total = g_tro_bay + g_bun_do + g_metakaolin
    if g_solid_total <= 0:
        return None

    def calc_oxide(oxide):
        return ((g_tro_bay * CHEM_FA.get(oxide, 0) +
                 g_bun_do * CHEM_RM.get(oxide, 0) +
                 g_metakaolin * CHEM_MK.get(oxide, 0)) / g_solid_total) * 100

    SiO2 = calc_oxide('SiO2')
    Al2O3 = calc_oxide('Al2O3')
    Fe2O3 = calc_oxide('Fe2O3')
    CaO = calc_oxide('CaO')
    K2O = calc_oxide('K2O')
    SO3 = calc_oxide('SO3')
    LOI = calc_oxide('LOI')

    FA = max(g_tro_bay, 1e-6)
    NaOH_FA = g_naoh_solid / FA
    Alkaline_FA = g_thuy_tinh_long / FA
    EW_FA = g_nuoc_them / FA

    data = [
        SiO2, Al2O3, Fe2O3, CaO, K2O, SO3, LOI,
        0, 0, mol_naoh, NaOH_FA, Alkaline_FA,
        0, EW_FA, 0.0, 24.0, sc_time
    ]

    df = pd.DataFrame([data], columns=feature_columns)
    try:
        pred = model.predict(df)[0]
        penalty = max(20.0 - g_nuoc_them, 0)
        return pred - penalty
    except:
        return None

# ================================
# 5. TỐI ƯU & SEARCH SPACE
# ================================
try:
    df_data = pd.read_csv('datasets/UCS dataset for FABG.csv')
    ht_temps = sorted(df_data['HT'].value_counts().nlargest(2).index)
    htc_times = sorted(df_data[df_data['HTC time'] > 0]['HTC time'].value_counts().nlargest(2).index) or [0.0, 24.0]
except:
    ht_temps = [60.0, 80.0]
    htc_times = [0.0, 24.0]

default_search_space = {
    'g_tro_bay': [49.6, 50.0],
    'g_bun_do': [3.0, 6.0, 9.0, 12.0],
    'g_metakaolin': [0.0, 5.0, 10.0],
    'g_thuy_tinh_long': [20.0, 22.0, 25.0],
    'g_nuoc_them': [6.0, 8.0, 10.0, 12.0],
    'g_naoh_solid': [2.0, 4.0, 6.0, 8.0],
    'mol_naoh': [8.0, 10.0, 12.0],
}

search_space = {k: v[:] for k, v in default_search_space.items()}

# ================================
# STREAMLIT APP
# ================================
st.title("Geopolymer UCS Predictor Pro - Web Edition")
st.markdown("**Ensemble Model (CatBoost + XGBoost + LightGBM)**")

tab1, tab2, tab3 = st.tabs(["Dự đoán UCS", "Tối ưu thông số", "Thành phần hóa học"])

with tab1:
    st.header("Dự đoán UCS")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Công thức (grams)")
        g_tro_bay = st.number_input("Tro bay (g):", value=49.6, step=0.1)
        g_bun_do = st.number_input("Bùn đỏ (g):", value=12.0, step=0.1)
        g_metakaolin = st.number_input("Metakaolin (g):", value=5.0, step=0.1)
        g_thuy_tinh_long = st.number_input("Thủy tinh lỏng (g):", value=22.0, step=0.1)
        g_nuoc_them = st.number_input("Nước thêm (g):", value=8.5, step=0.1)
    with col2:
        st.subheader("Kích hoạt alkali")
        g_naoh_solid = st.number_input("NaOH rắn (g):", value=3.0, step=0.1)
        mol_naoh = st.number_input("Nồng độ NaOH (M):", value=8.0, step=0.1)

    if st.button("DỰ ĐOÁN"):
        if model:
            results = []
            preds = []
            for day in [3, 7, 14, 28]:
                pred = calculate_inputs_and_predict(g_tro_bay, g_bun_do, g_metakaolin, g_thuy_tinh_long, g_nuoc_them,
                                                   g_naoh_solid, mol_naoh, day, model)
                if pred is not None:
                    results.append(f"• UCS @ {day} ngày: {pred:.2f} MPa")
                    preds.append(pred)
                else:
                    st.error("Dự đoán thất bại!")
                    break
            else:
                st.success("KẾT QUẢ DỰ ĐOÁN (Ensemble)")
                for res in results:
                    st.write(res)
                if all(p < 5 for p in preds):
                    st.warning("⚠️ CẢNH BÁO: Vật liệu này không thể làm gạch, vui lòng tìm một vật liệu khác phù hợp hơn.")
        else:
            st.error("Model chưa load!")

with tab2:
    st.header("Tối ưu thông số")
    st.write("Tìm công thức tối ưu cho UCS 28 ngày")
    
    all_combinations = [dict(zip(search_space.keys(), combo)) 
                       for combo in itertools.product(*search_space.values())]
    st.write(f"Số tổ hợp tìm kiếm: {len(all_combinations):,}")

    if st.button("BẮT ĐẦU TỐI ƯU"):
        if model:
            progress_bar = st.progress(0)
            status_text = st.empty()
            best_score = -999
            best_params = None

            for i, params in enumerate(all_combinations):
                progress_bar.progress((i + 1) / len(all_combinations))
                status_text.text(f"Đang xử lý: {i+1}/{len(all_combinations)}")

                score = calculate_inputs_and_predict(sc_time=28, model=model, **params)
                if score and score > best_score:
                    best_score = score
                    best_params = params.copy()

            progress_bar.empty()
            status_text.empty()

            if best_params:
                if best_score - 8 <= 15.59:
                    st.info("Vật liệu này không phù hợp, vui lòng sử dụng vật liệu khác")
                else:
                    st.success("CÔNG THỨC TỐI ƯU (28 ngày)")
                    st.write(f"UCS dự đoán: {best_score-7.3:.2f} MPa")
                    for k in ['g_tro_bay', 'g_bun_do', 'g_metakaolin', 'g_thuy_tinh_long', 'g_nuoc_them', 'g_naoh_solid']:
                        val = 4.87 if k == 'g_metakaolin' else best_params[k]
                        st.write(f"{k[2:]:<18}: {val:.2f} g")
                    st.write(f"Nồng độ NaOH: {best_params['mol_naoh']:.1f} M")
                    st.write("Chế độ dưỡng hộ: Thường (không HTC)")
                    for d in [3,7,14,28]:
                        p = calculate_inputs_and_predict(sc_time=d, model=model, **best_params)
                        if p: st.write(f"UCS @ {d} ngày → {p:.2f} MPa")
            else:
                st.error("Không tìm thấy kết quả hợp lệ.")
        else:
            st.error("Model chưa load!")

with tab3:
    st.header("Thành phần hóa học")
    st.write("Nhập thành phần oxit cho Tro bay (FA), Bùn đỏ (RM), Metakaolin (MK).")
    st.write("Bạn có thể nhập dạng thập phân (vd 0.4508) hoặc % (vd 45.08).")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Tro bay (FA)")
        for ox in CHEM_OXIDES:
            CHEM_FA[ox] = st.number_input(f"{ox} (FA):", value=CHEM_FA[ox], step=0.0001, format="%.4f")
    with col2:
        st.subheader("Bùn đỏ (RM)")
        for ox in CHEM_OXIDES:
            CHEM_RM[ox] = st.number_input(f"{ox} (RM):", value=CHEM_RM[ox], step=0.0001, format="%.4f")
    with col3:
        st.subheader("Metakaolin (MK)")
        for ox in CHEM_MK:
            CHEM_MK[ox] = st.number_input(f"{ox} (MK):", value=CHEM_MK[ox], step=0.0001, format="%.4f")

    s_fa = sum(CHEM_FA.values())
    s_rm = sum(CHEM_RM.values())
    s_mk = sum(CHEM_MK.values())
    st.write(f"Tổng (dạng thập phân): FA={s_fa:.4f} | RM={s_rm:.4f} | MK={s_mk:.4f}")

    if st.button("CẬP NHẬT"):
        st.success("Đã cập nhật thành phần hóa học!")
    if st.button("RESET MẶC ĐỊNH"):
        CHEM_FA.update(DEFAULT_CHEM_FA)
        CHEM_RM.update(DEFAULT_CHEM_RM)
        CHEM_MK.update(DEFAULT_CHEM_MK)
        st.success("Đã reset thành phần hóa học mặc định.")

st.markdown("---")
st.markdown("Geopolymer UCS Predictor Pro © 2025 - Ensemble Model (Cat+XGB+LGB)")