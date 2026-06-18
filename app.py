import streamlit as st
import pickle
import numpy as np

# ============================================================
# Load Model & Encoder
# ============================================================
@st.cache_resource
def load_model():
    with open('rf_flight_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler_flight.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('le_airline.pkl', 'rb') as f:
        le_airline = pickle.load(f)
    with open('le_source.pkl', 'rb') as f:
        le_source = pickle.load(f)
    with open('le_dest.pkl', 'rb') as f:
        le_dest = pickle.load(f)
    with open('le_stops.pkl', 'rb') as f:
        le_stops = pickle.load(f)
    with open('le_class.pkl', 'rb') as f:
        le_class = pickle.load(f)
    with open('le_dep_time.pkl', 'rb') as f:
        le_dep_time = pickle.load(f)
    with open('le_arr_time.pkl', 'rb') as f:
        le_arr_time = pickle.load(f)
    return model, scaler, le_airline, le_source, le_dest, le_stops, le_class, le_dep_time, le_arr_time

model, scaler, le_airline, le_source, le_dest, le_stops, le_class, le_dep_time, le_arr_time = load_model()

# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="Flight Price Prediction",
    page_icon="✈️",
    layout="centered"
)

# ============================================================
# Header
# ============================================================
st.title("✈️ Flight Price Prediction")
st.markdown("Prediksi harga tiket pesawat berdasarkan atribut penerbangan menggunakan **Random Forest Regressor**.")
st.markdown("---")

# Model performance info
col1, col2, col3 = st.columns(3)
col1.metric("Model", "Random Forest")
col2.metric("R² Score", "~0.98")
col3.metric("Dataset", "EaseMyTrip")

st.markdown("---")

# ============================================================
# Input Form
# ============================================================
st.subheader("🔍 Masukkan Detail Penerbangan")

col1, col2 = st.columns(2)

with col1:
    airline = st.selectbox(
        "Maskapai (Airline)",
        options=list(le_airline.classes_)
    )
    source_city = st.selectbox(
        "Kota Asal (Source City)",
        options=list(le_source.classes_)
    )
    destination_city = st.selectbox(
        "Kota Tujuan (Destination City)",
        options=list(le_dest.classes_)
    )
    flight_class = st.selectbox(
        "Kelas Penerbangan",
        options=list(le_class.classes_)
    )

with col2:
    stops = st.selectbox(
        "Jumlah Transit (Stops)",
        options=list(le_stops.classes_)
    )
    departure_time = st.selectbox(
        "Waktu Keberangkatan",
        options=list(le_dep_time.classes_)
    )
    arrival_time = st.selectbox(
        "Waktu Kedatangan",
        options=list(le_arr_time.classes_)
    )
    duration = st.number_input(
        "Durasi Penerbangan (jam)",
        min_value=0.5,
        max_value=50.0,
        value=2.0,
        step=0.5
    )

days_left = st.slider(
    "Hari Sebelum Keberangkatan (Days Left)",
    min_value=1,
    max_value=49,
    value=15
)

st.markdown("---")

# ============================================================
# Predict Button
# ============================================================
if st.button("🔮 Prediksi Harga", use_container_width=True):
    try:
        # Encoding input
        airline_enc     = le_airline.transform([airline])[0]
        source_enc      = le_source.transform([source_city])[0]
        dest_enc        = le_dest.transform([destination_city])[0]
        stops_enc       = le_stops.transform([stops])[0]
        class_enc       = le_class.transform([flight_class])[0]
        dep_time_enc    = le_dep_time.transform([departure_time])[0]
        arr_time_enc    = le_arr_time.transform([arrival_time])[0]
        is_economy      = 1 if flight_class == 'Economy' else 0
        is_direct       = 1 if stops == 'zero' else 0

        # Feature array
        features = np.array([[
            duration, days_left,
            airline_enc, source_enc, dest_enc,
            stops_enc, class_enc,
            dep_time_enc, arr_time_enc,
            is_economy, is_direct
        ]])

        # Scale & predict
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]

        # Tampilkan hasil
        st.success(f"### 💰 Estimasi Harga Tiket: ₹ {prediction:,.0f}")
        st.info(f"Setara dengan sekitar **Rp {prediction * 190:,.0f}** (kurs estimasi ₹1 ≈ Rp 190)")

        # Detail input
        with st.expander("📋 Detail Input yang Digunakan"):
            st.write({
                "Maskapai"          : airline,
                "Kota Asal"         : source_city,
                "Kota Tujuan"       : destination_city,
                "Kelas"             : flight_class,
                "Stops"             : stops,
                "Waktu Berangkat"   : departure_time,
                "Waktu Tiba"        : arrival_time,
                "Durasi (jam)"      : duration,
                "Hari Tersisa"      : days_left,
            })

    except Exception as e:
        st.error(f"Terjadi error: {e}")

# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:gray; font-size:12px;'>"
    "Model: Random Forest Regressor | Dataset: EaseMyTrip Flight Price Prediction (Kaggle) | "
    "Tugas UAS AI & Big Data 2026"
    "</div>",
    unsafe_allow_html=True
)
