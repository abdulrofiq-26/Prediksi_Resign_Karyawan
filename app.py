import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Konfigurasi Halaman 
st.set_page_config(page_title="Prediksi Resign Karyawan", page_icon="🔮", layout="wide")

# Custom CSS dengan Palet Warna Modern yang Lembut (Soft & Muted)
st.markdown("""
    <style>
    /* Latar belakang aplikasi yang sangat lembut (Soft Light Blue-Gray) */
    .stApp { background-color: #F8FAFC; }
    
    /* Typography */
    .big-font { font-size: 45px !important; font-weight: 800; color: #334155; text-align: center; margin-bottom: 5px; }
    .sub-font { font-size: 22px !important; color: #64748B; text-align: center; margin-top: 0px; margin-bottom: 40px; }
    
    /* Desain Tombol yang Elegan (Soft Indigo) */
    div.stButton > button {
        background-color: #6366F1; color: white; font-size: 24px !important; font-weight: bold;
        padding: 12px 30px; border-radius: 10px; width: 100%; border: none; 
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); transition: 0.3s;
    }
    div.stButton > button:hover { background-color: #4F46E5; transform: translateY(-2px); box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); }
    
    /* Pengaturan Tab agar lebih berwarna saat dipilih */
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 20px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Header Aplikasi
st.markdown("<p class='big-font'>🔮 Dashboard Analitik: HR Attrition</p>", unsafe_allow_html=True)
st.markdown("<p class='sub-font'>Analisis Prediktif menggunakan Metodologi CRISP-DM</p>", unsafe_allow_html=True)

# 3. Load Artifacts & Data Mentah
@st.cache_resource
def load_artifacts():
    rf = joblib.load('rf_model.pkl')
    lr = joblib.load('lr_model.pkl')
    scaler = joblib.load('scaler.pkl')
    cols = joblib.load('model_columns.pkl')
    return rf, lr, scaler, cols

@st.cache_data
def load_raw_data():
    return pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

rf_model, lr_model, scaler, model_columns = load_artifacts()
df_raw = load_raw_data()

# Sidebar dengan warna yang kalem
st.sidebar.markdown("### ⚙️ Konfigurasi AI")
algoritma = st.sidebar.selectbox("Pilih Algoritma Model:", ("Random Forest", "Logistic Regression"))
st.sidebar.markdown("---")
st.sidebar.info("Gunakan data di panel utama untuk melakukan simulasi prediksi status karyawan.")

# ==========================================
# MEMBUAT TABS UNTUK PREDIKSI & VISUALISASI
# ==========================================
tab1, tab2 = st.tabs(["🚀 Simulasi Prediksi", "📊 Analisis Data (EDA)"])

# ------------------------------------------
# TAB 1: PREDIKSI
# ------------------------------------------
with tab1:
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("#### 🧑‍💼 Profil & Kompensasi")
        age = st.slider("Umur Karyawan (Tahun)", min_value=18, max_value=65, value=30)
        monthly_income = st.number_input("Pendapatan Bulanan (USD)", min_value=1000, value=5000, step=500)
        overtime = st.radio("Sering Melakukan Lembur?", ["Yes", "No"], horizontal=True)

    with col2:
        st.markdown("#### 🏢 Pengalaman & Kepuasan")
        total_working_years = st.slider("Total Pengalaman Bekerja (Tahun)", min_value=0, max_value=40, value=5)
        years_at_company = st.slider("Lama Bekerja di Perusahaan Ini (Tahun)", min_value=0, max_value=40, value=3)
        
        options_kepuasan = [1, 2, 3, 4]
        format_kepuasan = lambda x: ["1 - Sangat Rendah", "2 - Rendah", "3 - Tinggi", "4 - Sangat Tinggi"][x-1]
        
        job_satisfaction = st.select_slider("Tingkat Kepuasan Kerja", options=options_kepuasan, value=3, format_func=format_kepuasan)
        environment_satisfaction = st.select_slider("Kepuasan Lingkungan", options=options_kepuasan, value=3, format_func=format_kepuasan)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("Analisis Status Karyawan Sekarang"):
        input_data = pd.DataFrame(columns=model_columns)
        input_data.loc[0] = 0 
        
        input_data['Age'] = age
        input_data['MonthlyIncome'] = monthly_income
        input_data['TotalWorkingYears'] = total_working_years
        input_data['YearsAtCompany'] = years_at_company
        input_data['JobSatisfaction'] = job_satisfaction
        input_data['EnvironmentSatisfaction'] = environment_satisfaction
        
        if overtime == "Yes" and 'OverTime_Yes' in input_data.columns:
            input_data['OverTime_Yes'] = 1

        input_scaled = scaler.transform(input_data)
        
        if algoritma == "Random Forest":
            prediction = rf_model.predict(input_scaled)
            prob = rf_model.predict_proba(input_scaled)[0][1]
        else:
            prediction = lr_model.predict(input_scaled)
            prob = lr_model.predict_proba(input_scaled)[0][1]
            
        st.markdown("---")
        
        # Tampilan Hasil: Warna lembut namun hidup, font besar dan jelas
        if prediction[0] == 1:
            st.markdown(f"""
                <div style='background: linear-gradient(135deg, #F87171 0%, #DC2626 100%); 
                            padding: 35px; border-radius: 12px; text-align: center; 
                            box-shadow: 0 10px 15px -3px rgba(220, 38, 38, 0.3);'>
                    <h1 style='color: white; font-size: 48px; margin: 0; letter-spacing: 1px;'>⚠️ BERISIKO RESIGN</h1>
                    <p style='color: #FEE2E2; font-size: 24px; margin-top: 15px;'>Tingkat Probabilitas: <b>{prob*100:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div style='background: linear-gradient(135deg, #34D399 0%, #059669 100%); 
                            padding: 35px; border-radius: 12px; text-align: center; 
                            box-shadow: 0 10px 15px -3px rgba(5, 150, 105, 0.3);'>
                    <h1 style='color: white; font-size: 48px; margin: 0; letter-spacing: 1px;'>✅ CENDERUNG BERTAHAN</h1>
                    <p style='color: #D1FAE5; font-size: 24px; margin-top: 15px;'>Tingkat Probabilitas: <b>{prob*100:.1f}%</b></p>
                </div>
                """, unsafe_allow_html=True)

# ------------------------------------------
# TAB 2: VISUALISASI DATA
# ------------------------------------------
with tab2:
    st.markdown("#### 📊 Pola Data Historis Karyawan")
    st.markdown("<p style='font-size:18px; color:#64748B;'>Visualisasi ini menggunakan palet warna yang sejuk untuk mempermudah pemahaman data.</p>", unsafe_allow_html=True)
    
    # Palet warna seragam untuk grafik (Soft Emerald & Soft Red)
    chart_colors = ['#34D399', '#F87171']
    
    col_viz1, col_viz2 = st.columns(2)
    
    with col_viz1:
        st.markdown("<p style='font-size:20px; font-weight:bold; color:#334155;'>Distribusi Kasus Resign (Target)</p>", unsafe_allow_html=True)
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        # Set background transparan agar menyatu dengan background aplikasi
        fig1.patch.set_alpha(0.0)
        ax1.patch.set_alpha(0.0)
        sns.countplot(x='Attrition', hue='Attrition', data=df_raw, palette=chart_colors, ax=ax1, edgecolor='none', legend=False)
        ax1.set_xlabel("Status", fontsize=12)
        ax1.set_ylabel("Jumlah", fontsize=12)
        for p in ax1.patches:
            ax1.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='baseline', fontsize=12, color='#334155', xytext=(0, 5), textcoords='offset points')
        st.pyplot(fig1)

    with col_viz2:
        st.markdown("<p style='font-size:20px; font-weight:bold; color:#334155;'>Komposisi Karyawan (Gender)</p>", unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_alpha(0.0)
        gender_counts = df_raw['Gender'].value_counts()
        # Menggunakan warna soft indigo dan soft rose untuk gender
        ax2.pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%', startangle=90, colors=['#818CF8', '#FB7185'], explode=(0.05, 0), textprops={'fontsize': 12, 'color': '#334155'})
        ax2.axis('equal') 
        st.pyplot(fig2)
        
    st.markdown("---")
    
    st.markdown("<p style='font-size:20px; font-weight:bold; color:#334155; text-align:center;'>Tingkat Resign berdasarkan Departemen</p>", unsafe_allow_html=True)
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    fig3.patch.set_alpha(0.0)
    ax3.patch.set_alpha(0.0)
    sns.countplot(x='Department', hue='Attrition', data=df_raw, palette=chart_colors, ax=ax3)
    ax3.set_xlabel("Departemen", fontsize=12)
    ax3.set_ylabel("Jumlah Karyawan", fontsize=12)
    st.pyplot(fig3)