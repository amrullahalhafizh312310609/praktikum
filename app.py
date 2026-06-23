import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Kemacetan Tol Cikampek",
    page_icon="🚗",
    layout="wide"
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .metric-card {
        background: white;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
    }
    .metric-card h2 { color: #1a73e8; margin: 0; font-size: 2rem; }
    .metric-card p { color: #555; margin: 0; font-size: 0.9rem; }
    .stAlert { border-radius: 12px; }
    h1 { color: #1a1a2e; }
    h2, h3 { color: #16213e; }
    .pred-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🚗 Prediksi Tingkat Kemacetan Tol Cikampek")
st.markdown("**Klasifikasi menggunakan Algoritma Decision Tree** | Praktikum Data Mining")
st.divider()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Flag_of_Indonesia.svg/320px-Flag_of_Indonesia.svg.png", width=100)
    st.markdown("## ⚙️ Pengaturan Model")
    max_depth = st.slider("Max Depth", 2, 15, 8)
    min_samples_split = st.slider("Min Samples Split", 5, 50, 20)
    min_samples_leaf = st.slider("Min Samples Leaf", 5, 30, 10)
    test_size = st.slider("Test Size (%)", 10, 40, 20)
    st.divider()
    st.markdown("### ℹ️ Tentang Aplikasi")
    st.info("Aplikasi ini memprediksi tingkat kemacetan di Tol Cikampek menggunakan algoritma Decision Tree berbasis data historis lalu lintas.")

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📂 Upload & Data", "📊 Visualisasi", "🤖 Model & Evaluasi", "🔮 Prediksi"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: Upload & Data
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Upload Dataset (.csv)")
    uploaded = st.file_uploader("Upload file CSV dataset kemacetan", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.session_state['df'] = df
        st.success(f"✅ Dataset berhasil dimuat: **{df.shape[0]:,} baris** × **{df.shape[1]} kolom**")
    elif 'df' not in st.session_state:
        st.info("💡 Silakan upload file CSV. Gunakan dataset **dataset_kemacetan_cikampek.csv** yang disediakan.")
        st.stop()

    df = st.session_state['df']

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card"><h2>{df.shape[0]:,}</h2><p>Total Baris</p></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card"><h2>{df.shape[1]}</h2><p>Total Kolom</p></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card"><h2>{df.isnull().sum().sum()}</h2><p>Missing Values</p></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card"><h2>{df['tingkat_kemacetan'].nunique()}</h2><p>Kelas Target</p></div>""", unsafe_allow_html=True)

    st.markdown("### 👁️ Preview Data")
    st.dataframe(df.head(20), use_container_width=True)
    
    st.markdown("### 📋 Statistik Deskriptif")
    st.dataframe(df.describe(), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: Visualisasi
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if 'df' not in st.session_state:
        st.warning("Upload dataset terlebih dahulu.")
        st.stop()
    df = st.session_state['df']
    
    st.subheader("📊 Analisis Eksplorasi Data (EDA)")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7, 4))
        counts = df['tingkat_kemacetan'].value_counts()
        colors = ['#4CAF50', '#FFC107', '#FF5722', '#9C27B0'][:len(counts)]
        ax.bar(counts.index, counts.values, color=colors, edgecolor='white', linewidth=1.5)
        ax.set_title("Distribusi Tingkat Kemacetan", fontweight='bold', fontsize=13)
        ax.set_xlabel("Tingkat Kemacetan")
        ax.set_ylabel("Jumlah Data")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 20, str(v), ha='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(7, 4))
        hourly = df.groupby('jam')['volume_kendaraan'].mean()
        ax.plot(hourly.index, hourly.values, color='#1a73e8', linewidth=2.5, marker='o', markersize=5)
        ax.fill_between(hourly.index, hourly.values, alpha=0.2, color='#1a73e8')
        ax.set_title("Volume Kendaraan Rata-rata per Jam", fontweight='bold', fontsize=13)
        ax.set_xlabel("Jam")
        ax.set_ylabel("Volume Kendaraan")
        ax.set_xticks(range(0, 24))
        plt.tight_layout()
        st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(7, 4))
        pivot = df.groupby(['jam', 'tingkat_kemacetan']).size().unstack(fill_value=0)
        pivot.plot(kind='area', ax=ax, stacked=True, alpha=0.7, 
                   color=['#4CAF50', '#FF5722', '#9C27B0', '#FFC107'])
        ax.set_title("Pola Kemacetan per Jam", fontweight='bold', fontsize=13)
        ax.set_xlabel("Jam")
        ax.set_ylabel("Jumlah")
        ax.legend(loc='upper right', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)

    with col4:
        fig, ax = plt.subplots(figsize=(7, 4))
        weather_counts = df.groupby(['kondisi_cuaca', 'tingkat_kemacetan']).size().unstack(fill_value=0)
        weather_counts.plot(kind='bar', ax=ax, color=['#4CAF50', '#FF5722', '#9C27B0', '#FFC107'])
        ax.set_title("Kemacetan berdasarkan Kondisi Cuaca", fontweight='bold', fontsize=13)
        ax.set_xlabel("Kondisi Cuaca")
        ax.tick_params(axis='x', rotation=30)
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("### 🔥 Heatmap Korelasi Fitur Numerik")
    fig, ax = plt.subplots(figsize=(10, 5))
    numeric_df = df[['jam','bulan','volume_kendaraan','kecepatan_rata_rata','tingkat_hunian','insiden','is_rush_hour','is_weekend']]
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap='RdYlGn', ax=ax, center=0)
    ax.set_title("Korelasi Antar Fitur Numerik", fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: Model & Evaluasi
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    if 'df' not in st.session_state:
        st.warning("Upload dataset terlebih dahulu.")
        st.stop()
    df = st.session_state['df']

    st.subheader("🤖 Training Model Decision Tree")

    # Encode
    le_cuaca = LabelEncoder()
    le_gate = LabelEncoder()
    le_hari = LabelEncoder()
    df2 = df.copy()
    df2['cuaca_enc'] = le_cuaca.fit_transform(df2['kondisi_cuaca'])
    df2['gate_enc'] = le_gate.fit_transform(df2['gerbang_tol'])
    df2['hari_enc'] = le_hari.fit_transform(df2['hari'])

    features = ['jam','hari_enc','bulan','gate_enc','volume_kendaraan',
                'kecepatan_rata_rata','tingkat_hunian','cuaca_enc',
                'insiden','is_rush_hour','is_weekend']
    X = df2[features]
    y = df2['tingkat_kemacetan']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42, stratify=y)

    with st.spinner("Melatih model..."):
        dt = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, 
                                     min_samples_leaf=min_samples_leaf, random_state=42)
        dt.fit(X_train, y_train)
        y_pred_train = dt.predict(X_train)
        y_pred_test = dt.predict(X_test)
        st.session_state['model'] = dt
        st.session_state['le_cuaca'] = le_cuaca
        st.session_state['le_gate'] = le_gate
        st.session_state['le_hari'] = le_hari
        st.session_state['features'] = features

    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)

    st.success("✅ Model berhasil dilatih!")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card"><h2>{train_acc*100:.1f}%</h2><p>Train Accuracy</p></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card"><h2>{test_acc*100:.1f}%</h2><p>Test Accuracy</p></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card"><h2>{len(X_train):,}</h2><p>Data Train</p></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card"><h2>{len(X_test):,}</h2><p>Data Test</p></div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Confusion Matrix")
        fig, ax = plt.subplots(figsize=(7, 5))
        labels_order = ['Lancar', 'Padat', 'Macet', 'Macet Total']
        labels_order = [l for l in labels_order if l in y_test.unique()]
        cm = confusion_matrix(y_test, y_pred_test, labels=labels_order)
        sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                    xticklabels=labels_order, yticklabels=labels_order)
        ax.set_ylabel('Aktual')
        ax.set_xlabel('Prediksi')
        ax.set_title('Confusion Matrix', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("### Feature Importance")
        fig, ax = plt.subplots(figsize=(7, 5))
        importances = pd.Series(dt.feature_importances_, index=features).sort_values(ascending=True)
        colors = ['#FF5722' if v >= importances.quantile(0.75) else '#1a73e8' for v in importances.values]
        importances.plot(kind='barh', ax=ax, color=colors)
        ax.set_title('Feature Importance', fontweight='bold')
        ax.set_xlabel('Importance Score')
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("### Classification Report")
    report = classification_report(y_test, y_pred_test, output_dict=True)
    report_df = pd.DataFrame(report).T
    st.dataframe(report_df.style.format("{:.3f}").background_gradient(cmap='Blues'), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: Prediksi
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🔮 Prediksi Tingkat Kemacetan")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Latih model terlebih dahulu di tab **Model & Evaluasi**.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        jam = st.slider("🕐 Jam", 0, 23, 8)
        hari_input = st.selectbox("📅 Hari", ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
        bulan = st.slider("📆 Bulan", 1, 12, 6)
        gate_input = st.selectbox("🚦 Gerbang Tol", ['Karawang Barat','Karawang Timur','Dawuan','Cikampek Utama','Cikopo'])
        cuaca_input = st.selectbox("🌤️ Kondisi Cuaca", ['Cerah','Berawan','Hujan Ringan','Hujan Lebat'])

    with col2:
        volume = st.slider("🚗 Volume Kendaraan (per jam)", 100, 4500, 1500)
        kecepatan = st.slider("⚡ Kecepatan Rata-rata (km/h)", 5, 100, 60)
        hunian = st.slider("📊 Tingkat Hunian (%)", 1, 100, 40)
        insiden = st.selectbox("⚠️ Insiden", [0, 1], format_func=lambda x: "Ada Insiden" if x == 1 else "Tidak Ada Insiden")
        is_rush = 1 if (6 <= jam <= 9 or 16 <= jam <= 19) else 0
        is_wknd = 1 if hari_input in ['Saturday','Sunday'] else 0
        st.info(f"Rush Hour: {'✅ Ya' if is_rush else '❌ Tidak'} | Weekend: {'✅ Ya' if is_wknd else '❌ Tidak'}")

    if st.button("🔮 Prediksi Sekarang!", use_container_width=True, type="primary"):
        le_c = st.session_state['le_cuaca']
        le_g = st.session_state['le_gate']
        le_h = st.session_state['le_hari']
        model = st.session_state['model']

        try:
            cuaca_enc = le_c.transform([cuaca_input])[0]
            gate_enc = le_g.transform([gate_input])[0]
            hari_enc = le_h.transform([hari_input])[0]
        except:
            cuaca_enc = 0; gate_enc = 0; hari_enc = 0

        input_data = pd.DataFrame([[jam, hari_enc, bulan, gate_enc, volume, kecepatan, hunian,
                                     cuaca_enc, insiden, is_rush, is_wknd]], 
                                    columns=st.session_state['features'])
        pred = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]

        color_map = {'Lancar':'#4CAF50', 'Padat':'#FFC107', 'Macet':'#FF5722', 'Macet Total':'#9C27B0'}
        emoji_map = {'Lancar':'✅', 'Padat':'⚠️', 'Macet':'🚨', 'Macet Total':'🔴'}
        color = color_map.get(pred, '#1a73e8')
        emoji = emoji_map.get(pred, '🚗')

        st.markdown(f"""
        <div class="pred-box" style="background:{color}20; border: 2px solid {color}; color: {color}">
            {emoji} Prediksi: <strong>{pred}</strong>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Probabilitas per Kelas")
        classes = model.classes_
        prob_df = pd.DataFrame({'Kelas': classes, 'Probabilitas': proba}).sort_values('Probabilitas', ascending=False)
        
        fig, ax = plt.subplots(figsize=(8, 3))
        colors_bar = [color_map.get(c, '#1a73e8') for c in prob_df['Kelas']]
        ax.barh(prob_df['Kelas'], prob_df['Probabilitas'], color=colors_bar)
        ax.set_xlim(0, 1)
        for i, v in enumerate(prob_df['Probabilitas']):
            ax.text(v + 0.01, i, f'{v:.1%}', va='center')
        ax.set_xlabel('Probabilitas')
        ax.set_title('Probabilitas Prediksi per Kelas')
        plt.tight_layout()
        st.pyplot(fig)

if __name__ == "__main__":
    pass
