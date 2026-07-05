import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Konfigurasi Halaman
st.set_page_config(page_title="Klasifikasi BLT Desa Tegalkodo", layout="wide")

# Judul Aplikasi
st.title("📊 Sistem Klasifikasi Kelayakan Penerima BLT")
st.markdown("**Desa Tegalkodo** | Algoritma *Gaussian Naïve Bayes* dengan K-Fold Cross-Validation")
st.markdown("---")

# Session State untuk menyimpan riwayat perbandingan
if 'comparison_list' not in st.session_state:
    st.session_state.comparison_list = []

# Fungsi untuk training dan evaluasi model
def train_and_evaluate(df, n_folds):
    # Pisahkan fitur dan target
    X = df.drop(['nama', 'Status'], axis=1)
    y = df['Status']
    
    # K-Fold Cross Validation
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    fold_results = []
    y_true_all = []
    y_pred_all = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        model = GaussianNB()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        fold_results.append({
            'Fold': fold,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true_all, y_pred_all)
    
    # Training model final untuk probabilitas atribut
    final_model = GaussianNB()
    final_model.fit(X, y)
    
    # Probabilitas atribut (mean dan variance per kelas)
    feature_probs = pd.DataFrame({
        'Mean_Class_1': final_model.theta_[0],
        'Mean_Class_2': final_model.theta_[1],
        'Variance_Class_1': final_model.var_[0],
        'Variance_Class_2': final_model.var_[1]
    }, index=X.columns)
    
    # Prior probabilities
    priors = {
        'P(Layak=1)': final_model.class_prior_[0],
        'P(Tidak Layak=2)': final_model.class_prior_[1]
    }
    
    # Rata-rata metrik
    avg_metrics = {
        'Accuracy': np.mean([r['Accuracy'] for r in fold_results]),
        'Precision': np.mean([r['Precision'] for r in fold_results]),
        'Recall': np.mean([r['Recall'] for r in fold_results]),
        'F1-Score': np.mean([r['F1-Score'] for r in fold_results])
    }
    
    return {
        'fold_results': fold_results,
        'avg_metrics': avg_metrics,
        'confusion_matrix': cm,
        'feature_probs': feature_probs,
        'priors': priors,
        'final_model': final_model,
        'classes': final_model.classes_
    }

# Sidebar untuk upload dataset
st.sidebar.header("📁 Upload Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload file Excel (.xlsx)", 
    type=['xlsx', 'xls'],
    help="File harus memiliki kolom: nama, jenis kelamin, pekerjaan, jumlah tanggungan, status rumah, jenis lantai, jenis dinding, jenis atap, sumber air, pkh/tidak, desil, Status"
)

st.sidebar.header("⚙️ Konfigurasi Model")
n_folds = st.sidebar.radio("Pilih Jumlah Fold:", [5, 10], index=0, horizontal=True)

# Tampilkan riwayat perbandingan di sidebar
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Riwayat Perbandingan")
if st.session_state.comparison_list:
    for i, item in enumerate(st.session_state.comparison_list):
        st.sidebar.write(f"**{i+1}. {item['name']}**")
        st.sidebar.write(f"   {item['n_folds']}-Fold: {item['accuracy']:.4f}")
    if st.sidebar.button("🗑️ Hapus Semua Riwayat"):
        st.session_state.comparison_list = []
        st.rerun()
else:
    st.sidebar.info("Belum ada dataset yang dianalisis")

# Main Content
if uploaded_file is not None:
    try:
        df = pd.read_excel(uploaded_file)
        st.success(f"✅ Dataset **'{uploaded_file.name}'** berhasil dimuat! ({len(df)} baris, {len(df.columns)} kolom)")
        
        # Validasi kolom
        if 'nama' not in df.columns or 'Status' not in df.columns:
            st.error("❌ Format file salah! Pastikan ada kolom **'nama'** dan **'Status'**.")
        else:
            # Preview dataset
            with st.expander("👁️ Preview Dataset", expanded=False):
                st.dataframe(df.head(10), use_container_width=True)
                st.write("**Distribusi Kelas:**")
                st.write(df['Status'].value_counts())
            
            # Tombol untuk menjalankan analisis
            if st.button("🚀 Jalankan Analisis", type="primary", use_container_width=True):
                with st.spinner("⏳ Sedang melakukan training dan evaluasi..."):
                    results = train_and_evaluate(df, n_folds)
                
                # Tampilkan hasil
                st.markdown("---")
                st.header(f"📈 Hasil Evaluasi {n_folds}-Fold Cross-Validation")
                
                # Metrik per fold dan rata-rata
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("Metrik per Fold")
                    df_results = pd.DataFrame(results['fold_results'])
                    st.dataframe(df_results, use_container_width=True)
                
                with col2:
                    st.subheader("Rata-rata Metrik")
                    st.metric("🎯 Accuracy", f"{results['avg_metrics']['Accuracy']:.4f}")
                    st.metric("📊 Precision", f"{results['avg_metrics']['Precision']:.4f}")
                    st.metric("🔍 Recall", f"{results['avg_metrics']['Recall']:.4f}")
                    st.metric("⚖️ F1-Score", f"{results['avg_metrics']['F1-Score']:.4f}")
                
                # Confusion Matrix
                st.markdown("---")
                st.subheader("🎯 Confusion Matrix")
                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(
                    results['confusion_matrix'],
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=['Layak', 'Tidak Layak'],
                    yticklabels=['Layak', 'Tidak Layak'],
                    ax=ax
                )
                plt.xlabel('Prediksi')
                plt.ylabel('Aktual')
                plt.title(f'Confusion Matrix ({n_folds}-Fold CV)')
                st.pyplot(fig)
                
                # Probabilitas Atribut
                st.markdown("---")
                st.subheader("📊 Probabilitas Atribut (Parameter Naïve Bayes)")
                
                tab1, tab2 = st.tabs(["📋 Tabel Parameter", "📈 Visualisasi"])
                
                with tab1:
                    st.write("**Mean (Rata-rata) per Kelas:**")
                    st.dataframe(results['feature_probs'][['Mean_Class_1', 'Mean_Class_2']], use_container_width=True)
                    
                    st.write("**Variance (Variansi) per Kelas:**")
                    st.dataframe(results['feature_probs'][['Variance_Class_1', 'Variance_Class_2']], use_container_width=True)
                    
                    st.write("**Prior Probabilities:**")
                    st.write(results['priors'])
                
                with tab2:
                    st.write("**Perbandingan Mean antar Kelas:**")
                    fig, ax = plt.subplots(figsize=(12, 6))
                    x = np.arange(len(results['feature_probs'].index))
                    width = 0.35
                    
                    bars1 = ax.bar(x - width/2, results['feature_probs']['Mean_Class_1'], width, label='Kelas Layak (1)')
                    bars2 = ax.bar(x + width/2, results['feature_probs']['Mean_Class_2'], width, label='Kelas Tidak Layak (2)')
                    
                    ax.set_xlabel('Atribut')
                    ax.set_ylabel('Mean Value')
                    ax.set_title('Perbandingan Mean Atribut antar Kelas')
                    ax.set_xticks(x)
                    ax.set_xticklabels(results['feature_probs'].index, rotation=45, ha='right')
                    ax.legend()
                    ax.grid(axis='y', alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)
                
                # Feature Ranking
                st.markdown("---")
                st.subheader("🏆 Ranking Importansi Atribut")
                
                feature_importance = results['feature_probs'].copy()
                feature_importance['Selisih_Mean'] = abs(
                    feature_importance['Mean_Class_1'] - feature_importance['Mean_Class_2']
                )
                feature_importance = feature_importance.sort_values('Selisih_Mean', ascending=False)
                
                fig, ax = plt.subplots(figsize=(12, 6))
                sns.barplot(
                    x='Selisih_Mean',
                    y=feature_importance.index,
                    data=feature_importance,
                    palette='viridis',
                    ax=ax
                )
                plt.xlabel('Selisih Mean (Importansi)')
                plt.ylabel('Atribut')
                plt.title('Ranking Importansi Atribut')
                plt.tight_layout()
                st.pyplot(fig)
                
                st.dataframe(feature_importance[['Selisih_Mean']], use_container_width=True)
                
                # Tombol simpan ke riwayat
                if st.button("💾 Simpan ke Riwayat Perbandingan", use_container_width=True):
                    st.session_state.comparison_list.append({
                        'name': uploaded_file.name,
                        'n_folds': n_folds,
                        'accuracy': results['avg_metrics']['Accuracy'],
                        'precision': results['avg_metrics']['Precision'],
                        'recall': results['avg_metrics']['Recall'],
                        'f1': results['avg_metrics']['F1-Score']
                    })
                    st.success("✅ Hasil disimpan ke riwayat perbandingan!")
                    st.rerun()
                
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.write("Pastikan file Excel memiliki format yang benar dengan kolom yang diperlukan.")

else:
    st.info("👈 Silakan upload file dataset Excel di sidebar untuk memulai analisis.")
    
    with st.expander("📋 Contoh Format Dataset"):
        st.write("Dataset harus memiliki kolom berikut:")
        st.code("""
        nama | jenis kelamin | pekerjaan | jumlah tanggungan | status rumah | 
        jenis lantai | jenis dinding | jenis atap | sumber air | pkh/tidak | desil | Status
        """)
        st.write("- **nama**: Nama kepala keluarga (string)")
        st.write("- **Status**: 1 = Layak, 2 = Tidak Layak")
        st.write("- Kolom lainnya: Angka (numeric)")

# Tampilkan perbandingan jika ada
if st.session_state.comparison_list:
    st.markdown("---")
    st.header("📊 Perbandingan Hasil Analisis")
    
    df_comparison = pd.DataFrame(st.session_state.comparison_list)
    st.dataframe(df_comparison, use_container_width=True)
    
    # Visualisasi perbandingan
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].bar(df_comparison['name'], df_comparison['accuracy'], color='skyblue')
    axes[0, 0].set_title('Perbandingan Accuracy')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    axes[0, 1].bar(df_comparison['name'], df_comparison['precision'], color='lightgreen')
    axes[0, 1].set_title('Perbandingan Precision')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    axes[1, 0].bar(df_comparison['name'], df_comparison['recall'], color='salmon')
    axes[1, 0].set_title('Perbandingan Recall')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    axes[1, 1].bar(df_comparison['name'], df_comparison['f1'], color='gold')
    axes[1, 1].set_title('Perbandingan F1-Score')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("**© 2026 - Sistem Klasifikasi BLT Desa Tegalkodo** | Implementasi Algoritma Naïve Bayes")