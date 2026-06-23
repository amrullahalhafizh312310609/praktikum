# 🚗 Prediksi Tingkat Kemacetan Tol Cikampek

Aplikasi prediksi tingkat kemacetan menggunakan Decision Tree berbasis data historis lalu lintas Tol Jakarta–Cikampek.

## 🚀 Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📂 Upload Dataset
Upload file `dataset_kemacetan_cikampek.csv` di tab pertama aplikasi.

## 🌳 Algoritma
- **Decision Tree** (CART) dengan Gini Impurity
- Train Accuracy: 99.44% | Test Accuracy: 99.25%
- 4 kelas: Lancar, Padat, Macet, Macet Total

## 📋 Fitur Aplikasi
1. Upload & preview dataset CSV
2. Visualisasi EDA (distribusi, pola temporal, cuaca)
3. Training model dengan hyperparameter adjustable
4. Evaluasi model (confusion matrix, classification report)
5. Prediksi real-time tingkat kemacetan
