# SkillFinder

Sistem rekomendasi tempat magang di bidang IT. Pengguna memilih skill, model memprediksi bidang magang
(Web Development, Mobile Development, Cybersecurity, Data Science, Network Engineering),
lalu tempat magang di bidang itu diurutkan berdasarkan kecocokan skill.

## Struktur
- `dataset/internship_data.csv` : 100 tempat magang (dikumpulkan manual dari Google Sheets)
- `train_model.py` dan `notebooks/SkillFinder_training.ipynb` : pelatihan dan evaluasi (KNN dan Naive Bayes)
- `model/` : model dan encoder hasil pelatihan (joblib)
- `app.py` : aplikasi web Streamlit
- `requirements.txt`

## Cara menjalankan
1. `pip install -r requirements.txt`
2. `python train_model.py` (membuat ulang file di `model/`)
3. `streamlit run app.py`

## Metode
Skill diubah menjadi fitur 0/1 (multi-hot encoding). Data dibagi 80/20, dievaluasi dengan Accuracy,
Confusion Matrix, dan 5-Fold Cross Validation. Model terbaik (berdasarkan CV) dilatih ulang pada semua data.

## Catatan data
Kolom Required_Skills adalah perkiraan tim berdasarkan laporan magang/PKL dan lowongan; Minimum_GPA dan Duration
tidak diketahui ("Unknown"). Jumlah data per bidang tidak seimbang (Web Development paling banyak).
