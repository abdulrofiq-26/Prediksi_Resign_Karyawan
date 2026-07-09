# 📊 Prediksi Resign Karyawan

## Latar Belakang

Karyawan merupakan aset penting bagi setiap organisasi. Tingginya tingkat *turnover* (attrition) dapat menimbulkan biaya rekrutmen tambahan, hilangnya pengetahuan organisasi, serta menurunnya produktivitas tim.

Proyek ini membangun sebuah **aplikasi web interaktif** menggunakan **Streamlit** untuk memprediksi kemungkinan seorang karyawan mengundurkan diri berdasarkan data historis HR. Metodologi yang digunakan mengikuti kerangka kerja **CRISP-DM** (Cross-Industry Standard Process for Data Mining).

Data yang digunakan berasal dari dataset *IBM HR Employee Attrition* — sebuah dataset publik yang berisi 1.470 record karyawan fiksi beserta 35 atribut HR.

---

## Rumusan Masalah

1. Faktor-faktor apa saja yang paling memengaruhi keputusan resign karyawan?
2. Model klasifikasi mana yang paling akurat (Random Forest vs. Logistic Regression) untuk memprediksi attrition?
3. Bagaimana menyajikan hasil prediksi dalam antarmuka yang mudah dipahami oleh tim HR?

---

## Tujuan

- Melakukan eksplorasi dan preprocessing data HR (EDA).
- Melatih dua model klasifikasi: **Random Forest** dan **Logistic Regression**.
- Menyimpan artefak model (.pkl) untuk inferensi real-time.
- Menyajikan dashboard Streamlit dengan visualisasi data dan simulasi prediksi.

---

## Manfaat

- **Pengambilan keputusan berbasis data** untuk mengurangi turnover.
- **Insight** terhadap faktor signifikan (OverTime, JobSatisfaction, MonthlyIncome, dll.).
- **Alat simulasi** bagi tim HR untuk menguji skenario perubahan atribut karyawan.
- **Hemat biaya** dengan deteksi dini karyawan berisiko sebelum mereka mengundurkan diri.

---

## Spesifikasi Sistem

| Komponen              | Rincian                                                   |
|-----------------------|-----------------------------------------------------------|
| **Bahasa**            | Python 3.10+                                              |
| **Framework UI**      | Streamlit >= 1.28                                         |
| **Model ML**          | Random Forest, Logistic Regression (scikit-learn)         |
| **Preprocessing**     | StandardScaler, One-Hot Encoding                          |
| **Visualisasi**       | seaborn, matplotlib                                       |
| **Serialisasi Model** | joblib                                                    |
| **Dataset**           | WA_Fn-UseC_-HR-Employee-Attrition.csv (IBM HR, 1470 baris)|
| **Artefak Model**     | rf_model.pkl, lr_model.pkl, scaler.pkl, model_columns.pkl |
| **OS yang Diuji**     | Windows 10/11                                             |
| **Lingkungan**        | Virtual environment (venv)                                |

---

## Dataset

**File:** WA_Fn-UseC_-HR-Employee-Attrition.csv

Dataset IBM HR Analytics Employee Attrition & Performance yang tersedia secara publik di [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).

| Atribut Kunci          | Deskripsi                                      |
|------------------------|------------------------------------------------|
| Age                    | Usia karyawan                                  |
| Attrition              | Target label (Yes = resign, No = bertahan)     |
| Department             | Departemen karyawan                            |
| EnvironmentSatisfaction| Kepuasan terhadap lingkungan kerja (1–4)       |
| JobSatisfaction        | Kepuasan terhadap pekerjaan (1–4)              |
| MonthlyIncome          | Pendapatan bulanan (USD)                       |
| OverTime               | Status lembur (Yes/No)                         |
| TotalWorkingYears      | Total tahun pengalaman kerja                   |
| YearsAtCompany         | Lama bekerja di perusahaan saat ini            |
| Gender                 | Jenis kelamin                                  |

---

## Struktur Direktori

`
Prediksi_Resign_Karyawan/
│   app.py                              # Streamlit UI utama
│   model_training.py                   # Script pelatihan model
│   WA_Fn-UseC_-HR-Employee-Attrition.csv  # Dataset sumber
│   requirements.txt                    # Daftar dependensi Python
│   rf_model.pkl                        # Model Random Forest (terlatih)
│   lr_model.pkl                        # Model Logistic Regression (terlatih)
│   scaler.pkl                          # StandardScaler yang sudah di-fit
│   model_columns.pkl                   # Daftar kolom fitur model
│   README.md                           # Dokumentasi proyek ini
└───venv/                               # Virtual environment (opsional)
`

---

## Instalasi

### Prasyarat
- Python 3.10 atau lebih baru sudah terinstal
- pip (biasanya sudah disertakan dengan Python)

### Langkah-langkah

**1. Clone atau salin proyek ke direktori lokal:**
`ash
git clone <url-repositori>
cd Prediksi_Resign_Karyawan
`

**2. (Disarankan) Buat dan aktifkan virtual environment:**
`ash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
`

**3. Instal semua dependensi:**
`ash
pip install --upgrade pip
pip install -r requirements.txt
`

> **Paket yang diinstal:**
> - streamlit — Framework web UI
> - pandas — Manipulasi data
> - scikit-learn — Model ML & preprocessing
> - seaborn — Visualisasi statistik
> - matplotlib — Rendering plot
> - joblib — Serialisasi model (.pkl)

**4. Pastikan semua file berikut ada di folder proyek:**
- WA_Fn-UseC_-HR-Employee-Attrition.csv
- f_model.pkl
- lr_model.pkl
- scaler.pkl
- model_columns.pkl

> Jika file .pkl belum ada, jalankan terlebih dahulu script pelatihan:
> `ash
> python model_training.py
> `

**5. (Opsional) Verifikasi instalasi:**
`ash
python -c "import streamlit, pandas, sklearn, seaborn, joblib; print('Semua dependensi berhasil diinstal!')"
`

---

## Cara Menjalankan Aplikasi

`ash
streamlit run app.py
`

Aplikasi akan terbuka otomatis di browser pada alamat:
`
http://localhost:8501
`

### Cara Menggunakan Aplikasi

1. **Pilih algoritma** di sidebar kiri (Random Forest atau Logistic Regression).
2. Buka tab **🚀 Simulasi Prediksi**:
   - Isi atribut karyawan (usia, pendapatan, kepuasan kerja, dll.)
   - Klik tombol **"Analisis Status Karyawan Sekarang"**
   - Lihat hasil prediksi dan probabilitas resign.
3. Buka tab **📊 Analisis Data (EDA)**:
   - Lihat distribusi data karyawan
   - Bandingkan pola resign berdasarkan gender dan departemen.

---

## Alur Pelatihan Model

Dijalankan melalui model_training.py:

1. **Memuat data** dari CSV.
2. **Preprocessing**: encoding kategori, seleksi fitur, normalisasi dengan StandardScaler.
3. **Split data**: train/test (biasanya 80:20).
4. **Melatih model**: Random Forest & Logistic Regression.
5. **Menyimpan artefak**: model, scaler, dan daftar kolom ke file .pkl.

---

## Catatan Tambahan

- Aplikasi ini dirancang untuk tujuan **demonstrasi / edukasi**. Akurasi model bergantung pada kualitas dan kuantitas data pelatihan.
- **FutureWarnings** dari seaborn telah diperbaiki pada versi ini dengan menambahkan argumen hue dan legend=False pada pemanggilan countplot.
- Untuk deployment produksi, pertimbangkan untuk menggunakan streamlit cloud, Docker, atau platform cloud seperti AWS/GCP.

---

## Lisensi

Proyek ini ditujukan untuk keperluan edukasi dan demonstrasi.  
Dataset IBM HR Attrition adalah milik IBM dan didistribusikan untuk keperluan analitis publik.
