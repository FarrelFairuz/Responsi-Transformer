# Transformer dari Nol untuk Koreksi Tata Bahasa Otomatis (Grammar Error Correction)

Implementasi arsitektur **Transformer (Encoder-Decoder)** dari nol menggunakan TensorFlow — tanpa memakai layer Transformer siap pakai — untuk task koreksi tata bahasa otomatis pada kalimat Bahasa Inggris.

> Dibuat untuk ujian praktikum (responsi) mata kuliah **Deep Learning**, Program Studi Informatika, Universitas Ahmad Dahlan, semester genap 2025/2026.

## 📌 Apa yang dilakukan model ini

Model menerima kalimat Bahasa Inggris yang salah tata bahasa, lalu menghasilkan versi yang sudah dikoreksi.

```
Input  : She go to school everyday.
Output : she go to school .
```

## 🗂️ Dataset

[JFLEG](https://huggingface.co/datasets/jhu-clsp/jfleg) — dataset benchmark untuk task Grammatical Error Correction, berisi kalimat sumber beserta beberapa referensi koreksi per kalimat.

## 🏗️ Arsitektur

Dibangun mengikuti paper *["Attention Is All You Need"](https://arxiv.org/abs/1706.03762)*, diimplementasikan dari komponen dasar:

- Positional Encoding (sinusoidal)
- Multi-Head Attention
- Position-wise Feed Forward Network
- Encoder Layer & Decoder Layer (residual connection + layer normalization)
- Padding mask, look-ahead mask, dan cross-attention mask

## 🧪 Eksperimen

Lima percobaan dilakukan untuk mengeksplorasi hyperparameter, optimizer, dan ukuran data:

| # | Perubahan utama | Test Accuracy | Catatan |
|---|---|---|---|
| 1 | Baseline (4 layer, d_model 128) | 46.99% | Overfitting ringan |
| 2 | Model diperbesar (6 layer, d_model 256) | 50.86% | Overfitting parah (train acc 99.4%) |
| 3 | + Custom LR warmup/decay schedule | 19.01% | Training collapse akibat bug konfigurasi |
| 4 | Bug diperbaiki + AdamW + weight decay | 19.03% | Stabil, tapi early stopping terlalu dini |
| **5** | **Data training diperluas 4x** (pakai semua referensi koreksi JFLEG) | **80.12%** | Peningkatan terbesar — memvalidasi bahwa ukuran dataset adalah faktor paling menentukan |

**Temuan utama:** menambah kapasitas model, learning rate schedule, atau regularisasi tidak banyak membantu ketika dataset terlalu kecil (1202 kalimat). Memperbesar data training secara efektif (Percobaan 5) memberi lompatan performa jauh lebih besar dibanding perubahan arsitektur maupun hyperparameter apa pun.

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- scikit-learn
- Hugging Face `datasets`
- Pandas, NumPy

## ▶️ Cara Menjalankan

Notebook ini dikembangkan di Google Colab (GPU). Untuk menjalankan:

```bash
pip install numpy pandas tensorflow scikit-learn datasets matplotlib
```

Lalu buka `[nama_file].ipynb` di Jupyter/Colab dan jalankan cell secara berurutan dari atas ke bawah.

## 📄 Struktur

```
├── 2300018157_Responsi_Deep_Learning_2026.ipynb   # notebook utama (kode + eksperimen + analisis)
└── README.md
```

## 📜 Lisensi & Konteks Akademik

Repo ini dibuat sebagai bagian dari tugas ujian praktikum (bukan aplikasi produksi). Dibagikan untuk keperluan dokumentasi portofolio.
