# 📸 Robust Image Steganography & Watermarking with Haar DWT and Deep Learning

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Jupyter Notebook](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)](https://www.python.org/)

Repositori ini berisi implementasi sistem **Penyisipan Watermark & Steganografi Gambar yang Tangguh (Robust)** menggunakan kombinasi **Discrete Wavelet Transform (Haar DWT)** dan **Deep Learning (Convolutional Neural Networks)** berbasis **PyTorch**. 

Sistem ini menyisipkan pesan biner terenkode (Error Correction Code - ECC) secara implisit ke dalam koefisien frekuensi tinggi gambar (koefisien *Horizontal* (HL) dan *Vertical* (LH) dari transformasi Haar Wavelet) tanpa merusak kualitas visual gambar asli (*imperceptible*), serta mampu mengekstrak kembali pesan tersebut secara akurat meski gambar mengalami gangguan/distorsi.

---

## 🚀 Fitur Utama

- **Haar Discrete Wavelet Transform (DWT) murni dalam Tensor PyTorch**: Transformasi Haar DWT dan Inverse DWT diimplementasikan secara optimal langsung menggunakan operasi tensor PyTorch berkecepatan tinggi tanpa menggunakan library eksternal yang lambat.
- **Arsitektur Model Encoder-Decoder**:
  - **Encoder**: Menggabungkan koefisien LH dan HL dengan representasi pesan terenkripsi, kemudian memprediksi residu delta ($\Delta_{LH}, \Delta_{HL}$) untuk memodifikasi koefisien tanpa merusak komponen frekuensi rendah (LL) yang sensitif.
  - **Decoder**: Membaca koefisien yang termodifikasi untuk memprediksi kembali bit-bit pesan awal secara presisi.
- **Robustness against Attacks (Ketahanan terhadap Gangguan)**: Model dilatih menggunakan teknik *data augmentation/attacks* secara bertahap (*staged attacks*), termasuk:
  - *Additive White Gaussian Noise (AWGN)*
  - *Gaussian/Average Blurring*
  - *Resizing / Downsampling & Upsampling*
- **Error Correction Code (ECC)**: Penerapan replikasi bit pesan sebanyak $3\times$ dengan teknik *Majority Voting* saat dekoding untuk meminimalkan *Bit Error Rate (BER)*.
- **Perceptual Loss (VGG-16)**: Menggunakan fitur VGG-16 yang dibekukan untuk mengukur tingkat kemiripan tekstur visual antara gambar asli dan gambar yang disisipi watermark agar perbedaan tidak terdeteksi oleh mata manusia.

---

## 📂 Struktur Repositori

```bash
📂 mypigueh/another
├── 📂 clean_env/          # Virtual Environment Python (ter-ignore)
├── 📂 logs/               # Log proses training/evaluasi (ter-ignore)
├── 📂 mirflickr/          # Dataset gambar MIRFLICKR (ter-ignore)
├── 📂 results/            # Model checkpoint (.pth) dan visualisasi (ter-ignore)
├── 📂 testing/            # Modul pengujian model
│   ├── 📂 results/        # Folder penampung model terbaik khusus pengujian
│   ├── 📄 model.py        # Definisi arsitektur Encoder, Decoder, Dataset, DWT & IDWT
│   ├── 📄 test.ipynb      # Notebook interaktif untuk demo penyisipan & ekstraksi pesan
│   └── 📄 msg.npy         # Array numpy penyimpan data pesan biner yang dikirim (ter-ignore)
├── 📄 .gitignore          # Konfigurasi pengabaian file Git
├── 📄 main.ipynb          # Pipeline utama: Inisialisasi, Training, Attacks, & Evaluasi
└── 📄 README.md           # Dokumentasi proyek (File Ini)
```

---

## 🛠️ Persiapan Environment

Gunakan virtual environment Python (direkomendasikan versi `3.10` atau `3.12`) untuk menginstal dependensi:

1. **Aktifkan Virtual Environment:**
   * **Windows (PowerShell):**
     ```powershell
     .\clean_env\Scripts\Activate.ps1
     ```
   * **Linux/MacOS:**
     ```bash
     source clean_env/bin/activate
     ```

2. **Instalasi Pustaka yang Diperlukan:**
   ```bash
   pip install torch torchvision numpy Pillow matplotlib PyWavelets
   ```

---

## 🏋️ Alur Kerja Proyek

### 1. Pelatihan Model (`main.ipynb`)
Pelatihan model dilakukan melalui notebook `main.ipynb` dengan tahapan berikut:
- **Dataset**: Menggunakan koleksi gambar berkualitas tinggi dari dataset `mirflickr`.
- **Dimensi Gambar**: Resolusi masukan dipaksa berukuran $256 \times 256$ piksel.
- **Pesan Rahasia**: Menggunakan pesan acak sepanjang $32\text{ bit}$ yang diperluas menjadi $96\text{ bit}$ menggunakan ECC ($3\times$ repeat).
- **Proses Training**:
  - Encoder memodifikasi koefisien DWT (LH & HL) dengan bantuan bobot $\alpha$ (kontrol kekuatan watermark).
  - Melakukan Inverse DWT untuk menghasilkan gambar *Watermarked*.
  - Melakukan simulasi gangguan (*attacks*) secara acak pada gambar tersebut.
  - Decoder mencoba merekonstruksi pesan biner dari gambar terdistorsi.
  - Kombinasi fungsi rugi (*loss functions*) meliputi: **Reconstruction Loss** (MSE), **Perceptual Loss** (VGG-16), dan **Message Classification Loss** (BCEWithLogitsLoss).
  - Bobot model terbaik disimpan secara berkala ke folder `results/`.

### 2. Pengujian & Demo (`testing/`)
Anda dapat melakukan demonstrasi mandiri dengan menyisipkan pesan buatan sendiri menggunakan modul di dalam folder `testing/`:

#### A. Menyisipkan Watermark (`watermark_image`)
Gunakan notebook `testing/test.ipynb` untuk menyisipkan pesan kustom ke sebuah gambar (misalnya `us1.png`). 
Secara mendasar, alur penyisipan adalah sebagai berikut:
```python
import torch
from model import Encoder, dwt_batch, idwt_batch, ecc_encode

# 1. Load model Encoder yang telah dilatih
encoder = Encoder(msg_len_ecc=96).to(DEVICE)
encoder.load_state_dict(torch.load("results/encoder_best.pth", map_location=DEVICE))
encoder.eval()

# 2. Persiapkan gambar dan pesan biner (32-bit)
img_tensor = load_image("us1.png")
msg = torch.tensor([[1,0,1,0, ...]], dtype=torch.float32).to(DEVICE)
msg_enc = ecc_encode(msg) # Perluas ke 96-bit dengan ECC

# 3. Ekstraksi DWT dari gambar
LL, LH, HL, HH = dwt_batch(img_tensor)

# 4. Modifikasi koefisien menggunakan Encoder
alpha = 0.5
delta_LH, delta_HL = encoder(LH, HL, msg_enc)
LH_mod = LH + alpha * delta_LH
HL_mod = HL + alpha * delta_HL

# 5. Rekonstruksi gambar termodifikasi
watermarked = idwt_batch(LL, LH_mod, HL_mod, HH)
watermarked = torch.clamp(watermarked, 0, 1)
```

#### B. Membaca/Mendekode Watermark (`decode_watermark`)
Lakukan pembacaan dari gambar ber-watermark (misalnya `output.png`):
```python
from model import Decoder, dwt_batch, ecc_decode

# 1. Load model Decoder
decoder = Decoder(msg_len=96).to(DEVICE)
decoder.load_state_dict(torch.load("results/decoder_best.pth", map_location=DEVICE))
decoder.eval()

# 2. Lakukan dekomposisi DWT pada gambar target
LL, LH, HL, HH = dwt_batch(watermarked_img_tensor)

# 3. Prediksi pesan biner rahasia
pred_ecc = decoder(LH, HL)
pred_bits = ecc_decode(pred_ecc) # Dekode menggunakan majority voting
```

Hasil akhir akan menampilkan tingkat **Akurasi Bit (Bit Accuracy)** antara pesan asli (*ground truth*) dan pesan hasil rekonstruksi.

---

## 📊 Hasil Evaluasi Model

Melalui pengujian bertahap dengan model terbaik (`encoder_best.pth` & `decoder_best.pth`):
- **Visual Fidelity**: Kualitas gambar *watermarked* sangat tinggi, dibuktikan dengan nilai **PSNR > 38 dB** dan visualisasi yang bebas dari artifak tajam.
- **Robustness**: Mampu mencapai tingkat **Bit Accuracy > 80%** di bawah gangguan kompresi, resizing, dan derau Gaussian acak.

---

## ⚖️ Lisensi & Disclaimer

Proyek ini dibuat untuk tujuan penelitian dan akademis di bidang keamanan multimedia, steganografi digital, serta rekayasa model pembelajaran mendalam. Segala penyalahgunaan modul ini di luar batas hukum yang berlaku bukan merupakan tanggung jawab pembuat repositori.
