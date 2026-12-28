# Simetri grup dan kinematika peluruhan boson Z

Paket rekonstruksi independen untuk revisi artikel. `gambar_artikel/` memuat Gambar 1–5 dari dokumen Word, dengan palet biru, jingga, dan hijau. `keluaran/` memuat data dan grafik hasil regenerasi. Tampilan grafik hasil regenerasi dapat berbeda dari gambar artikel.

## Menjalankan

Gunakan Python 3.12.16, lalu jalankan:

    python -m pip install -r requirements.txt
    python analisis_revisi.py
    python buat_gambar.py

Seed NumPy default_rng (PCG64) adalah 20261211. Simulasi menggunakan 10.000 kejadian untuk setiap skenario 0, 35, dan 70 GeV. Uji grup memakai 1.000 pasangan sudut. Pembulatan dapat berbeda antarplatform.

## Berkas

- simulasi.py: pembangkitan kejadian, observabel, dan uji rotasi.
- analisis_revisi.py: uji grup, pembandingan analitik, dan ringkasan galat.
- buat_gambar.py: regenerasi kelima grafik.
- gambar_artikel/: gambar yang digunakan dalam Word.
- keluaran/kejadian.npz: empat-momentum dan observabel per kejadian.
- keluaran/*.csv: metrik, galat, dan pembandingan analitik.
- keluaran/versi.txt: versi lingkungan saat simulasi dijalankan.

Paket ini adalah rekonstruksi independen. Status rilis GitHub dan DOI Zenodo belum diverifikasi.
