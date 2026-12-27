# NPC DSC 2026

Bird Chirp Openset Classification

## Overview

Pak Pisi, seorang rimbawan senior, mendedikasikan hidupnya untuk menjaga kelestarian hutan hujan tropis Indonesia. Hutan tempatnya bertugas merupakan habitat berbagai burung endemik yang keberadaannya menjadi salah satu indikator kesehatan ekosistem.

Setiap hari, sensor suara yang dipasang di berbagai titik menghasilkan ribuan rekaman. Di dalamnya terdapat kicauan burung yang bercampur dengan hujan, serangga, angin, dan suara lingkungan lainnya. Mendengarkan seluruh rekaman secara manual tentu membutuhkan waktu dan tenaga yang sangat besar.

Dalam kompetisi ini, peserta diminta membangun sistem klasifikasi audio yang dapat membantu Pak Pisi mengenali spesies burung berdasarkan rekaman suara pendek.

Tiga spesies tersedia pada data latih:

- Bondol Jawa
- Cendrawasih
- Kutilang

Data uji juga dapat mengandung suara burung dari kelas yang tidak tersedia pada data latih. Rekaman tersebut harus diklasifikasikan sebagai `Unknown`.

### Description

Tujuan kompetisi ini adalah mengembangkan model klasifikasi audio yang mampu:

- Mengenali tiga spesies burung yang tersedia dalam data latih.
- Menangani hujan, angin, serangga, dan gangguan lingkungan lainnya.
- Mendeteksi rekaman dari spesies yang belum pernah dilihat sebagai `Unknown`.
- Menghasilkan prediksi yang konsisten pada kondisi rekaman yang beragam.

Peserta bebas menentukan metode pemrosesan audio, termasuk:

- Silence removal
- Audio augmentation
- Resampling
- Mel-spectrogram atau representasi audio lainnya
- Model machine learning atau deep learning
- Strategi open-set atau novelty detection

Data latih menyediakan kolom `source_group`. Kolom ini menunjukkan kelompok rekaman yang berasal dari sumber asli yang sama.

Data uji tidak menyediakan label maupun informasi kelompok sumber.

## Target Classes

Model harus menghasilkan salah satu dari empat label berikut:
```dart
Bondol Jawa
Cendrawasih
Kutilang
Unknown

```

Kelas `Unknown` tidak memiliki contoh berlabel pada data latih. Peserta perlu merancang strategi untuk menolak sampel yang tidak menyerupai ketiga kelas yang telah dikenal.

### Evaluation

# Evaluation

Submission dievaluasi menggunakan **Macro F1 Score** pada empat kelas:

- `Bondol Jawa`
- `Cendrawasih`
- `Kutilang`
- `Unknown`

Untuk setiap kelas (c), F1 Score dihitung sebagai:



| F1_c =&#xA;\frac{2 \operatorname{Precision}\_c \operatorname{Recall}\_c}&#xA;{\operatorname{Precision}\_c + \operatorname{Recall}\_c} |
| ------------------------------------------------------------------------------------------------------------------------------------- |

Nilai akhir merupakan rata-rata F1 Score dari seluruh kelas:



| \operatorname{MacroF1}&#xA;= \frac{1}{4}\sum\_{c=1}^{4} F1_c |
| ------------------------------------------------------------ |

Macro F1 memberikan bobot yang sama kepada setiap kelas, terlepas dari jumlah sampelnya. Oleh karena itu, model harus bekerja secara seimbang dan tidak hanya berfokus pada kelas dengan jumlah rekaman terbanyak.

Nilai yang lebih tinggi menunjukkan performa yang lebih baik.

## Leaderboard

- **Public leaderboard** dihitung dari sekitar **30%** data uji.
- **Private leaderboard** dihitung dari sekitar **70%** sisanya dan menentukan peringkat akhir.

## Submission

Untuk setiap `file_id` pada data uji, peserta harus memberikan satu label prediksi.

Submission harus memiliki dua kolom:
```dart
file_id,label
02a1b3c4d5e6f7...,Bondol Jawa
14b2c8d9e0f1a2...,Unknown
25c3d9e1f2a4b6...,Kutilang

```

Ketentuan submission:

- `file_id` harus sama dengan yang tersedia pada `sample_submission.csv`.
- Setiap `file_id` harus muncul tepat satu kali.
- Tidak boleh ada `file_id` tambahan atau yang hilang.
- Nilai `label` harus sama persis dengan salah satu label yang diperbolehkan.
- Urutan baris tidak memengaruhi penilaian.
- Nama kolom harus ditulis sebagai `file_id` dan `label`.



## Dataset Description
```nix
train/
├── audio/            
└── metadata.csv      
test/
└── audio/            
sample_submission.csv

```

- `train/metadata.csv`
  - `file_id`: hash SHA-256 yang juga menjadi nama file audio.
  - `audio_path`: lokasi berkas relatif terhadap root dataset, misalnya `train/audio/<file_id>.flac`.
  - `label`: salah satu dari `Bondol Jawa`, `Cendrawasih`, atau `Kutilang`.
  - `source_group`: hash sumber.
- `test/audio/`: rekaman uji tanpa label.
- `sample_submission.csv`: daftar seluruh `file_id` data uji dengan label `NA` sebagai contoh format.

## Competition Rules

# Rules

## Data

- Hanya menggunakan data yang diberikan oleh panitia.
- **Tidak diizinkan** menggunakan data eksternal.

## Batas Submission

- Setiap tim dapat melakukan submission prediksi pada platform Kaggle **maksimal 5 (lima) kali per hari**.

## Notebook & Reprodusibilitas

- Notebook yang dikumpulkan **wajib** menggunakan seed/random state agar hasil dapat direproduksi.
- Apabila terdapat perbedaan signifikan antara skor notebook dan skor Kaggle yang tidak dapat dijelaskan, tim dapat dikenakan **sanksi diskualifikasi**.

## Tools dan Library

- Peserta diperbolehkan menggunakan tools, library, dan framework apa pun.
- Penggunaan **AutoML penuh** atau solusi yang tidak dapat dijelaskan prosesnya akan dikenakan **sanksi diskualifikasi**.

## Gen AI / LLM

- Penggunaan AI sebagai alat bantu diperbolehkan, tetapi seluruh pendekatan dan hasil analisis harus dapat dijelaskan dan dipertanggungjawabkan.
- Peserta **dilarang** menggunakan LLM dan/atau sejenisnya untuk men-generate submission secara langsung.

## Gated Model

- Diperbolehkan menggunakan model dari gated repository, asalkan memberikan access token yang memberikan akses ke model yang digunakan dan tetap valid selama sesi penyisihan sampai pengumuman hasil penilaian.
- Identitas model juga harus dicantumkan dengan jelas.
