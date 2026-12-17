# Review Paper dan GitHub: Klasifikasi Intent dan Deteksi Out-of-Scope (OOS) pada Sistem Dialog Customer Support

**Nama:** Ariya Sacca Utama  
**NPM:** 1052600005  
**Mata kuliah:** Implementasi AI – Pertemuan 11

---

## 1. Permasalahan

Dalam implementasi sistem CRM dan layanan pelanggan berbasis *conversational AI* (seperti Salesforce Einstein Bots maupun Agentforce), tantangan terbesar bukan hanya mengenali maksud (*intent*) pertanyaan pelanggan yang sudah terdaftar di sistem, tetapi juga mendeteksi pertanyaan yang berada di luar cakupan (*out-of-scope* / OOS). Sebagian besar model klasifikasi teks konvensional berasumsi bahwa setiap pesan masuk pasti termasuk ke dalam salah satu kategori yang sudah dilatih. Akibatnya, ketika pelanggan menanyakan hal di luar kemampuan bot, sistem tetap memaksakan klasifikasi ke intent yang salah, memberikan jawaban keliru, dan gagal melakukan eskalasi ke agen manusia (*live agent*).

**Jenis data:** teks

## 2. Referensi

| | |
|---|---|
| **Judul paper** | An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction |
| **Penulis & tahun** | Stefan Larson, Anish Mahendran, Joseph J. Peper, Christopher Clarke, Andrew Lee, Parker Hill, Jonathan K. Kummerfeld, Kevin Leach, Michael A. Laurenzano, Lingjia Tang, Jason Mars (2019) |
| **Jurnal / konferensi** | Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP 2019) |
| **DOI / link paper** | https://doi.org/10.18653/v1/D19-1131 (arXiv: https://arxiv.org/abs/1909.02027) |
| **Repositori GitHub** | https://github.com/clinc/oos-eval (Notebook uji coba: https://github.com/shriadke/Intent_Classification_using_CLINC150_Dataset) |

## 3. Metode

Paper ini mengevaluasi pendekatan **Machine Learning** klasik maupun **Deep Learning** untuk dua tugas sekaligus: klasifikasi *in-scope intent* dan deteksi *out-of-scope (OOS)*. Beberapa model yang dibandingkan meliputi **BERT** (Deep Learning berbasis Transformer), **FastText**, **SVM**, **MLP**, serta platform NLU komersial seperti Dialogflow dan Rasa. Untuk deteksi OOS, paper ini menguji pendekatan *thresholding* (jika probabilitas prediksi tertinggi di bawah ambang batas tertentu, maka diklasifikasikan sebagai OOS) dan pelatihan kelas OOS eksplisit. Pada eksperimen notebook pendukung, digunakan ekstraksi fitur **TF-IDF** yang dipadukan dengan empat model ML/NN: **SVM (`SVC`)**, **XGBoost (`XGBClassifier`)**, **Multinomial Naive Bayes**, dan **Multilayer Perceptron (`MLPClassifier`)**.

## 4. Alur Proses

1. **Data:** Dataset **CLINC150** terdiri dari **23.700 kueri teks** hasil *crowdsourcing*, mencakup **22.500 kueri *in-scope*** (150 kelas intent yang tersebar di 10 domain seperti *banking*, *travel*, *work*, *utility*, dll.) dan **1.200 kueri *out-of-scope***. Dataset tersedia dalam beberapa skenario uji: *full*, *small*, *imbalanced*, dan *OOS+*.
2. **Pra-pemrosesan:** Pembersihan teks (*tokenization*, *lemmatization*, penghapusan tanda baca), penyandian label kelas (*Label Encoding*), serta representasi teks menjadi vektor numerik (menggunakan tokenisasi subword pada BERT, atau vektorisasi **TF-IDF** unigram/bigram pada pipeline ML klasik).
3. **Pemodelan:** Melatih classifier untuk memprediksi 150 kelas intent sekaligus menentukan apakah sebuah kueri termasuk *in-scope* atau *out-of-scope* menggunakan skor probabilitas atau kelas OOS khusus.
4. **Evaluasi:** Model diukur menggunakan **in-scope accuracy** dan **OOS recall**. Pada paper utama, **BERT** mencapai akurasi *in-scope* tertinggi (**≥ 96%**), namun *OOS recall* tertinggi masih berkisar di **~66%**, menunjukkan bahwa mendeteksi kueri di luar cakupan jauh lebih sulit dibanding mengklasifikasikan intent yang sudah dikenal.

## 5. Kelebihan

- Mengangkat masalah nyata yang sangat krusial di industri *customer service* dan CRM, yaitu penanganan pertanyaan di luar cakupan (*out-of-scope*).
- Dataset terbuka, berukuran cukup besar (23.700 sampel), bervariasi lintas 10 domain, serta menyediakan skenario *imbalanced* dan *small data* yang mencerminkan kondisi produksi.
- Benchmark membandingkan berbagai pendekatan (dari ML klasik, Deep Learning/BERT, hingga platform NLU industri), sehingga memberi gambaran performa yang objektif.

## 6. Keterbatasan

- Performa deteksi *out-of-scope* (OOS recall maksimal ~66%) masih tergolong rendah untuk langsung dipakai tanpa pengawasan di sistem produksi yang kritis.
- Dataset hanya tersedia dalam **bahasa Inggris** dan sebagian besar berupa kalimat tunggal (*single-turn*), belum mencakup percakapan multi-giliran (*multi-turn dialog*) atau bahasa campuran seperti bahasa Indonesia sehari-hari.
- Kueri hasil *crowdsourcing* cenderung lebih rapi dibanding teks nyata pelanggan di tiket CRM/chat yang sering mengandung *typo*, singkatan, dan konteks produk spesifik.

## 7. Insight

Sebagai seorang *Functional Consultant* di ekosistem **Salesforce**, studi ini memberi pelajaran penting bahwa akurasi tinggi pada intent yang sudah dikenal (*in-scope*) saja tidak cukup untuk membangun chatbot layanan pelanggan atau *case routing* yang andal. Jika bot tidak mampu mengenali kapan sebuah permintaan berada di luar cakupan (*out-of-scope*), pengalaman pelanggan justru akan memburuk karena menerima jawaban yang keliru. Untuk rencana **Mini Project** mendatang, konsep klasifikasi intent + deteksi OOS ini sangat relevan untuk diadaptasi pada skenario *Customer Support Triage / Escalation* di CRM: kueri yang masuk cakupan langsung diarahkan ke alur otomatis, sedangkan kueri OOS atau berkeyakinan rendah (*low confidence*) otomatis dieskalasi ke agen manusia.

## 8. Uji Coba di Google Colab

**Notebook yang dicoba:** [`Intent_classification.ipynb`](https://github.com/shriadke/Intent_Classification_using_CLINC150_Dataset/blob/master/Intent_classification.ipynb) (menggunakan subset 20 intent dari dataset `data_full.json` CLINC150: 2.000 data latih, 400 validasi, dan 600 data uji).

**Kendala & Troubleshooting yang Dilakukan:**
1. `FileNotFoundError: 'data_full.json'` — terjadi karena membuka `.ipynb` langsung dari GitHub tidak ikut mengunduh file dataset. Solusi: menambahkan sel `!git clone https://github.com/shriadke/Intent_Classification_using_CLINC150_Dataset.git` dan `%cd Intent_Classification_using_CLINC150_Dataset` di bagian atas notebook.
2. `AttributeError: 'DataFrame' object has no attribute 'append'` — `DataFrame.append()` sudah dihapus di pandas 2.x. Solusi: mengganti dengan `pd.concat(...)`.
3. `LookupError` pada NLTK — resource tokenisasi/lemmatisasi belum terunduh. Solusi: menambahkan `nltk.download('punkt')`, `nltk.download('punkt_tab')`, `nltk.download('wordnet')`, dan `nltk.download('omw-1.4')`.
4. `AttributeError` pada `tfidf.get_feature_names()` — pada `scikit-learn` versi baru metodenya berubah menjadi `tfidf.get_feature_names_out()`.
5. `ValueError` pada `XGBClassifier` — `xgboost` versi baru mewajibkan label target berupa angka (`0..19`). Solusi: melakukan encoding label dengan `LabelEncoder`.

**Hasil Evaluasi di Google Colab (600 sampel uji, 20 intent):**

| Model | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **SVC (SVM)** | 95,79% | 94,17% | 94,51% | 94,17% |
| **XGBClassifier** | 93,54% | 92,67% | 92,65% | 92,67% |
| **MultinomialNB** | 95,60% | 95,50% | 95,39% | 95,50% |
| **MLPClassifier** | **97,28%** | **97,17%** | **97,14%** | **97,17%** |

![Hasil Uji Coba Notebook CLINC150 di Google Colab](colab_hasil_clinc150.png)

## 9. Sumber

1. Larson, S., Mahendran, A., Peper, J. J., Clarke, C., Lee, A., Hill, P., Kummerfeld, J. K., Leach, K., Laurenzano, M. A., Tang, L., & Mars, J. (2019). An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, 1311–1316. https://doi.org/10.18653/v1/D19-1131
2. Repositori Resmi CLINC150 (`clinc/oos-eval`): https://github.com/clinc/oos-eval
3. Repositori Notebook Uji Coba (`shriadke/Intent_Classification_using_CLINC150_Dataset`): https://github.com/shriadke/Intent_Classification_using_CLINC150_Dataset
