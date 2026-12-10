# Hệ Thống Tự Động Phát Hiện Bình Luận Độc Hại Đa Nhãn (Multi-Label Toxic Comment Detection) Trên Mạng Xã Hội Tiếng Việt

> **Đồ án môn học / Nghiên cứu NLP (Nhóm 2 sinh viên)**  
> **Mô hình cốt lõi:** PhoBERT (`vinai/phobert-base-v2`) & ViDeBERTa (`Fsoft-AIC/videberta-base`) kết hợp **Ensemble Soft Voting**  
> **Hàm mất mát tối ưu:** Binary Focal Loss ($\gamma = 2.0$) kết hợp `pos_weight` xử lý mất cân bằng lớp  
> **Ứng dụng giao diện:** Web Demo v2 tương tác thời gian thực bằng Streamlit, Explainable AI (Highlight từ ngữ vi phạm) & Biểu đồ thống kê CSV  
> **Kho lưu trữ trọng số (Checkpoints & Outputs nặng):** [Google Drive — DoAnCuoiKy-NLP](https://drive.google.com/drive/folders/15XB9usjmQof-QdL-pLXWNM566bHRUzyE?usp=sharing)

---

## 🗂️ Cấu Trúc Thư Mục Dự Án (Project Structure)

```text
vietnamese-toxic-comment-detection/
├── app/
│   ├── app.py                         # Web Demo v2 (Streamlit: 3 chế độ suy luận + XAI + biểu đồ CSV)
│   └── highlight.py                   # Module Explainable AI tô màu từ khóa độc hại / nhạy cảm
├── assets/                            # Toàn bộ biểu đồ benchmark, confusion matrix & file error analysis
│   ├── final_model_comparison.png
│   ├── model_comparison_chart.png
│   ├── phobert_confusion_matrices.png
│   ├── videberta_confusion_matrices.png
│   ├── ml_threshold_tuning.png
│   ├── bilstm_loss_comparison.png
│   └── videberta_error_analysis.csv
├── configs/                           # Trọng số lớp & ngưỡng tối ưu (Threshold Tuning) cho từng mô hình
│   ├── class_weights.json
│   ├── optimal_thresholds.json        # Baseline ML (LogReg / LinearSVC)
│   ├── phobert_thresholds.json        # PhoBERT-base-v2 (0.60 / 0.70 / 0.50 / 0.30)
│   ├── videberta_v2_thresholds.json   # ViDeBERTa-base v2
│   └── ensemble_config.json           # Ensemble Soft Voting (0.55 / 0.45; ngưỡng 0.40 / 0.40 / 0.50 / 0.55)
├── data/
│   ├── dictionaries/                  # Từ điển teencode.json (220+ từ) & emoji.json tiếng Việt
│   └── processed/                     # train.csv (31,980), val.csv (3,998), test.csv (3,998)
├── notebooks/                         # 6 Notebook thực nghiệm theo đúng lộ trình dự án
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_baseline_ml.ipynb
│   ├── 03_baseline_bilstm.ipynb
│   ├── 04_finetune_phobert.ipynb
│   ├── 05_finetune_videberta.ipynb
│   └── 06_ensemble_and_error_analysis.ipynb
├── project-docs/                      # Hệ thống tài liệu kỹ thuật, thiết kế & phân công
├── src/                               # Mã nguồn lõi tái sử dụng (preprocessing, models, loss, metrics, predictors)
│   ├── preprocessing.py               # Chuẩn hóa Unicode NFC, regex, teencode, emoji, tách từ
│   ├── split_data.py                  # Stratified Split 80/10/10 & build_merged_dataset.py
│   ├── metrics.py                     # Multi-label metrics, Threshold Tuning & vẽ biểu đồ đánh giá
│   ├── loss.py                        # BinaryFocalLoss (gamma=2.0) & Weighted BCE
│   ├── baseline_ml.py                 # TF-IDF + Logistic Regression / LinearSVC
│   ├── models.py & train_bilstm.py    # BiLSTM 2 tầng + Self-Attention
│   ├── transformer_dataset.py         # PyTorch Dataset cho PhoBERT & ViDeBERTa
│   ├── transformer_model.py           # Kiến trúc phân loại đa nhãn trên backbone Transformer
│   ├── predict_phobert.py             # Bộ suy luận PhoBERT-base-v2 (đơn lẻ & hàng loạt)
│   ├── predict_videberta.py           # Bộ suy luận ViDeBERTa-base v2 (đơn lẻ & hàng loạt)
│   ├── predict_ensemble.py            # Bộ suy luận Ensemble Soft Voting (PhoBERT + ViDeBERTa v2)
│   └── colab_storage.py               # Tự động đồng bộ dữ liệu & checkpoint với Google Drive trên Colab
├── checkpoints/                       # (Gitignored — tải từ Google Drive) phobert_best.pt, videberta_v2_best.pt,...
├── outputs/                           # (Gitignored — tải từ Google Drive) y_probs_*_val.npy, y_probs_*_test.npy
└── requirements.txt
```

---

## 📚 Hệ Thống Tài Liệu Kỹ Thuật (Documentation)

Toàn bộ hệ thống tài liệu kiến trúc, đặc tả yêu cầu, hướng dẫn kỹ thuật và phân công công việc đã được xây dựng hoàn chỉnh tại thư mục [`project-docs/`](project-docs/README.md).

### Các phân hệ tài liệu chính:
1. **[01. Tổng quan dự án](project-docs/01-tong-quan-du-an/tong-quan.md)**
   * [Tổng quan đề tài & Mục tiêu](project-docs/01-tong-quan-du-an/tong-quan.md)
   * [Vấn đề đặc thù tiếng Việt & Giải pháp](project-docs/01-tong-quan-du-an/van-de-va-giai-phap.md)
2. **[02. Yêu cầu & Phạm vi](project-docs/02-yeu-cau-va-pham-vi/yeu-cau-he-thong.md)**
   * [Đặc tả yêu cầu hệ thống (Chức năng & Phi chức năng)](project-docs/02-yeu-cau-va-pham-vi/yeu-cau-he-thong.md)
   * [Phạm vi nâng cấp 6 tuần (NLP Level-Up)](project-docs/02-yeu-cau-va-pham-vi/pham-vi-va-nang-cap.md)
3. **[03. Kiến trúc & Thiết kế](project-docs/03-kien-truc-va-thiet-ke/kien-truc-tong-the.md)**
   * [Kiến trúc tổng thể toàn tuyến (End-to-End Pipeline)](project-docs/03-kien-truc-va-thiet-ke/kien-truc-tong-the.md)
   * [Thiết kế module tiền xử lý văn bản](project-docs/03-kien-truc-va-thiet-ke/pipeline-tien-xu-ly.md)
   * [Thiết kế dữ liệu đa nhãn 4 classes (ViHSD mapping)](project-docs/03-kien-truc-va-thiet-ke/thiet-ke-du-lieu-multi-label.md)
   * [Thiết kế mô hình Transformer, Ensemble & Focal Loss](project-docs/03-kien-truc-va-thiet-ke/thiet-ke-mo-hinh-va-loss.md)
4. **[04. Kế hoạch & Phân công](project-docs/04-ke-hoach-va-phan-cong/lo-trinh-6-tuan.md)**
   * [Lộ trình hành động chi tiết 6 tuần](project-docs/04-ke-hoach-va-phan-cong/lo-trinh-6-tuan.md)
   * [Bảng phân chia công việc 50-50 Tuần 1 (SV1 & SV2)](project-docs/04-ke-hoach-va-phan-cong/phan-cong-tuan-1.md)
   * [Bảng phân chia công việc 50-50 Tuần 2 & Benchmark](project-docs/04-ke-hoach-va-phan-cong/phan-cong-tuan-2.md)
   * [Kế hoạch và Báo cáo tuần 2 (DoAnNLP-Tuan2.md)](DoAnNLP-Tuan2.md)
   * [Quy trình Git workflow & Chiến lược sao lưu Google Drive](project-docs/04-ke-hoach-va-phan-cong/quy-trinh-git-va-backup.md)
5. **[05. Hướng dẫn kỹ thuật](project-docs/05-huong-dan-ky-thuat/cai-dat-moi-truong.md)**
   * [Hướng dẫn cài đặt môi trường virtualenv & requirements.txt](project-docs/05-huong-dan-ky-thuat/cai-dat-moi-truong.md)
   * [Cẩm nang xử lý sự cố (Lỗi 403 Hugging Face, UTF-8 Mojibake)](project-docs/05-huong-dan-ky-thuat/xu-ly-su-co-thuong-gap.md)
   * [Hướng dẫn phát triển Web Demo Streamlit & XAI](project-docs/05-huong-dan-ky-thuat/huong-dan-web-demo-xai.md)
6. **[06. Theo dõi & Đánh giá](project-docs/06-theo-doi-va-danh-gia/quyet-dinh-quan-trong.md)**
   * [Nhật ký các quyết định kiến trúc then chốt (ADR)](project-docs/06-theo-doi-va-danh-gia/quyet-dinh-quan-trong.md)
   * [Danh sách vấn đề tồn đọng & TODO cần xác minh](project-docs/06-theo-doi-va-danh-gia/van-de-ton-dong-va-todo.md)

---

## 📊 Tiến Độ Triển Khai (Progress Tracker)

### Tuần 1: Khảo sát, Tiền xử lý & Phân chia dữ liệu (Hoàn thành ✅)
- [x] Xây dựng từ điển Teencode tiếng Việt 220+ từ (`data/dictionaries/teencode.json`).
- [x] Xây dựng từ điển Emoji tiếng Việt (`data/dictionaries/emoji.json`).
- [x] Phát triển module tiền xử lý văn bản `src/preprocessing.py` (Unicode NFC, regex URL/mentions, rút gọn ký tự lặp, teencode, emoji, tách từ tiếng Việt).
- [x] Hợp nhất dữ liệu và thực hiện Stratified Split 80/10/10 cân đối tỷ lệ phân bổ các nhãn độc hại:
  * `data/processed/train.csv` (31,980 mẫu — 80%)
  * `data/processed/val.csv` (3,998 mẫu — 10%)
  * `data/processed/test.csv` (3,998 mẫu — 10%)
- [x] Phân tích EDA độ dài câu & token trong `notebooks/01_eda_and_preprocessing.ipynb`:
  * Chốt tham số tối ưu `MAX_LENGTH = 128` (bao phủ >97.5% bình luận, tiết kiệm 4× VRAM GPU).

### Tuần 2: Xây Dựng Baseline & Cài Đặt Custom Loss (Hoàn thành ✅)
- [x] Phát triển module đánh giá đa nhãn `src/metrics.py`: `evaluate_multilabel()`, `apply_thresholds()`, `find_best_thresholds()`, `plot_multilabel_confusion_matrix()`, `plot_threshold_tuning()`.
- [x] Xây dựng mô hình Baseline Machine Learning (`src/baseline_ml.py`, `notebooks/02_baseline_ml.ipynb`):
  * TF-IDF (unigram + bigram, 20,000 features, sublinear TF).
  * OneVsRest Logistic Regression (`class_weight='balanced'`) & OneVsRest LinearSVC (`CalibratedClassifierCV` 3-fold).
- [x] Xây dựng mô hình Baseline Deep Learning (`src/models.py`, `src/train_bilstm.py`, `notebooks/03_baseline_bilstm.ipynb`):
  * Mạng BiLSTM 2 tầng + Self-Attention Layer + `BinaryFocalLoss` ($\gamma=2.0$) kết hợp `pos_weight`.
- [x] Thực hiện Threshold Tuning trên tập Validation (`val.csv`) giúp cải thiện mạnh F1 nhãn `hate` và `toxic`.

### Tuần 3: Fine-tuning PhoBERT-base-v2 & Web Demo v1 (Hoàn thành ✅)
- [x] Xây dựng bộ nạp dữ liệu & kiến trúc Transformer đa nhãn (`src/transformer_dataset.py`, `src/transformer_model.py`).
- [x] Fine-tune `vinai/phobert-base-v2` trong `notebooks/04_finetune_phobert.ipynb` (AdamW, Warmup + Cosine/Linear Scheduler, Mixed Precision FP16, `BinaryFocalLoss` + `pos_weight`, Early Stopping).
- [x] Lưu trọng số tốt nhất tại `checkpoints/phobert_best.pt` (sao lưu Google Drive) và dò ngưỡng tối ưu thật trên `val.csv` (`configs/phobert_thresholds.json`: `toxic=0.60, hate=0.70, spam=0.50, clean=0.30`).
- [x] Xây dựng bộ suy luận `src/predict_phobert.py`, module Explainable AI `app/highlight.py` và phiên bản Web Demo v1 (`app/app.py`).

### Tuần 4: Fine-tuning ViDeBERTa-base v2, Ensemble Soft Voting & Error Analysis (Hoàn thành ✅)
- [x] Fine-tune `Fsoft-AIC/videberta-base` cải tiến trong `notebooks/05_finetune_videberta.ipynb`, lưu trọng số `checkpoints/videberta_v2_best.pt` và ngưỡng `configs/videberta_v2_thresholds.json`.
- [x] Xuất đầy đủ 4 mảng xác suất thực tế (`outputs/y_probs_phobert_{val,test}.npy`, `outputs/y_probs_videberta_v2_{val,test}.npy`, kích thước `3,998 × 4`) và đồng bộ lên Google Drive.
- [x] Triển khai **Ensemble Soft Voting** (`0.55 × PhoBERT + 0.45 × ViDeBERTa v2`, ngưỡng tối ưu `0.40 / 0.40 / 0.50 / 0.55`) trong `notebooks/06_ensemble_and_error_analysis.ipynb` — đạt **Active Macro-F1 = 0.7551** (cao nhất toàn dự án).
- [x] Thực hiện **Error Analysis** (`assets/videberta_error_analysis.csv`) phân loại các nhóm lỗi điển hình: câu mỉa mai / nói ngược (*sarcasm*), teencode mới ngoài từ điển, ranh giới mờ giữa `toxic` và `hate`, và nhãn `spam` không có mẫu dương (`support = 0`).

### Tuần 5: Nâng Cấp Web Demo v2 & Tích Hợp Ensemble (Hoàn thành ✅)
- [x] Tạo cấu hình `configs/ensemble_config.json` và bộ suy luận tổ hợp `src/predict_ensemble.py` (`EnsembleToxicPredictor` hỗ trợ đơn lẻ + batch + progress callback).
- [x] Nâng cấp `app/app.py` lên **Web Demo v2**:
  * Chuyển đổi linh hoạt **3 chế độ suy luận** trên Sidebar (*Ensemble Soft Voting*, *PhoBERT-base-v2*, *ViDeBERTa-base v2*).
  * Hiển thị bảng so sánh xác suất từng mô hình trong chế độ Ensemble + **Explainable AI** tô màu từ khóa nhạy cảm.
  * Nâng cấp Tab phân loại hàng loạt CSV với **2 biểu đồ thống kê trực quan** (biểu đồ cột số lượng nhãn + biểu đồ donut tỷ lệ *Sạch vs Vi phạm*), bộ lọc bảng kết quả và xuất `predictions_v2.csv`.

### Tuần 6: Tổng Hợp Báo Cáo & Chuẩn Bị Bảo Vệ (Đang thực hiện 🔄)
- [ ] Hoàn thiện báo cáo tổng kết đồ án & slide thuyết trình.
- [ ] Diễn tập demo trực tiếp Web Demo v2 và trả lời câu hỏi phản biện.

---

## 🏆 Bảng Kết Quả Benchmark Thực Tế (Tập Test — 3,998 mẫu)

> **Lưu ý về chỉ số:** Trên tập `test.csv` (3,998 bình luận), nhãn `spam` có `support = 0` nên `Macro-F1 (4 lớp)` luôn bị chia cho 4 với `F1_spam = 0`. Vì vậy, **`Active Macro-F1` (trung bình F1 của 3 lớp có dữ liệu: `toxic`, `hate`, `clean`)** là thước đo chuẩn để so sánh công bằng giữa các mô hình.

| Mô hình | Ngưỡng Phân Loại | Macro-F1 (4 lớp) | Active Macro-F1 | Toxic F1 | Hate F1 | Clean F1 | Subset Acc (Exact Match) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + LinearSVC | 0.50 | 0.4914 | 0.6552 | 0.5641 | 0.4644 | 0.9372 | 87.07% |
| BiLSTM + Focal Loss | 0.50 | 0.5061 | 0.6748 | 0.6000 | 0.5100 | 0.9100 | 82.50% |
| TF-IDF + Logistic Regression | 0.50 | 0.5186 | 0.6914 | 0.6120 | 0.5493 | 0.9130 | 81.54% |
| TF-IDF + LinearSVC | Tuned | 0.5269 | 0.7026 | 0.6212 | 0.5493 | 0.9372 | 82.57% |
| TF-IDF + Logistic Regression | Tuned | 0.5322 | 0.7096 | 0.6300 | 0.5629 | 0.9358 | 83.89% |
| ViDeBERTa-base v2 (`videberta_v2_best.pt`) | Tuned | 0.3732 | 0.4975 | 0.3462 | 0.2309 | 0.9155 | 68.31% |
| PhoBERT-base-v2 (`phobert_best.pt`) | Tuned (`0.60/0.70/0.50/0.30`) | 0.5651 | 0.7534 | **0.7107** | 0.6010 | **0.9487** | **87.37%** |
| **Ensemble Soft Voting (PhoBERT 0.55 + ViDeBERTa v2 0.45)** | **Tuned (`0.40/0.40/0.50/0.55`)** | **0.5663** | **0.7551** | 0.7085 | **0.6098** | 0.9470 | 86.97% |

### 📈 Biểu Đồ Trực Quan Kết Quả

| So sánh tổng hợp các mô hình | Ma trận nhầm lẫn PhoBERT-base-v2 (Tuned) |
| :---: | :---: |
| ![Model Comparison](assets/final_model_comparison.png) | ![PhoBERT Confusion Matrices](assets/phobert_confusion_matrices.png) |

| So sánh Ensemble & Các Mô Hình (Notebook 06) | Biểu đồ Threshold Tuning (Baseline ML) |
| :---: | :---: |
| ![Ensemble Comparison](assets/model_comparison_chart.png) | ![Threshold Tuning](assets/ml_threshold_tuning.png) |

---

## ⚡ Bắt Đầu Nhanh (Quick Start)

### Chạy trên Google Colab và dùng Google Drive

Notebook sẽ tự mount Drive tại `/content/drive`, dùng thư mục dự án `/content/drive/MyDrive/DoAnCuoiKy-NLP` làm kho lưu trữ, đồng thời sao chép mã nguồn vào `/content/vietnamese-toxic-comment-detection` để xử lý trên ổ đĩa Colab nhanh hơn.
Các thư mục `data/`, `configs/`, `saved_models/`, `checkpoints/`, `outputs/` và `assets/` được tự động đồng bộ theo đúng cấu trúc dự án.

**Thứ tự chạy Notebook đề xuất:**
1. `01_eda_and_preprocessing.ipynb` — kiểm tra dữ liệu & cấu hình tiền xử lý (nếu chưa có dữ liệu chia tập, chạy `python src/split_data.py`).
2. `02_baseline_ml.ipynb`, `03_baseline_bilstm.ipynb`, `04_finetune_phobert.ipynb`, `05_finetune_videberta.ipynb` — huấn luyện hoặc nạp checkpoint cache từ Drive.
3. `06_ensemble_and_error_analysis.ipynb` — tối ưu trọng số Ensemble Soft Voting, tính benchmark tổng hợp và xuất phân tích lỗi.

---

### Cài đặt & Chạy trên máy cá nhân (Local — Windows / Linux / macOS)

#### 1. Tải trọng số mô hình (Checkpoints)
Do kích thước lớn (>500 MB/file), các file trọng số `.pt` và mảng xác suất `.npy` không lưu trực tiếp trên GitHub. Vui lòng tải từ [Google Drive dự án](https://drive.google.com/drive/folders/15XB9usjmQof-QdL-pLXWNM566bHRUzyE?usp=sharing) và đặt đúng vị trí:
- `checkpoints/phobert_best.pt`
- `checkpoints/videberta_v2_best.pt`
- *(Tùy chọn cho Notebook 06)* `outputs/y_probs_phobert_{val,test}.npy` và `outputs/y_probs_videberta_v2_{val,test}.npy`.

#### 2. Khởi tạo môi trường ảo & cài đặt thư viện
```bash
# Tạo môi trường ảo .venv
python -m venv .venv

# Kích hoạt môi trường ảo
# Trên Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Trên Linux / macOS:
source .venv/bin/activate

# Cài đặt danh sách phụ thuộc
pip install --upgrade pip
pip install -r requirements.txt
```

#### 3. Kiểm thử pipeline tiền xử lý & chạy các mô hình Baseline
```bash
# Kiểm thử tiền xử lý tiếng Việt
python src/preprocessing.py

# Huấn luyện & đánh giá Baseline ML (TF-IDF + LogReg / LinearSVC)
python src/baseline_ml.py

# Huấn luyện & đánh giá Baseline Deep Learning (BiLSTM + Self-Attention + Focal Loss)
python src/train_bilstm.py
```

#### 4. Khởi chạy Web Demo v2 (Streamlit)

**Trên Windows PowerShell** *(khuyến nghị bật chế độ offline nếu đã tải sẵn cache HuggingFace để tránh lỗi 401 khi kiểm tra mạng)*:
```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\.venv\Scripts\streamlit.exe run app/app.py
```
*(Nếu cổng `8501` đang bận, thêm `--server.port 8502` vào cuối lệnh.)*

**Trên Linux / macOS:**
```bash
streamlit run app/app.py
```

**Tính năng nổi bật của Web Demo v2 (`app/app.py`):**
- **3 chế độ suy luận linh hoạt** trên thanh Sidebar:
  1. **Ensemble Soft Voting** (PhoBERT-base-v2 `0.55` + ViDeBERTa-base v2 `0.45`, Active Macro-F1: `0.7551`) — hiển thị bảng so sánh xác suất chi tiết giữa từng mô hình.
  2. **PhoBERT-base-v2** (Active Macro-F1: `0.7534`, tốc độ suy luận nhanh).
  3. **ViDeBERTa-base v2** (Active Macro-F1: `0.4975`).
- **Explainable AI:** Tô màu trực quan các từ khóa vi phạm / nhạy cảm trên bình luận gốc (`app/highlight.py`).
- **Phân loại hàng loạt CSV & Thống kê trực quan:** Biểu đồ cột phân bố từng nhãn (`TOXIC`, `HATE`, `SPAM`, `CLEAN`), biểu đồ donut tỷ lệ *Sạch vs Vi phạm*, bộ lọc bảng kết quả và xuất file `predictions_v2.csv`.
