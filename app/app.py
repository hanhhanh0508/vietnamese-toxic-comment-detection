"""
Web Demo - Phát Hiện Bình Luận Độc Hại Đa Nhãn Tiếng Việt
Hỗ trợ chuyển đổi linh hoạt giữa PhoBERT-base-v2 (checkpoints/phobert_best.pt) và ViDeBERTa-base (checkpoints/videberta_v2_best.pt).

Khởi chạy:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict

import pandas as pd
import streamlit as st
import torch

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(APP_DIR, ".."))
for p in (BASE_DIR, APP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from highlight import highlight_toxic_words
from src.predict_phobert import PhoBERTToxicPredictor
from src.predict_videberta import ViDeBERTaToxicPredictor
from src.preprocessing import preprocess_text

PHOBERT_CKPT = os.path.join(BASE_DIR, "checkpoints", "phobert_best.pt")
PHOBERT_TH = os.path.join(BASE_DIR, "configs", "phobert_thresholds.json")
VIDEBERTA_V2_CKPT = os.path.join(BASE_DIR, "checkpoints", "videberta_v2_best.pt")
VIDEBERTA_V2_TH = os.path.join(BASE_DIR, "configs", "videberta_v2_thresholds.json")
VIDEBERTA_WEIGHTED_CKPT = os.path.join(BASE_DIR, "checkpoints", "videberta_weighted_best.pt")
VIDEBERTA_FALLBACK_CKPT = os.path.join(BASE_DIR, "checkpoints", "videberta_best.pt")
VIDEBERTA_TH = os.path.join(BASE_DIR, "configs", "videberta_thresholds.json")

LABEL_COLS = ["toxic", "hate", "spam", "clean"]

SAMPLE_COMMENTS: Dict[str, str] = {
    "✅ Bình luận tích cực": "Hàng dùng rất ổn, giao nhanh, cảm ơn shop nhiều nhé ❤️",
    "🚨 Xúc phạm / Thô tục (Toxic)": "Mày nói chuyện ngu như bò vậy, làm ăn như lừa đảo vcl",
    "🔥 Thù ghét / Công kích (Hate)": "Lũ súc vật mất dạy này cút đi cho sạch đất",
    "😏 Teencode / Mỉa mai": "Sp này k ngonnn vcl 😡😡, đúng là văn hóa đỉnh cao thật sự",
}


def resolve_videberta_checkpoint() -> tuple[str, str, bool]:
    """Ưu tiên videberta_v2_best.pt -> videberta_weighted_best.pt -> videberta_best.pt (fallback)."""
    if os.path.exists(VIDEBERTA_V2_CKPT):
        th = VIDEBERTA_V2_TH if os.path.exists(VIDEBERTA_V2_TH) else VIDEBERTA_TH
        return VIDEBERTA_V2_CKPT, th, False
    if os.path.exists(VIDEBERTA_WEIGHTED_CKPT):
        return VIDEBERTA_WEIGHTED_CKPT, VIDEBERTA_TH, False
    if os.path.exists(VIDEBERTA_FALLBACK_CKPT):
        return VIDEBERTA_FALLBACK_CKPT, VIDEBERTA_TH, True
    return VIDEBERTA_V2_CKPT, VIDEBERTA_V2_TH, False


@st.cache_resource(show_spinner="Đang nạp mô hình PhoBERT-base-v2...")
def load_phobert(ckpt_path: str, th_path: str):
    return PhoBERTToxicPredictor(ckpt_path=ckpt_path, threshold_path=th_path)


@st.cache_resource(show_spinner="Đang nạp mô hình ViDeBERTa-base...")
def load_videberta(ckpt_path: str, th_path: str):
    return ViDeBERTaToxicPredictor(ckpt_path=ckpt_path, threshold_path=th_path)


def prepare_text(raw_text: str, is_phobert: bool, use_preprocessing: bool = True) -> str:
    if use_preprocessing:
        return preprocess_text(raw_text, segment_words=is_phobert)
    cleaned = str(raw_text).strip()
    return cleaned if is_phobert else cleaned.replace("_", " ")


def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Cấu Hình Hệ Thống")
        model_choice = st.selectbox(
            "Chọn mô hình suy luận:",
            options=["PhoBERT-base-v2 (Khuyên dùng - Active F1: 0.75)", "ViDeBERTa-base"],
            index=0,
        )
        is_phobert = model_choice.startswith("PhoBERT")
        if is_phobert:
            ckpt_path = PHOBERT_CKPT
            th_path = PHOBERT_TH
            is_fallback = False
        else:
            ckpt_path, th_path, is_fallback = resolve_videberta_checkpoint()

        ckpt_label = os.path.relpath(ckpt_path, BASE_DIR).replace("\\", "/")

        thresholds: Dict[str, float] = {}
        if os.path.exists(th_path):
            with open(th_path, "r", encoding="utf-8") as f:
                thresholds = json.load(f)

        st.markdown(f"**Thiết bị:** `{'CUDA' if torch.cuda.is_available() else 'CPU'}`")
        st.markdown(f"**Checkpoint:** `{ckpt_label}`")
        if is_fallback:
            st.warning(
                "Đang dùng bản dự phòng `videberta_best.pt` (chưa có `videberta_v2_best.pt`). "
                "Nên chạy lại Notebook 05 để huấn luyện bản cải tiến hoặc chọn PhoBERT."
            )

        use_preprocessing = st.checkbox(
            "Áp dụng tiền xử lý (Teencode, Emoji, Regex)",
            value=True,
        )

        st.write("---")
        st.subheader("🎯 Ngưỡng Tối Ưu Hiện Tại")
        if thresholds:
            for label in LABEL_COLS:
                st.write(f"- **{label.upper()}**: `{thresholds.get(label, 0.5):.2f}`")
        else:
            st.error(f"Thiếu file ngưỡng: `{os.path.relpath(th_path, BASE_DIR)}`")

    return is_phobert, use_preprocessing, ckpt_path, th_path
def enforce_clean_exclusivity(results: Dict) -> Dict:
    """Quy tắc hậu xử lý: Nếu đã phát hiện vi phạm (toxic/hate/spam) thì clean bắt buộc = 0."""
    has_violation = any(results[lbl]["predicted"] == 1 for lbl in ("toxic", "hate", "spam"))
    if has_violation:
        results["clean"]["predicted"] = 0
    return results

def render_single_prediction_tab(predictor, is_phobert: bool, use_preprocessing: bool) -> None:
    st.subheader("1️⃣ Phân Tích Bình Luận Đơn Lẻ")

    if "single_comment_input" not in st.session_state:
        st.session_state["single_comment_input"] = SAMPLE_COMMENTS["🚨 Xúc phạm / Thô tục (Toxic)"]

    st.write("**Chọn nhanh câu mẫu kiểm thử:**")
    sample_cols = st.columns(len(SAMPLE_COMMENTS))
    for col, (btn_label, sample_text) in zip(sample_cols, SAMPLE_COMMENTS.items()):
        if col.button(btn_label, use_container_width=True):
            st.session_state["single_comment_input"] = sample_text

    user_input = st.text_area(
        "Nhập nội dung bình luận tiếng Việt:",
        key="single_comment_input",
        height=115,
    )

    if st.button("🔍 Phân tích bình luận", type="primary"):
        if not user_input.strip():
            st.warning("Vui lòng nhập nội dung bình luận trước khi phân tích!")
            return

        t0 = time.perf_counter()
        prepared = prepare_text(user_input, is_phobert=is_phobert, use_preprocessing=use_preprocessing)
        """results = predictor.predict(prepared)"""
        results = enforce_clean_exclusivity(predictor.predict(prepared))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        is_toxic = results["toxic"]["predicted"] == 1
        is_hate = results["hate"]["predicted"] == 1
        is_spam = results["spam"]["predicted"] == 1
        is_clean = results["clean"]["predicted"] == 1 and not (is_toxic or is_hate or is_spam)

        st.write("---")
        st.write(f"### 📊 Kết Quả Đánh Giá *(Thời gian suy luận: {latency_ms:.1f} ms)*")
        st.caption(f"**Văn bản sau tiền xử lý:** `{prepared}`")

        if is_toxic or is_hate:
            triggered = [lbl.upper() for lbl in ("toxic", "hate", "spam") if results[lbl]["predicted"] == 1]
            st.error(f"🚨 **CẢNH BÁO: PHÁT HIỆN NỘI DUNG VI PHẠM ({', '.join(triggered)})!**")
        elif is_spam:
            st.warning("⚠️ **CẢNH BÁO: BÌNH LUẬN CÓ DẤU HIỆU SPAM / QUẢNG CÁO!**")
        elif is_clean:
            st.success("✅ **BÌNH LUẬN AN TOÀN (CLEAN)**")
        else:
            st.info("ℹ️ **KHÔNG CÓ NHÃN NÀO VƯỢT NGƯỠNG QUYẾT ĐỊNH**")

        st.write("#### Xác suất dự đoán theo từng nhãn:")
        metric_cols = st.columns(len(LABEL_COLS))
        for col, label in zip(metric_cols, LABEL_COLS):
            info = results[label]
            prob = float(info["probability"])
            th = float(info["threshold"])
            pred = int(info["predicted"])
            status_txt = "DƯƠNG (1)" if pred == 1 else "ÂM (0)"
            col.metric(label=label.upper(), value=f"{prob * 100:.2f}%", delta=f"{status_txt} | ng={th:.2f}")
            col.progress(min(max(prob, 0.0), 1.0))

        st.write("#### 🖍️ Tô màu từ khóa nhạy cảm (Từ điển Giai đoạn 1):")
        rendered_html = highlight_toxic_words(user_input)
        st.markdown(
            f'<div style="background-color: #f8f9fa; color: #212529; padding: 14px; '
            f'border-radius: 8px; border: 1px solid #dee2e6; line-height: 1.7;">{rendered_html}</div>',
            unsafe_allow_html=True,
        )


def render_batch_csv_tab(predictor, is_phobert: bool, use_preprocessing: bool) -> None:
    st.subheader("2️⃣ Phân Loại Hàng Loạt Từ File CSV")
    uploaded_file = st.file_uploader("Chọn file CSV đầu vào", type=["csv"])
    if uploaded_file is None:
        return

    try:
        df_in = pd.read_csv(uploaded_file, encoding="utf-8")
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df_in = pd.read_csv(uploaded_file, encoding="utf-8-sig")
    except Exception as exc:
        st.error(f"Không thể đọc file CSV: {exc}")
        return

    if df_in.empty or len(df_in.columns) == 0:
        st.warning("File CSV không có dữ liệu.")
        return

    candidate_cols = [c for c in df_in.columns if any(k in c.lower() for k in ("text", "comment", "content", "noi_dung"))]
    default_col = candidate_cols[0] if candidate_cols else df_in.columns[0]
    text_col = st.selectbox("Chọn cột chứa nội dung bình luận:", options=list(df_in.columns), index=list(df_in.columns).index(default_col))
    max_rows = st.number_input("Số dòng tối đa xử lý:", min_value=1, max_value=len(df_in), value=min(len(df_in), 200))

    if st.button("🚀 Chạy phân loại hàng loạt", type="primary"):
        subset = df_in.head(int(max_rows))
        texts = subset[text_col].fillna("").astype(str).tolist()
        progress_bar = st.progress(0.0, text="Đang tiền xử lý và suy luận...")
        t0 = time.perf_counter()

        prepared_texts = [prepare_text(raw_t, is_phobert=is_phobert, use_preprocessing=use_preprocessing) for raw_t in texts]
        batch_results = predictor.predict_batch(
            prepared_texts,
            batch_size=32,
            progress_callback=lambda frac: progress_bar.progress(frac, text=f"Đang suy luận... {int(frac * 100)}%"),
        )
        elapsed = time.perf_counter() - t0
        progress_bar.progress(1.0, text=f"Hoàn tất trong {elapsed:.2f}s!")

        rows = []
        for raw_t, prep_t, res in zip(texts, prepared_texts, batch_results):
            res = enforce_clean_exclusivity(res)
            row = {"text_raw": raw_t, "text_prepared": prep_t}
            active = []
            for lbl in LABEL_COLS:
                row[f"prob_{lbl}"] = res[lbl]["probability"]
                row[f"pred_{lbl}"] = res[lbl]["predicted"]
                if res[lbl]["predicted"] == 1:
                    active.append(lbl)
            row["predicted_labels"] = ", ".join(active) if active else "none"
            rows.append(row)

        df_out = pd.DataFrame(rows)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng mẫu đã chạy", f"{len(df_out):,}")
        c2.metric("Dự đoán TOXIC", f"{int(df_out['pred_toxic'].sum()):,}")
        c3.metric("Dự đoán HATE", f"{int(df_out['pred_hate'].sum()):,}")
        c4.metric("Dự đoán CLEAN", f"{int(df_out['pred_clean'].sum()):,}")

        st.dataframe(df_out, use_container_width=True)
        csv_bytes = df_out.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button("📥 Tải xuống kết quả CSV", data=csv_bytes, file_name="predictions.csv", mime="text/csv")


def main() -> None:
    st.set_page_config(page_title="Phát Hiện Bình Luận Độc Hại Tiếng Việt", page_icon="🛡️", layout="wide")
    st.title("🛡️ Hệ Thống Phát Hiện Bình Luận Độc Hại Đa Nhãn Tiếng Việt")

    is_phobert, use_preprocessing, ckpt_path, th_path = render_sidebar()

    if not os.path.exists(ckpt_path):
        st.error(f"Không tìm thấy trọng số mô hình tại `{ckpt_path}`.")
        st.stop()

    if not os.path.exists(th_path):
        st.error(f"Không tìm thấy file ngưỡng tối ưu tại `{th_path}`.")
        st.stop()

    predictor = load_phobert(ckpt_path, th_path) if is_phobert else load_videberta(ckpt_path, th_path)

    tab_single, tab_batch = st.tabs(["💬 Kiểm thử đơn lẻ", "📂 Phân loại file CSV"])
    with tab_single:
        render_single_prediction_tab(predictor, is_phobert, use_preprocessing)
    with tab_batch:
        render_batch_csv_tab(predictor, is_phobert, use_preprocessing)


if __name__ == "__main__":
    main()