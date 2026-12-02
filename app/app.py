"""
Web Demo v1 (MVP) - Phát Hiện Bình Luận Độc Hại Đa Nhãn Tiếng Việt
Tích hợp mô hình ViDeBERTa-base (checkpoints/videberta_weighted_best.pt & configs/videberta_thresholds.json).

Khởi chạy:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import pandas as pd
import streamlit as st
import torch

# Bảo đảm import được các module từ thư mục gốc dự án và thư mục app/
APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(APP_DIR, ".."))
for p in (BASE_DIR, APP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from highlight import highlight_toxic_words
from src.predict_videberta import ViDeBERTaToxicPredictor
from src.preprocessing import preprocess_text

CKPT_PATH = os.path.join(BASE_DIR, "checkpoints", "videberta_weighted_best.pt")
THRESHOLD_PATH = os.path.join(BASE_DIR, "configs", "videberta_thresholds.json")
MODEL_NAME = "Fsoft-AIC/videberta-base"
LABEL_COLS = ["toxic", "hate", "spam", "clean"]

SAMPLE_COMMENTS: Dict[str, str] = {
    "✅ Bình luận tích cực": "Hàng dùng rất ổn, giao nhanh, cảm ơn shop nhiều nhé ❤️",
    "🚨 Xúc phạm / Thô tục (Toxic)": "Mày nói chuyện ngu như bò vậy, làm ăn như lừa đảo vcl",
    "🔥 Thù ghét / Công kích (Hate)": "Lũ súc vật mất dạy này cút đi cho sạch đất",
    "😏 Teencode / Mỉa mai": "Sp nàylk ngonnn vcl 😡😡, đúng là văn hóa đỉnh cao thật sự",
}


@st.cache_resource(show_spinner="Đang nạp mô hình ViDeBERTa-base từ checkpoint...")
def load_predictor(ckpt_path: str, threshold_path: str, model_name: str) -> ViDeBERTaToxicPredictor:
    """Nạp và cache mô hình ViDeBERTaToxicPredictor cho Streamlit."""
    return ViDeBERTaToxicPredictor(
        ckpt_path=ckpt_path,
        threshold_path=threshold_path,
        model_name=model_name,
    )


def prepare_text_for_videberta(raw_text: str, use_preprocessing: bool = True) -> str:
    """Tiền xử lý bình luận thô về dạng văn bản tự nhiên (không nối '_') cho ViDeBERTa."""
    if use_preprocessing:
        return preprocess_text(raw_text, segment_words=False)
    return str(raw_text).replace("_", " ").strip()


def predict_batch_texts(
    predictor: ViDeBERTaToxicPredictor,
    texts: List[str],
    use_preprocessing: bool = True,
    batch_size: int = 32,
    progress_callback=None,
) -> pd.DataFrame:
    """Suy luận hàng loạt danh sách bình luận trên mô hình ViDeBERTa."""
    prepared_texts = [prepare_text_for_videberta(t, use_preprocessing=use_preprocessing) for t in texts]
    all_probs: List[List[float]] = []

    total = len(prepared_texts)
    for start in range(0, total, batch_size):
        chunk = prepared_texts[start : start + batch_size]
        inputs = predictor.tokenizer(
            chunk,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        ).to(predictor.device)
        with torch.no_grad():
            logits = predictor.model(**inputs).logits
            probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.extend(probs.tolist())
        if progress_callback is not None:
            progress_callback(min((start + len(chunk)) / max(total, 1), 1.0))

    rows = []
    for raw_text, prep_text, probs in zip(texts, prepared_texts, all_probs):
        row = {
            "text_raw": raw_text,
            "text_prepared": prep_text,
        }
        active_labels = []
        for label, prob, th in zip(predictor.label_cols, probs, predictor.thresholds):
            pred = int(prob >= th)
            row[f"prob_{label}"] = round(float(prob), 4)
            row[f"pred_{label}"] = pred
            if pred == 1:
                active_labels.append(label)
        row["predicted_labels"] = ", ".join(active_labels) if active_labels else "none"
        rows.append(row)

    return pd.DataFrame(rows)


def render_sidebar(thresholds: Dict[str, float]) -> bool:
    """Hiển thị cấu hình mô hình và thông tin phiên bản MVP ở sidebar."""
    with st.sidebar:
        st.header("⚙️ Cấu Hình Hệ Thống (v1 MVP)")
        st.markdown(f"**Mô hình:** `{MODEL_NAME}`")
        st.markdown(f"**Thiết bị:** `{'CUDA' if torch.cuda.is_available() else 'CPU'}`")
        st.markdown(f"**Checkpoint:** `checkpoints/videberta_weighted_best.pt`")

        use_preprocessing = st.checkbox(
            "Áp dụng tiền xử lý (Teencode, Emoji, Regex)",
            value=True,
            help="Chuẩn hóa Unicode NFC, loại bỏ URL/mention, chuyển đổi teencode và emoji trước khi đưa vào ViDeBERTa.",
        )

        st.write("---")
        st.subheader("🎯 Ngưỡng Tối Ưu Hiện Tại")
        for label in LABEL_COLS:
            st.write(f"- **{label.upper()}**: `{thresholds.get(label, 0.5):.2f}`")

        st.write("---")
        st.info(
            "**Lưu ý (Web Demo v1 - Tuần 4):**\n"
            "Bản MVP tích hợp đơn mô hình ViDeBERTa-base để kiểm thử thực tế và thu thập ca lỗi. "
            "Bản v2 (Tuần 5) sẽ bổ sung chuyển đổi PhoBERT / ViDeBERTa / Ensemble Soft Voting và XAI."
        )
    return use_preprocessing


def render_single_prediction_tab(predictor: ViDeBERTaToxicPredictor, use_preprocessing: bool) -> None:
    """Tab 1: Kiểm thử bình luận đơn lẻ & câu mẫu nhanh."""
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
        placeholder="Ví dụ: Sản phẩm như lừa đảo, dùng vcl thật sự!!",
    )

    if st.button("🔍 Phân tích bình luận", type="primary"):
        if not user_input.strip():
            st.warning("Vui lòng nhập nội dung bình luận trước khi phân tích!")
            return

        t0 = time.perf_counter()
        prepared = prepare_text_for_videberta(user_input, use_preprocessing=use_preprocessing)
        results = predictor.predict(prepared)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        is_toxic = results["toxic"]["predicted"] == 1
        is_hate = results["hate"]["predicted"] == 1
        is_spam = results["spam"]["predicted"] == 1
        is_clean = results["clean"]["predicted"] == 1 and not (is_toxic or is_hate or is_spam)

        st.write("---")
        st.write(f"### 📊 Kết Quả Đánh Giá *(Thời gian suy luận: {latency_ms:.1f} ms)*")

        if use_preprocessing:
            st.caption(f"**Văn bản sau tiền xử lý:** `{prepared}`")

        if is_toxic or is_hate:
            triggered = [lbl.upper() for lbl in ("toxic", "hate", "spam") if results[lbl]["predicted"] == 1]
            st.error(f"🚨 **CẢNH BÁO: PHÁT HIỆN NỘI DUNG VI PHẠM ({', '.join(triggered)})!**")
        elif is_spam:
            st.warning("⚠️ **CẢNH BÁO: BÌNH LUẬN CÓ DẤU HIỆU SPAM / QUẢNG CÁO!**")
        elif is_clean:
            st.success("✅ **BÌNH LUẬN AN TOÀN (CLEAN)**")
        else:
            st.info("ℹ️ **KHÔNG CÓ NHÃN NÀO VƯỢT NGƯỠNG QUYẾT ĐỊNH** (xem xác suất chi tiết bên dưới).")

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


def render_batch_csv_tab(predictor: ViDeBERTaToxicPredictor, use_preprocessing: bool) -> None:
    """Tab 2: Tải lên file CSV để phân loại hàng loạt và xuất kết quả."""
    st.subheader("2️⃣ Phân Loại Hàng Loạt Từ File CSV")
    st.markdown(
        "Tải lên file `.csv` (UTF-8) chứa cột bình luận (ví dụ `text_raw`, `text`, hoặc `comment`) "
        "để mô hình ViDeBERTa phân loại đồng loạt và xuất file kết quả."
    )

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

    if df_in.empty:
        st.warning("File CSV không có dữ liệu.")
        return

    st.write(f"Đã nạp **{len(df_in):,}** dòng dữ liệu. Xem trước 5 dòng đầu:")
    st.dataframe(df_in.head(5), use_container_width=True)

    candidate_cols = [c for c in df_in.columns if any(k in c.lower() for k in ("text", "comment", "content", "noi_dung"))]
    default_col = candidate_cols[0] if candidate_cols else df_in.columns[0]
    text_col = st.selectbox("Chọn cột chứa nội dung bình luận:", options=list(df_in.columns), index=list(df_in.columns).index(default_col))

    max_rows = st.number_input(
        "Số dòng tối đa xử lý (để tránh quá tải trên CPU):",
        min_value=1,
        max_value=len(df_in),
        value=min(len(df_in), 200),
    )

    if st.button("🚀 Chạy phân loại hàng loạt", type="primary"):
        subset = df_in.head(int(max_rows))
        texts = subset[text_col].fillna("").astype(str).tolist()
        progress_bar = st.progress(0.0, text="Đang suy luận ViDeBERTa...")
        t0 = time.perf_counter()

        df_out = predict_batch_texts(
            predictor=predictor,
            texts=texts,
            use_preprocessing=use_preprocessing,
            batch_size=32,
            progress_callback=lambda frac: progress_bar.progress(frac, text=f"Đang xử lý... {int(frac * 100)}%"),
        )
        elapsed = time.perf_counter() - t0
        progress_bar.progress(1.0, text=f"Hoàn tất trong {elapsed:.2f}s!")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng mẫu đã chạy", f"{len(df_out):,}")
        c2.metric("Dự đoán TOXIC", f"{int(df_out['pred_toxic'].sum()):,}")
        c3.metric("Dự đoán HATE", f"{int(df_out['pred_hate'].sum()):,}")
        c4.metric("Dự đoán CLEAN", f"{int(df_out['pred_clean'].sum()):,}")

        st.dataframe(df_out, use_container_width=True)

        csv_bytes = df_out.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            label="📥 Tải xuống kết quả CSV",
            data=csv_bytes,
            file_name="videberta_predictions.csv",
            mime="text/csv",
        )


def main() -> None:
    st.set_page_config(
        page_title="Web Demo v1 - Phát Hiện Bình Luận Độc Hại Tiếng Việt",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Hệ Thống Phát Hiện Bình Luận Độc Hại Đa Nhãn Tiếng Việt (Web Demo v1)")
    st.markdown("*Phiên bản MVP Tuần 4 — Tích hợp mô hình **ViDeBERTa-base** (`Fsoft-AIC/videberta-base`) phân loại 4 nhãn `[toxic, hate, spam, clean]`*")

    if not os.path.exists(CKPT_PATH):
        st.error(
            f"Không tìm thấy trọng số mô hình tại `{CKPT_PATH}`. "
            "Vui lòng tải `videberta_weighted_best.pt` từ Google Drive lưu vào thư mục `checkpoints/`."
        )
        st.stop()

    if not os.path.exists(THRESHOLD_PATH):
        st.error(f"Không tìm thấy file ngưỡng tối ưu tại `{THRESHOLD_PATH}`.")
        st.stop()

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    use_preprocessing = render_sidebar(thresholds)
    predictor = load_predictor(CKPT_PATH, THRESHOLD_PATH, MODEL_NAME)

    tab_single, tab_batch = st.tabs(["💬 Kiểm thử đơn lẻ", "📂 Phân loại file CSV"])
    with tab_single:
        render_single_prediction_tab(predictor, use_preprocessing)
    with tab_batch:
        render_batch_csv_tab(predictor, use_preprocessing)


if __name__ == "__main__":
    main()
