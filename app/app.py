"""
Web Demo v2 - Phát Hiện Bình Luận Độc Hại Đa Nhãn Tiếng Việt
Hỗ trợ 3 chế độ suy luận:
  1. Ensemble Soft Voting (PhoBERT-base-v2 0.55 + ViDeBERTa-base v2 0.45)
  2. PhoBERT-base-v2 (checkpoints/phobert_best.pt)
  3. ViDeBERTa-base v2 (checkpoints/videberta_v2_best.pt)

Khởi chạy:
    streamlit run app/app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import torch

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(APP_DIR, ".."))
for p in (BASE_DIR, APP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from highlight import highlight_toxic_words
from src.predict_ensemble import EnsembleToxicPredictor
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
ENSEMBLE_CFG = os.path.join(BASE_DIR, "configs", "ensemble_config.json")

LABEL_COLS = ["toxic", "hate", "spam", "clean"]

MODEL_OPTIONS = {
    "Ensemble Soft Voting (Khuyên dùng - Active F1: 0.76)": "ensemble",
    "PhoBERT-base-v2 (Nhanh - Active F1: 0.75)": "phobert",
    "ViDeBERTa-base v2 (Active F1: 0.50)": "videberta",
}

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
def load_phobert(ckpt_path: str, th_path: str) -> PhoBERTToxicPredictor:
    return PhoBERTToxicPredictor(ckpt_path=ckpt_path, threshold_path=th_path)


@st.cache_resource(show_spinner="Đang nạp mô hình ViDeBERTa-base v2...")
def load_videberta(ckpt_path: str, th_path: str) -> ViDeBERTaToxicPredictor:
    return ViDeBERTaToxicPredictor(ckpt_path=ckpt_path, threshold_path=th_path)


@st.cache_resource(show_spinner="Đang nạp tổ hợp Ensemble (PhoBERT + ViDeBERTa v2)...")
def load_ensemble(
    pb_ckpt: str,
    pb_th: str,
    vd_ckpt: str,
    vd_th: str,
    ens_cfg: str,
) -> EnsembleToxicPredictor:
    pb = load_phobert(pb_ckpt, pb_th)
    vd = load_videberta(vd_ckpt, vd_th)
    return EnsembleToxicPredictor(
        phobert_predictor=pb,
        videberta_predictor=vd,
        config_path=ens_cfg,
    )


def prepare_text(raw_text: str, is_phobert: bool, use_preprocessing: bool = True) -> str:
    if use_preprocessing:
        return preprocess_text(raw_text, segment_words=is_phobert)
    cleaned = str(raw_text).strip()
    return cleaned if is_phobert else cleaned.replace("_", " ")


def enforce_clean_exclusivity(results: Dict) -> Dict:
    """Quy tắc hậu xử lý: Nếu đã phát hiện vi phạm (toxic/hate/spam) thì clean bắt buộc = 0."""
    has_violation = any(results[lbl]["predicted"] == 1 for lbl in ("toxic", "hate", "spam"))
    if has_violation:
        results["clean"]["predicted"] = 0
    return results


def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Cấu Hình Hệ Thống (v2)")
        selected_label = st.selectbox(
            "Chọn mô hình suy luận:",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
        )
        mode = MODEL_OPTIONS[selected_label]
        vd_ckpt, vd_th, is_vd_fallback = resolve_videberta_checkpoint()

        thresholds: Dict[str, float] = {}
        ens_meta: Dict = {}

        if mode == "phobert":
            ckpt_display = os.path.relpath(PHOBERT_CKPT, BASE_DIR).replace("\\", "/")
            if os.path.exists(PHOBERT_TH):
                with open(PHOBERT_TH, "r", encoding="utf-8") as f:
                    thresholds = json.load(f)
        elif mode == "videberta":
            ckpt_display = os.path.relpath(vd_ckpt, BASE_DIR).replace("\\", "/")
            if os.path.exists(vd_th):
                with open(vd_th, "r", encoding="utf-8") as f:
                    thresholds = json.load(f)
        else:
            pb_rel = os.path.relpath(PHOBERT_CKPT, BASE_DIR).replace("\\", "/")
            vd_rel = os.path.relpath(vd_ckpt, BASE_DIR).replace("\\", "/")
            ckpt_display = f"{pb_rel} + {vd_rel}"
            if os.path.exists(ENSEMBLE_CFG):
                with open(ENSEMBLE_CFG, "r", encoding="utf-8") as f:
                    ens_meta = json.load(f)
                thresholds = ens_meta.get("thresholds", {})

        st.markdown(f"**Thiết bị:** `{'CUDA' if torch.cuda.is_available() else 'CPU'}`")
        st.markdown(f"**Checkpoint:** `{ckpt_display}`")

        if mode == "ensemble" and ens_meta:
            a_pb = ens_meta.get("alpha_phobert", 0.55)
            a_vd = ens_meta.get("alpha_videberta", 0.45)
            st.info(
                f"**Trọng số Soft Voting:**\n"
                f"- PhoBERT-base-v2: `{a_pb:.2f}`\n"
                f"- ViDeBERTa-base v2: `{a_vd:.2f}`"
            )

        if mode in ("videberta", "ensemble") and is_vd_fallback:
            st.warning(
                "Đang dùng bản dự phòng `videberta_best.pt` (chưa có `videberta_v2_best.pt`). "
                "Nên dùng `videberta_v2_best.pt` hoặc chọn chế độ PhoBERT."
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
            st.error("Thiếu file cấu hình ngưỡng tối ưu.")

    return mode, use_preprocessing, vd_ckpt, vd_th


def render_single_prediction_tab(predictor, mode: str, use_preprocessing: bool) -> None:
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
        if mode == "ensemble":
            seg_text = prepare_text(user_input, is_phobert=True, use_preprocessing=use_preprocessing)
            plain_text = prepare_text(user_input, is_phobert=False, use_preprocessing=use_preprocessing)
            raw_results = predictor.predict(seg_text, plain_text, include_breakdown=True)
            prepared_display = f"PhoBERT: {seg_text}  |  ViDeBERTa: {plain_text}"
        elif mode == "phobert":
            prepared_display = prepare_text(user_input, is_phobert=True, use_preprocessing=use_preprocessing)
            raw_results = predictor.predict(prepared_display)
        else:
            prepared_display = prepare_text(user_input, is_phobert=False, use_preprocessing=use_preprocessing)
            raw_results = predictor.predict(prepared_display)

        results = enforce_clean_exclusivity(raw_results)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        is_toxic = results["toxic"]["predicted"] == 1
        is_hate = results["hate"]["predicted"] == 1
        is_spam = results["spam"]["predicted"] == 1
        is_clean = results["clean"]["predicted"] == 1 and not (is_toxic or is_hate or is_spam)

        st.write("---")
        st.write(f"### 📊 Kết Quả Đánh Giá *(Thời gian suy luận: {latency_ms:.1f} ms)*")
        st.caption(f"**Văn bản sau tiền xử lý:** `{prepared_display}`")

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

        if mode == "ensemble" and "_breakdown" in results:
            with st.expander("🔎 Chi tiết xác suất từng mô hình trong Ensemble (PhoBERT vs ViDeBERTa v2)", expanded=True):
                bd = results["_breakdown"]
                pb_probs = bd["phobert"]
                vd_probs = bd["videberta"]
                a_pb = float(bd.get("alpha_phobert", getattr(predictor, "alpha_phobert", 0.55)))
                a_vd = float(bd.get("alpha_videberta", getattr(predictor, "alpha_videberta", 0.45)))
                rows_bd = []
                for lbl in LABEL_COLS:
                    p_pb = float(pb_probs[lbl]["probability"]) if isinstance(pb_probs[lbl], dict) else float(pb_probs[lbl])
                    p_vd = float(vd_probs[lbl]["probability"]) if isinstance(vd_probs[lbl], dict) else float(vd_probs[lbl])
                    rows_bd.append(
                        {
                            "Nhãn": lbl.upper(),
                            f"PhoBERT (w={a_pb:.2f})": f"{p_pb * 100:.2f}%",
                            f"ViDeBERTa v2 (w={a_vd:.2f})": f"{p_vd * 100:.2f}%",
                            "Ensemble Soft Voting": f"{results[lbl]['probability'] * 100:.2f}%",
                            "Ngưỡng": f"{results[lbl]['threshold']:.2f}",
                            "Kết luận": "DƯƠNG (1)" if results[lbl]["predicted"] == 1 else "ÂM (0)",
                        }
                    )
                st.dataframe(pd.DataFrame(rows_bd), use_container_width=True, hide_index=True)

        st.write("#### 🖍️ Giải thích từ khóa nhạy cảm (Explainable AI):")
        rendered_html = highlight_toxic_words(user_input)
        st.markdown(
            f'<div style="background-color: #f8f9fa; color: #212529; padding: 14px; '
            f'border-radius: 8px; border: 1px solid #dee2e6; line-height: 1.7;">{rendered_html}</div>',
            unsafe_allow_html=True,
        )


def render_batch_charts(df_out: pd.DataFrame) -> None:
    """Hiển thị 2 biểu đồ thống kê trực quan cho kết quả phân loại CSV."""
    st.write("#### 📈 Biểu Đồ Thống Kê Phân Bố Kết Quả")
    col_bar, col_pie = st.columns(2)

    with col_bar:
        counts = [int(df_out[f"pred_{lbl}"].sum()) for lbl in LABEL_COLS]
        colors = ["#e74c3c", "#8e44ad", "#f39c12", "#27ae60"]
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        bars = ax.bar([l.upper() for l in LABEL_COLS], counts, color=colors, width=0.55)
        ax.set_title("Số lượng bình luận theo từng nhãn", fontsize=11, fontweight="bold")
        ax.set_ylabel("Số bình luận")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, max(counts + [1]) * 1.18)
        for bar, val in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(counts + [1]) * 0.02,
                f"{val:,}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_pie:
        n_violation = int(
            ((df_out["pred_toxic"] == 1) | (df_out["pred_hate"] == 1) | (df_out["pred_spam"] == 1)).sum()
        )
        n_clean = int(len(df_out) - n_violation)
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
        pie_vals = [n_clean, n_violation]
        pie_labels = [f"Sạch / An toàn ({n_clean:,})", f"Vi phạm ({n_violation:,})"]
        pie_colors = ["#2ecc71", "#e74c3c"]
        if sum(pie_vals) > 0:
            ax2.pie(
                pie_vals,
                labels=pie_labels,
                colors=pie_colors,
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"width": 0.45, "edgecolor": "white"},
                textprops={"fontsize": 9},
            )
        ax2.set_title("Tỷ lệ Bình luận Sạch vs Vi phạm", fontsize=11, fontweight="bold")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


def render_batch_csv_tab(predictor, mode: str, use_preprocessing: bool) -> None:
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
    text_col = st.selectbox(
        "Chọn cột chứa nội dung bình luận:",
        options=list(df_in.columns),
        index=list(df_in.columns).index(default_col),
    )
    max_rows = st.number_input("Số dòng tối đa xử lý:", min_value=1, max_value=len(df_in), value=min(len(df_in), 200))

    if st.button("🚀 Chạy phân loại hàng loạt", type="primary"):
        subset = df_in.head(int(max_rows))
        texts = subset[text_col].fillna("").astype(str).tolist()
        progress_bar = st.progress(0.0, text="Đang tiền xử lý và suy luận...")
        t0 = time.perf_counter()

        def cb(frac: float) -> None:
            clamped = min(max(float(frac), 0.0), 1.0)
            progress_bar.progress(clamped, text=f"Đang suy luận... {int(clamped * 100)}%")

        if mode == "ensemble":
            seg_texts = [prepare_text(t, is_phobert=True, use_preprocessing=use_preprocessing) for t in texts]
            plain_texts = [prepare_text(t, is_phobert=False, use_preprocessing=use_preprocessing) for t in texts]
            prepared_texts = plain_texts
            batch_results = predictor.predict_batch(
                seg_texts,
                plain_texts,
                batch_size=32,
                progress_callback=cb,
            )
        else:
            is_pb = mode == "phobert"
            prepared_texts = [prepare_text(t, is_phobert=is_pb, use_preprocessing=use_preprocessing) for t in texts]
            batch_results = predictor.predict_batch(
                prepared_texts,
                batch_size=32,
                progress_callback=cb,
            )

        elapsed = time.perf_counter() - t0
        progress_bar.progress(1.0, text=f"Hoàn tất trong {elapsed:.2f}s!")

        rows = []
        for raw_t, prep_t, res in zip(texts, prepared_texts, batch_results):
            res = enforce_clean_exclusivity(res)
            row = {"text_raw": raw_t, "text_prepared": prep_t}
            active = []
            for lbl in LABEL_COLS:
                row[f"prob_{lbl}"] = round(float(res[lbl]["probability"]), 4)
                row[f"pred_{lbl}"] = int(res[lbl]["predicted"])
                if res[lbl]["predicted"] == 1:
                    active.append(lbl)
            row["predicted_labels"] = ", ".join(active) if active else "none"
            rows.append(row)

        df_out = pd.DataFrame(rows)
        st.session_state["batch_df_out"] = df_out

    if "batch_df_out" in st.session_state:
        df_out = st.session_state["batch_df_out"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng mẫu đã chạy", f"{len(df_out):,}")
        c2.metric("Dự đoán TOXIC", f"{int(df_out['pred_toxic'].sum()):,}")
        c3.metric("Dự đoán HATE", f"{int(df_out['pred_hate'].sum()):,}")
        c4.metric("Dự đoán CLEAN", f"{int(df_out['pred_clean'].sum()):,}")

        render_batch_charts(df_out)

        filter_opt = st.radio(
            "Lọc bảng kết quả:",
            options=["Tất cả", "Chỉ bình luận vi phạm (Toxic/Hate/Spam)", "Chỉ bình luận sạch (Clean)"],
            horizontal=True,
        )
        if filter_opt.startswith("Chỉ bình luận vi phạm"):
            df_view = df_out[(df_out["pred_toxic"] == 1) | (df_out["pred_hate"] == 1) | (df_out["pred_spam"] == 1)]
        elif filter_opt.startswith("Chỉ bình luận sạch"):
            df_view = df_out[df_out["pred_clean"] == 1]
        else:
            df_view = df_out

        st.dataframe(df_view, use_container_width=True)
        csv_bytes = df_out.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button("📥 Tải xuống kết quả CSV", data=csv_bytes, file_name="predictions_v2.csv", mime="text/csv")


def main() -> None:
    st.set_page_config(page_title="Phát Hiện Bình Luận Độc Hại Tiếng Việt", page_icon="🛡️", layout="wide")
    st.title("🛡️ Hệ Thống Phát Hiện Bình Luận Độc Hại Đa Nhãn Tiếng Việt (v2)")
    st.caption("Hỗ trợ Ensemble Soft Voting (PhoBERT-base-v2 + ViDeBERTa-base v2), Explainable AI & Thống kê CSV trực quan.")

    mode, use_preprocessing, vd_ckpt, vd_th = render_sidebar()

    if mode in ("phobert", "ensemble") and not os.path.exists(PHOBERT_CKPT):
        st.error(f"Không tìm thấy trọng số PhoBERT tại `{PHOBERT_CKPT}`.")
        st.stop()
    if mode in ("videberta", "ensemble") and not os.path.exists(vd_ckpt):
        st.error(f"Không tìm thấy trọng số ViDeBERTa tại `{vd_ckpt}`.")
        st.stop()

    if mode == "phobert":
        predictor = load_phobert(PHOBERT_CKPT, PHOBERT_TH)
    elif mode == "videberta":
        predictor = load_videberta(vd_ckpt, vd_th)
    else:
        predictor = load_ensemble(PHOBERT_CKPT, PHOBERT_TH, vd_ckpt, vd_th, ENSEMBLE_CFG)

    tab_single, tab_batch = st.tabs(["💬 Kiểm thử đơn lẻ", "📂 Phân loại file CSV & Thống kê"])
    with tab_single:
        render_single_prediction_tab(predictor, mode, use_preprocessing)
    with tab_batch:
        render_batch_csv_tab(predictor, mode, use_preprocessing)


if __name__ == "__main__":
    main()
