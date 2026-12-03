import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.transformer_model import MultiLabelTransformer


class ViDeBERTaToxicPredictor:
    def __init__(
        self,
        ckpt_path: str = "checkpoints/videberta_weighted_best.pt",
        threshold_path: str = "configs/videberta_thresholds.json",
        model_name: str = "Fsoft-AIC/videberta-base"
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_cols = ["toxic", "hate", "spam", "clean"]

        with open(threshold_path, "r", encoding="utf-8") as f:
            th_dict = json.load(f)
        self.thresholds = [float(th_dict.get(col, 0.5)) for col in self.label_cols]

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Nạp checkpoint để kiểm tra kiến trúc thực tế bên trong file .pt
        state_dict = torch.load(ckpt_path, map_location=self.device)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        # Tự động chọn đúng class tương ứng với keys trong checkpoint
        if any(k.startswith("encoder.") for k in state_dict.keys()):
            self.is_custom_model = True
            self.model = MultiLabelTransformer(
                model_name=model_name, num_classes=len(self.label_cols)
            ).to(self.device).float()
        else:
            self.is_custom_model = False
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=len(self.label_cols)
            ).to(self.device).float()

        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def _format_probs(self, probs: list) -> dict:
        results = {}
        for label, prob, th in zip(self.label_cols, probs, self.thresholds):
            results[label] = {
                "probability": round(float(prob), 4),
                "threshold": th,
                "predicted": int(prob >= th),
            }
        return results

    def predict(self, text: str) -> dict:
        clean_text = str(text).replace("_", " ").strip()
        inputs = self.tokenizer(
            clean_text,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            if self.is_custom_model:
                logits = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"]
                )
            else:
                logits = self.model(**inputs).logits
            probs = torch.sigmoid(logits).squeeze(0).cpu().tolist()

        return self._format_probs(probs)

    def predict_batch(self, texts: list[str], batch_size: int = 32, progress_callback=None) -> list[dict]:
        """Suy luận hàng loạt danh sách bình luận tự nhiên cho ViDeBERTa."""
        results_list: list[dict] = []
        total = len(texts)
        if total == 0:
            return results_list

        for start in range(0, total, batch_size):
            chunk = [str(t).replace("_", " ").strip() for t in texts[start : start + batch_size]]
            inputs = self.tokenizer(
                chunk,
                truncation=True,
                max_length=128,
                padding="max_length",
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                if self.is_custom_model:
                    logits = self.model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                    )
                else:
                    logits = self.model(**inputs).logits
                probs_batch = torch.sigmoid(logits).cpu().tolist()
            for probs in probs_batch:
                results_list.append(self._format_probs(probs))
            if progress_callback is not None:
                progress_callback(min((start + len(chunk)) / total, 1.0))

        return results_list