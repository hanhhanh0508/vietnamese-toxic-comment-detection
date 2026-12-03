import json
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


class PhoBERTMultiLabelClassifier(nn.Module):
    """Kiến trúc PhoBERT-base-v2 + Mean Pooling khớp 100% với notebook 04_finetune_phobert.ipynb."""

    def __init__(self, model_name: str = "vinai/phobert-base-v2", num_classes: int = 4, dropout_rate: float = 0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        return self.classifier(self.dropout(mean_pooled))


class PhoBERTToxicPredictor:
    def __init__(
        self,
        ckpt_path: str = "checkpoints/phobert_best.pt",
        threshold_path: str = "configs/phobert_thresholds.json",
        model_name: str = "vinai/phobert-base-v2",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_cols = ["toxic", "hate", "spam", "clean"]

        with open(threshold_path, "r", encoding="utf-8") as f:
            th_dict = json.load(f)
        self.thresholds = [float(th_dict.get(col, 0.5)) for col in self.label_cols]

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.model = PhoBERTMultiLabelClassifier(
            model_name=model_name, num_classes=len(self.label_cols)
        ).to(self.device).float()

        state_dict = torch.load(ckpt_path, map_location=self.device)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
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

    def predict(self, segmented_text: str) -> dict:
        inputs = self.tokenizer(
            str(segmented_text).strip(),
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            probs = torch.sigmoid(logits).squeeze(0).cpu().tolist()

        return self._format_probs(probs)

    def predict_batch(self, segmented_texts: list[str], batch_size: int = 32, progress_callback=None) -> list[dict]:
        """Suy luận hàng loạt danh sách văn bản đã tách từ."""
        results_list: list[dict] = []
        total = len(segmented_texts)
        if total == 0:
            return results_list

        for start in range(0, total, batch_size):
            chunk = [str(t).strip() for t in segmented_texts[start : start + batch_size]]
            inputs = self.tokenizer(
                chunk,
                truncation=True,
                max_length=128,
                padding="max_length",
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
                probs_batch = torch.sigmoid(logits).cpu().tolist()
            for probs in probs_batch:
                results_list.append(self._format_probs(probs))
            if progress_callback is not None:
                progress_callback(min((start + len(chunk)) / total, 1.0))

        return results_list