import json
import os
from typing import Dict, List, Optional

from src.predict_phobert import PhoBERTToxicPredictor
from src.predict_videberta import ViDeBERTaToxicPredictor

LABEL_COLS = ["toxic", "hate", "spam", "clean"]


class EnsembleToxicPredictor:
    """Soft-Voting Ensemble combining PhoBERT-base-v2 and ViDeBERTa-base v2."""

    def __init__(
        self,
        phobert_predictor: Optional[PhoBERTToxicPredictor] = None,
        videberta_predictor: Optional[ViDeBERTaToxicPredictor] = None,
        config_path: str = "configs/ensemble_config.json",
    ):
        self.phobert = phobert_predictor or PhoBERTToxicPredictor()
        self.videberta = videberta_predictor or ViDeBERTaToxicPredictor()

        self.alpha_phobert = 0.55
        self.alpha_videberta = 0.45
        self.thresholds: Dict[str, float] = {
            "toxic": 0.40,
            "hate": 0.40,
            "spam": 0.50,
            "clean": 0.55,
        }
        if config_path and os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.alpha_phobert = float(cfg.get("alpha_phobert", self.alpha_phobert))
            self.alpha_videberta = float(cfg.get("alpha_videberta", 1.0 - self.alpha_phobert))
            if "thresholds" in cfg:
                self.thresholds = {col: float(cfg["thresholds"].get(col, 0.5)) for col in LABEL_COLS}

    def _blend_single(self, pb_res: Dict, vd_res: Dict, include_breakdown: bool = False) -> Dict:
        blended: Dict = {}
        for col in LABEL_COLS:
            p_pb = float(pb_res[col]["probability"])
            p_vd = float(vd_res[col]["probability"])
            p_ens = round(self.alpha_phobert * p_pb + self.alpha_videberta * p_vd, 4)
            th = float(self.thresholds.get(col, 0.5))
            blended[col] = {
                "probability": p_ens,
                "threshold": th,
                "predicted": int(p_ens >= th),
            }
        if include_breakdown:
            blended["_breakdown"] = {
                "phobert": {c: float(pb_res[c]["probability"]) for c in LABEL_COLS},
                "videberta": {c: float(vd_res[c]["probability"]) for c in LABEL_COLS},
            }
        return blended

    def predict(
        self,
        segmented_text: str,
        plain_text: str,
        include_breakdown: bool = False,
    ) -> Dict:
        pb_res = self.phobert.predict(segmented_text)
        vd_res = self.videberta.predict(plain_text)
        return self._blend_single(pb_res, vd_res, include_breakdown=include_breakdown)

    def predict_batch(
        self,
        segmented_texts: List[str],
        plain_texts: List[str],
        batch_size: int = 32,
        progress_callback=None,
    ) -> List[Dict]:
        total = len(segmented_texts)
        if total == 0:
            return []

        def pb_cb(frac: float):
            if progress_callback is not None:
                progress_callback(min(max(float(frac), 0.0), 1.0) * 0.5)

        def vd_cb(frac: float):
            if progress_callback is not None:
                progress_callback(0.5 + min(max(float(frac), 0.0), 1.0) * 0.5)

        pb_list = self.phobert.predict_batch(segmented_texts, batch_size=batch_size, progress_callback=pb_cb)
        vd_list = self.videberta.predict_batch(plain_texts, batch_size=batch_size, progress_callback=vd_cb)
        return [self._blend_single(pb_r, vd_r) for pb_r, vd_r in zip(pb_list, vd_list)]
