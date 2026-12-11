"""
Module 3: Computer Vision with 2D-CNN (UIRegionCNN) & Multimodal Box-Text Scorer (VisualGroundingFNN).
Classifies desktop UI control patches (buttons, inputs, icons, links, media cards) and fuses
spatial CNN confidence with OCR sequence similarity for accurate screen clicking and hovering.
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from difflib import SequenceMatcher

from neural import WEIGHTS_DIR

UI_CNN_PATH = os.path.join(WEIGHTS_DIR, "ui_region_cnn.pt")
VISION_FNN_PATH = os.path.join(WEIGHTS_DIR, "visual_grounding_fnn.pt")

UI_CONTROL_CLASSES = [
    "BUTTON",
    "INPUT_FIELD",
    "ICON_CONTROL",
    "LINK_TEXT",
    "MEDIA_CARD",
    "PLAIN_TEXT",
]


class UIRegionCNN(nn.Module):
    """Lightweight 2D-CNN classifying (3, 32, 96) screen patches into 6 desktop UI widget types."""

    def __init__(self, num_classes: int = len(UI_CONTROL_CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.MaxPool2d(2),  # -> (24, 16, 48)
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.MaxPool2d(2),  # -> (48, 8, 24)
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, img_patch: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(img_patch))


class VisualGroundingFNN(nn.Module):
    """Multimodal FNN scoring each screen UI candidate against the user's target phrase."""

    def __init__(self, num_ui_classes: int = len(UI_CONTROL_CLASSES)):
        super().__init__()
        self.cls_emb = nn.Embedding(num_ui_classes, 8)
        # 6 scalar features: [substr_match, char_sim, token_overlap, ocr_conf, ui_clickable_prob, norm_pos_prior] + 8 cls_emb
        self.scorer = nn.Sequential(
            nn.Linear(14, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, scalar_feats: torch.Tensor, ui_cls_id: torch.Tensor) -> torch.Tensor:
        x = torch.cat([scalar_feats, self.cls_emb(ui_cls_id)], dim=-1)
        return torch.sigmoid(self.scorer(x)).squeeze(-1)


_UI_CNN: UIRegionCNN | None = None
_VISION_FNN: VisualGroundingFNN | None = None


def get_ui_cnn() -> UIRegionCNN | None:
    global _UI_CNN
    if _UI_CNN is None and os.path.exists(UI_CNN_PATH):
        try:
            m = UIRegionCNN()
            m.load_state_dict(torch.load(UI_CNN_PATH, map_location="cpu", weights_only=True))
            m.eval()
            _UI_CNN = m
        except Exception as e:
            print(f"[Vision CNN Warning] {e}")
    return _UI_CNN


def get_vision_fnn() -> VisualGroundingFNN | None:
    global _VISION_FNN
    if _VISION_FNN is None and os.path.exists(VISION_FNN_PATH):
        try:
            m = VisualGroundingFNN()
            m.load_state_dict(torch.load(VISION_FNN_PATH, map_location="cpu", weights_only=True))
            m.eval()
            _VISION_FNN = m
        except Exception as e:
            print(f"[Vision FNN Warning] {e}")
    return _VISION_FNN


def classify_screen_patch(screen_rgb: np.ndarray | None, bbox: list[list[int]]) -> tuple[int, float]:
    """Extract padded UI patch around OCR bbox and run 2D-CNN widget classification."""
    cnn = get_ui_cnn()
    if cnn is None or screen_rgb is None or screen_rgb.size == 0:
        return 0, 0.75  # Default BUTTON prior

    h_img, w_img = screen_rgb.shape[:2]
    x1 = max(0, min(pt[0] for pt in bbox) - 8)
    y1 = max(0, min(pt[1] for pt in bbox) - 6)
    x2 = min(w_img, max(pt[0] for pt in bbox) + 8)
    y2 = min(h_img, max(pt[1] for pt in bbox) + 6)

    if x2 - x1 < 4 or y2 - y1 < 4:
        return 5, 0.4

    crop = screen_rgb[y1:y2, x1:x2]
    resized = cv2.resize(crop, (96, 32), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    with torch.no_grad():
        logits = cnn(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        cls_id = int(probs.argmax().item())
        # Clickable probability = sum of BUTTON + INPUT_FIELD + ICON_CONTROL + LINK_TEXT + MEDIA_CARD
        clickable_prob = float(probs[:5].sum().item())
    return cls_id, clickable_prob


def rank_screen_candidates(
    target_text: str,
    ocr_results: list[tuple],
    screen_rgb: np.ndarray | None = None,
    screen_size: tuple[int, int] = (1920, 1080),
) -> tuple[list[list[int]], str, float, str] | None:
    """Rank all OCR + CNN screen candidates using UIRegionCNN + VisualGroundingFNN."""
    if not ocr_results:
        return None

    target_clean = target_text.lower().strip()
    for suffix in (" button", " link", " tab", " icon", " field"):
        if target_clean.endswith(suffix) and len(target_clean) > len(suffix) + 1:
            target_clean = target_clean[: -len(suffix)].strip()

    t_tokens = set(target_clean.split())
    fnn = get_vision_fnn()
    w_scr, h_scr = max(1, screen_size[0]), max(1, screen_size[1])

    scalar_rows = []
    cls_ids = []
    valid_items = []

    for bbox, text, prob in ocr_results:
        txt_clean = text.lower().strip()
        if not txt_clean:
            continue

        substr = 1.0 if (target_clean in txt_clean or txt_clean in target_clean) else 0.0
        char_sim = SequenceMatcher(None, target_clean, txt_clean).ratio()
        if substr < 0.5 and char_sim < 0.52:
            continue

        c_tokens = set(txt_clean.split())
        tok_overlap = len(t_tokens & c_tokens) / max(1, len(t_tokens))
        cls_id, clickable_prob = classify_screen_patch(screen_rgb, bbox)

        cx = (bbox[0][0] + bbox[2][0]) / 2.0
        cy = (bbox[0][1] + bbox[2][1]) / 2.0
        pos_prior = 1.0 - 0.15 * abs((cy / h_scr) - 0.45)

        scalar_rows.append([substr, char_sim, tok_overlap, float(prob), clickable_prob, pos_prior])
        cls_ids.append(cls_id)
        valid_items.append((bbox, text, cls_id))

    if not valid_items:
        return None

    if fnn is not None:
        with torch.no_grad():
            s_t = torch.tensor(scalar_rows, dtype=torch.float32)
            c_t = torch.tensor(cls_ids, dtype=torch.long)
            scores = fnn(s_t, c_t).tolist()
    else:
        scores = [
            0.45 * r[0] + 0.30 * r[1] + 0.15 * r[2] + 0.10 * r[4]
            for r in scalar_rows
        ]

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_score < 0.42:
        return None

    best_bbox, best_text, best_cls = valid_items[best_idx]
    return best_bbox, best_text, best_score, UI_CONTROL_CLASSES[best_cls]
