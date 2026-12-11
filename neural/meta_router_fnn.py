"""
Module 2: Feedforward Neural Networks (FNN / MLP) for:
1. MetaRouterFNN: 12-feature calibrated confidence gatekeeper across all 4 tiers.
2. SemanticRerankerFNN: 6-feature pair reranker for ChromaDB cosine vector candidates.
3. ProactiveHealthFNN: 8-feature PC battery/RAM/CPU trend anomaly predictor.
"""

import os
import re
import math
import torch
import torch.nn as nn

from neural import WEIGHTS_DIR

META_ROUTER_PATH = os.path.join(WEIGHTS_DIR, "meta_router_fnn.pt")
RERANKER_PATH = os.path.join(WEIGHTS_DIR, "semantic_reranker_fnn.pt")
PROACTIVE_PATH = os.path.join(WEIGHTS_DIR, "proactive_health_fnn.pt")

ROUTE_NAMES = [
    "EXECUTE_OS_TOOL",
    "EXECUTE_VISION_CNN",
    "RETURN_RAG_MEMORY",
    "INVOKE_TIER4_SLM",
    "ASK_CLARIFICATION",
]

PROACTIVE_STATES = [
    "SILENT",
    "WARN_BATTERY_TREND",
    "WARN_RAM_PRESSURE",
    "SUGGEST_BREAK",
]


class MetaRouterFNN(nn.Module):
    """3-Layer Temperature-Calibrated Feedforward Gatekeeper over 12 system/NLU/RAG features."""

    def __init__(self, in_features: int = 12, num_routes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, num_routes),
        )
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.net(features)
        return torch.softmax(logits / self.temperature.clamp(min=0.15), dim=-1)


class SemanticRerankerFNN(nn.Module):
    """Feedforward Pair Reranker verifying ChromaDB cosine matches against false entity collisions."""

    def __init__(self, in_features: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, pair_features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(pair_features)).squeeze(-1)


class ProactiveHealthFNN(nn.Module):
    """Feedforward Neural Network predicting proactive companion health alerts from 8 PC metrics."""

    def __init__(self, in_features: int = 8, num_states: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, num_states),
        )

    def forward(self, telemetry: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(telemetry), dim=-1)


# ==================== FEATURE EXTRACTORS & SINGLETON LOADERS ====================

_META_ROUTER: MetaRouterFNN | None = None
_RERANKER: SemanticRerankerFNN | None = None
_PROACTIVE_NET: ProactiveHealthFNN | None = None

DISTINCT_ENTITIES = {
    "mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto", "moon",
    "india", "usa", "america", "uk", "china", "russia", "japan", "france", "germany", "canada",
    "maharashtra", "delhi", "punjab", "gujarat", "karnataka", "kerala", "bihar", "goa", "pune", "mumbai",
    "python", "javascript", "java", "c++", "docker", "git",
}


def _char_trigrams(s: str) -> set[str]:
    s = f"#{s.lower().strip()}#"
    if len(s) < 3:
        return {s}
    return {s[i : i + 3] for i in range(len(s) - 2)}


def compute_pair_rerank_features(query: str, candidate: str, cosine_distance: float) -> list[float]:
    """Build 6-D pair similarity feature vector for SemanticRerankerFNN."""
    q_clean = query.lower().strip().rstrip("?.!")
    c_clean = candidate.lower().strip().rstrip("?.!")

    stop = {
        "what", "is", "are", "the", "a", "an", "of", "in", "to", "for", "on", "at",
        "who", "where", "when", "why", "how", "tell", "me", "explain", "about", "please",
    }
    cos_sim = max(0.0, min(1.0, 1.0 - float(cosine_distance)))
    q_toks = set(re.findall(r"\w+", q_clean))
    c_toks = set(re.findall(r"\w+", c_clean))

    q_content = q_toks - stop
    c_content = c_toks - stop
    c_union = q_content | c_content
    content_jaccard = len(q_content & c_content) / len(c_union) if c_union else 0.0

    cand_recall = len(q_content & c_content) / len(c_content) if c_content else 0.0
    query_prec = len(q_content & c_content) / len(q_content) if q_content else 0.0
    min_content_cov = min(cand_recall, query_prec)

    q_tri = _char_trigrams(q_clean)
    c_tri = _char_trigrams(c_clean)
    tri_union = q_tri | c_tri
    tri_jaccard = len(q_tri & c_tri) / len(tri_union) if tri_union else 0.0

    q_ents = q_toks & DISTINCT_ENTITIES
    c_ents = c_toks & DISTINCT_ENTITIES
    entity_conflict = 1.0 if (q_ents and c_ents and q_ents != c_ents) else 0.0

    wh_words = {"who", "what", "where", "when", "why", "how"}
    q_wh = q_toks & wh_words
    c_wh = c_toks & wh_words
    wh_match = 1.0 if (q_wh == c_wh or not q_wh or not c_wh) else 0.0

    return [cos_sim, content_jaccard, tri_jaccard, min_content_cov, entity_conflict, wh_match]


def get_semantic_reranker() -> SemanticRerankerFNN | None:
    global _RERANKER
    if _RERANKER is None and os.path.exists(RERANKER_PATH):
        try:
            model = SemanticRerankerFNN()
            model.load_state_dict(torch.load(RERANKER_PATH, map_location="cpu", weights_only=True))
            model.eval()
            _RERANKER = model
        except Exception as e:
            print(f"[Reranker FNN Warning] {e}")
    return _RERANKER


def score_semantic_pair(query: str, candidate: str, cosine_distance: float) -> float:
    """Return neural reranker probability [0..1] that candidate genuinely answers query."""
    feats = compute_pair_rerank_features(query, candidate, cosine_distance)
    model = get_semantic_reranker()
    if model is not None:
        with torch.no_grad():
            t = torch.tensor([feats], dtype=torch.float32)
            return float(model(t).item())
    # Analytic fallback if weights not trained yet
    if feats[4] > 0.5:
        return 0.05
    return 0.5 * feats[0] + 0.3 * feats[1] + 0.2 * feats[2]


def get_meta_router() -> MetaRouterFNN | None:
    global _META_ROUTER
    if _META_ROUTER is None and os.path.exists(META_ROUTER_PATH):
        try:
            model = MetaRouterFNN()
            model.load_state_dict(torch.load(META_ROUTER_PATH, map_location="cpu", weights_only=True))
            model.eval()
            _META_ROUTER = model
        except Exception as e:
            print(f"[MetaRouter FNN Warning] {e}")
    return _META_ROUTER


def build_meta_router_features(
    user_text: str,
    nlu_pred: dict | None,
    rag_cos_sim: float = 0.0,
    rag_margin: float = 0.0,
    rerank_prob: float = 0.0,
) -> torch.Tensor:
    """Construct the 12-D input tensor for MetaRouterFNN."""
    low = user_text.lower().strip()
    tokens = low.split()
    has_wh = 1.0 if any(w in tokens for w in ("what", "who", "why", "how", "where", "when", "explain")) else 0.0
    has_multi = 1.0 if (" and then " in low or " after that " in low) else 0.0

    if nlu_pred and nlu_pred["intent"] != "OPEN_REASONING_QA":
        nlu_prob = nlu_pred["confidence"]
        nlu_ent = nlu_pred["entropy"]
        min_slot = nlu_pred["min_slot_prob"]
        slots_ok = 1.0 if nlu_pred["slots_complete"] else 0.0
        is_vis = 1.0 if nlu_pred["intent"] in ("CLICK_ELEMENT", "MOVE_CURSOR") else 0.0
        known_r = nlu_pred["known_ratio"]
    else:
        nlu_prob = 0.1
        nlu_ent = 0.9
        min_slot = 0.1
        slots_ok = 0.0
        is_vis = 0.0
        known_r = nlu_pred["known_ratio"] if nlu_pred else 0.0

    len_norm = min(1.0, len(tokens) / 25.0)
    vec = [
        nlu_prob, nlu_ent, min_slot, slots_ok, is_vis,
        rag_cos_sim, rag_margin, rerank_prob,
        len_norm, known_r, has_wh, has_multi,
    ]
    return torch.tensor([vec], dtype=torch.float32)


def get_proactive_fnn() -> ProactiveHealthFNN | None:
    global _PROACTIVE_NET
    if _PROACTIVE_NET is None and os.path.exists(PROACTIVE_PATH):
        try:
            model = ProactiveHealthFNN()
            model.load_state_dict(torch.load(PROACTIVE_PATH, map_location="cpu", weights_only=True))
            model.eval()
            _PROACTIVE_NET = model
        except Exception as e:
            print(f"[Proactive FNN Warning] {e}")
    return _PROACTIVE_NET
