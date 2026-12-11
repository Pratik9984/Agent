"""
Unified Deep Learning Trainer for Baburao 2.0 (`neural/train_all.py`).
Generates structured datasets and trains all custom PyTorch neural modules on CPU:
1. DualHeadDesktopNLU (CharCNN + Transformer + BiGRU + FNN Intent + BIO Slot Heads)
2. MathASTRecursiveNet (Binary Tree-LSTM Recursive Neural Network / RvNN)
3. MetaRouterFNN (12-D Calibrated Gatekeeper MLP)
4. SemanticRerankerFNN (6-D Pair Verification MLP)
5. ProactiveHealthFNN (8-D PC Telemetry Anomaly MLP)
6. UIRegionCNN (2D-CNN UI Widget Classifier) + VisualGroundingFNN (Multimodal Scorer)
7. StreamingVAD_RNN (GRU RNN) + WakeWordConvGRU (1D-CNN+BiGRU) + SpeakerTDNN (1D-CNN)
8. Clean SQLite + Cosine ChromaDB Q&A Seed + Tier 2 TransformerClassifier
"""

import os
import sys
import json
import random
import sqlite3
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from neural import WEIGHTS_DIR
from neural.nlu_model import (
    DualHeadDesktopNLU,
    MathASTRecursiveNet,
    INTENT_TO_IDX,
    SLOT_TO_IDX,
    INTENT_LABELS,
    SLOT_LABELS,
    NLU_MODEL_PATH,
    RVNN_MODEL_PATH,
    tokenize_for_nlu,
    encode_chars,
)
from neural.meta_router_fnn import (
    MetaRouterFNN,
    SemanticRerankerFNN,
    ProactiveHealthFNN,
    META_ROUTER_PATH,
    RERANKER_PATH,
    PROACTIVE_PATH,
)
from neural.vision_grounder import (
    UIRegionCNN,
    VisualGroundingFNN,
    UI_CNN_PATH,
    VISION_FNN_PATH,
)
from neural.audio_models import (
    StreamingVAD_RNN,
    WakeWordConvGRU,
    SpeakerTDNN,
    VAD_RNN_PATH,
    WAKEWORD_PATH,
    SPEAKER_TDNN_PATH,
)


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==================== 1. DUAL-HEAD NLU DATASET & TRAINER ====================

def _tag_phrase(prefix_toks: list[str], span_toks: list[str], tag_name: str, suffix_toks: list[str] = None):
    suffix_toks = suffix_toks or []
    tokens = prefix_toks + span_toks + suffix_toks
    slots = ["O"] * len(prefix_toks)
    if span_toks:
        slots.append(f"B-{tag_name}")
        slots.extend([f"I-{tag_name}"] * (len(span_toks) - 1))
    slots.extend(["O"] * len(suffix_toks))
    return tokens, slots


def build_nlu_samples() -> list[tuple[list[str], list[str], str]]:
    """Generate diverse BIO-annotated utterances across all 24 conversational & OS intents."""
    samples = []

    # 0. CONVERSATIONAL & IDENTITY INTENTS (handled instantly by CharCNN + Transformer NLU)
    for g in [
        ["hello"], ["hi"], ["hii"], ["hiii"], ["hey"], ["heyy"], ["helloo"], ["yo"], ["wassup"], ["sup"],
        ["namaste"], ["namaskar"], ["good", "morning"], ["good", "afternoon"], ["good", "evening"],
        ["hi", "baburao"], ["hello", "baburao"], ["hey", "baburao"], ["hii", "baburao"],
    ]:
        samples.append((g, ["O"] * len(g), "GREETING"))

    for st in [
        ["how", "are", "you"], ["how", "r", "u"], ["how", "are", "you", "doing"],
        ["whats", "up"], ["what's", "up"], ["are", "you", "online"], ["how", "is", "it", "going"],
    ]:
        samples.append((st, ["O"] * len(st), "SMALLTALK_STATUS"))

    for bi in [
        ["who", "are", "you"], ["who", "r", "u"], ["what", "is", "your", "name"],
        ["whats", "ur", "name"], ["tell", "me", "your", "name"], ["introduce", "yourself"],
    ]:
        samples.append((bi, ["O"] * len(bi), "BOT_IDENTITY"))

    for ui in [
        ["who", "am", "i"], ["what", "is", "my", "name"], ["do", "you", "know", "my", "name"], ["my", "name"],
    ]:
        samples.append((ui, ["O"] * len(ui), "USER_IDENTITY"))

    for ci in [
        ["who", "made", "you"], ["who", "created", "you"], ["who", "built", "you"], ["who", "is", "your", "creator"],
    ]:
        samples.append((ci, ["O"] * len(ci), "CREATOR_IDENTITY"))

    for cap in [
        ["what", "can", "you", "do"], ["what", "can", "u", "do"], ["show", "your", "capabilities"], ["help", "me"],
    ]:
        samples.append((cap, ["O"] * len(cap), "BOT_CAPABILITIES"))

    # 1. SET_VOLUME
    for lvl in ["0", "15", "25", "37", "50", "65", "75", "85", "95", "100"]:
        for pre in [["set", "volume", "to"], ["change", "sound", "to"], ["set", "master", "volume"], ["put", "audio", "at"], ["volume", "level"]]:
            t, s = _tag_phrase(pre, [lvl], "LEVEL")
            samples.append((t, s, "SET_VOLUME"))

    # 2. ADJUST_VOLUME
    for d in ["up", "higher", "louder", "increase"]:
        for pre in [["turn", "volume"], ["make", "sound"], ["please", "bring", "audio"], ["volume"]]:
            t, s = _tag_phrase(pre, [d], "DIRECTION")
            samples.append((t, s, "ADJUST_VOLUME"))
    for d in ["down", "lower", "quieter", "decrease", "reduce"]:
        for pre in [["turn", "volume"], ["make", "sound"], ["please", "bring", "audio"], ["volume"]]:
            t, s = _tag_phrase(pre, [d], "DIRECTION")
            samples.append((t, s, "ADJUST_VOLUME"))
    samples.append((["आवाज", "वाढवा"], ["O", "B-DIRECTION"], "ADJUST_VOLUME"))
    samples.append((["आवाज", "कमी", "करा"], ["O", "B-DIRECTION", "O"], "ADJUST_VOLUME"))

    # 3. MUTE_AUDIO
    for p in [["mute"], ["mute", "the", "system"], ["silence", "audio"], ["mute", "sound"], ["unmute"], ["unmute", "speaker"], ["आवाज", "बंद", "करा"]]:
        samples.append((p, ["O"] * len(p), "MUTE_AUDIO"))

    # 4. SET_BRIGHTNESS & ADJUST_BRIGHTNESS
    for lvl in ["10", "20", "35", "50", "68", "80", "90", "100"]:
        for pre in [["set", "brightness", "to"], ["set", "screen", "brightness", "to"], ["display", "brightness"], ["change", "brightness", "level", "to"]]:
            t, s = _tag_phrase(pre, [lvl], "LEVEL")
            samples.append((t, s, "SET_BRIGHTNESS"))
    for d in ["up", "higher", "brighter", "down", "lower", "darker"]:
        for pre in [["turn", "brightness"], ["make", "screen"], ["adjust", "display", "brightness"], ["brightness"]]:
            t, s = _tag_phrase(pre, [d], "DIRECTION")
            samples.append((t, s, "ADJUST_BRIGHTNESS"))

    # 5. OPEN_APP (including phonetic variants)
    apps = [
        ["chrome"], ["google", "chrome"], ["brave"], ["brave", "browser"], ["notepad"],
        ["calculator"], ["calc"], ["paint"], ["settings"], ["windows", "settings"],
        ["file", "explorer"], ["task", "manager"], ["powershell"], ["cmd"], ["vs", "code"], ["youtube"], ["github"],
    ]
    for app in apps:
        for verb in [["open"], ["launch"], ["start"], ["please", "open"], ["can", "you", "launch"], ["opon"], ["opan"]]:
            t, s = _tag_phrase(verb, app, "APP")
            samples.append((t, s, "OPEN_APP"))

    # 6. CLOSE_WINDOW & LIST_WINDOWS
    for p in [["close", "window"], ["close", "active", "window"], ["close", "this", "app"], ["shut", "current", "window"]]:
        samples.append((p, ["O"] * len(p), "CLOSE_WINDOW"))
    for p in [["list", "open", "windows"], ["show", "active", "windows"], ["what", "windows", "are", "open"], ["show", "running", "applications"]]:
        samples.append((p, ["O"] * len(p), "LIST_WINDOWS"))

    # 7. TOGGLE_RADIO
    radios = [["wifi"], ["wi-fi"], ["bluetooth"], ["night", "light"], ["battery", "saver"], ["power", "saver"]]
    for rad in radios:
        for st in ["on", "off"]:
            for verb in [["turn"], ["switch"]]:
                toks = verb + [st] + rad
                sl = ["O"] * len(verb) + ["B-STATE", f"B-RADIO"] + [f"I-RADIO"] * (len(rad) - 1)
                samples.append((toks, sl, "TOGGLE_RADIO"))
                toks2 = verb + rad + [st]
                sl2 = ["O"] * len(verb) + ["B-RADIO"] + ["I-RADIO"] * (len(rad) - 1) + ["B-STATE"]
                samples.append((toks2, sl2, "TOGGLE_RADIO"))
        samples.append((["enable"] + rad, ["B-STATE", "B-RADIO"] + ["I-RADIO"] * (len(rad) - 1), "TOGGLE_RADIO"))
        samples.append((["disable"] + rad, ["B-STATE", "B-RADIO"] + ["I-RADIO"] * (len(rad) - 1), "TOGGLE_RADIO"))

    # 8. TAKE_SCREENSHOT
    for p in [["take", "screenshot"], ["take", "a", "screenshot"], ["capture", "my", "screen"], ["snap", "display"], ["स्क्रीनशॉट", "घ्या"]]:
        samples.append((p, ["O"] * len(p), "TAKE_SCREENSHOT"))

    # 9. CLICK_ELEMENT & MOVE_CURSOR & SCROLL_SCREEN
    targets = [["login", "button"], ["submit"], ["sign", "in"], ["search", "bar"], ["first", "video"], ["first", "song"], ["next"], ["settings"], ["save"]]
    for tgt in targets:
        for pre in [["click"], ["click", "on"], ["tap", "on"], ["press", "the"]]:
            t, s = _tag_phrase(pre, tgt, "TARGET")
            samples.append((t, s, "CLICK_ELEMENT"))
        for pre in [["move", "cursor", "to"], ["hover", "over"], ["hover", "on"], ["point", "mouse", "at"]]:
            t, s = _tag_phrase(pre, tgt, "TARGET")
            samples.append((t, s, "MOVE_CURSOR"))
    for d in ["up", "down"]:
        for pre in [["scroll"], ["scroll", "the", "page"], ["scroll", "mouse"], ["page"]]:
            t, s = _tag_phrase(pre, [d], "DIRECTION")
            samples.append((t, s, "SCROLL_SCREEN"))

    # 10. PLAY_MEDIA & MEDIA_CONTROL
    queries = [["lofi", "beats"], ["marathi", "songs"], ["coding", "music"], ["relaxing", "piano"], ["hindi", "melody"]]
    for q in queries:
        t, s = _tag_phrase(["play"], q, "QUERY")
        samples.append((t, s, "PLAY_MEDIA"))
        t2, s2 = _tag_phrase(["play"], q, "QUERY", ["on", "youtube"])
        samples.append((t2, s2, "PLAY_MEDIA"))
    for p in [["pause", "music"], ["resume", "song"], ["next", "song"], ["skip", "song"], ["previous", "song"], ["stop", "music"]]:
        samples.append((p, ["O"] * len(p), "MEDIA_CONTROL"))

    # 11. QUERY_BATTERY & QUERY_TIME_DATE
    for p in [["what", "is", "battery", "percentage"], ["check", "battery", "level"], ["battery", "status"], ["how", "much", "battery", "is", "left"]]:
        samples.append((p, ["O"] * len(p), "QUERY_BATTERY"))
    for p in [["what", "time", "is", "it"], ["tell", "me", "current", "time"], ["what", "is", "today's", "date"], ["current", "date"]]:
        samples.append((p, ["O"] * len(p), "QUERY_TIME_DATE"))
    for loc in ["tokyo", "london", "new", "india", "paris", "sydney"]:
        t, s = _tag_phrase(["what", "is", "the", "time", "in"], [loc], "LOCATION")
        samples.append((t, s, "QUERY_TIME_DATE"))

    # 12. OPEN_REASONING_QA (Diverse Question Structures + <UNK> Word-Dropout Generalization)
    open_qa = [
        "explain quantum entanglement in simple terms",
        "write a python function for binary search",
        "who is the prime minister of india",
        "who is the president of united states",
        "who invented linux",
        "who invented telephone and electricity",
        "who discovered penicillin and gravity",
        "who founded microsoft and apple",
        "who wrote romeo and juliet",
        "what is the capital of australia",
        "what is the tallest mountain in the world",
        "what is the difference between list and tuple in python",
        "how do pune dams manage monsoon water",
        "solve quadratic equation x^2 - 5x + 6 = 0",
        "summarize the main advantages of transformers over rnn",
        "what is newton's second law of motion",
        "explain global interpreter lock in cpython",
        "how does photosynthesis work in plants",
        "write an email to my professor asking for project feedback",
        "compare tcp and udp networking protocols",
        "what are the districts of maharashtra",
        "who is the home minister of india",
        "explain backpropagation and gradient descent",
        "what is vedic astrology and sade sati",
        "tell me a short motivational quote for coding",
        "how to optimize sql database indexes",
        "why is the sky blue during daytime",
        "when did india gain independence",
        "where is the great barrier reef located",
        "meaning of courage in marathi",
        "how does a convolutional neural network work",
        "what causes earthquakes and tsunamis",
    ]
    for q in open_qa * 5:
        toks = tokenize_for_nlu(q)
        samples.append((toks, ["O"] * len(toks), "OPEN_REASONING_QA"))

    random.shuffle(samples)
    return samples


def train_dual_head_nlu():
    print("\n[1/8] Training DualHeadDesktopNLU (CharCNN + Transformer + BiGRU + FNN/Slot Heads)...")
    samples = build_nlu_samples()
    max_len = 40

    word_to_idx = {"<PAD>": 0, "<UNK>": 1}
    for toks, _, _ in samples:
        for w in toks:
            if w not in word_to_idx:
                word_to_idx[w] = len(word_to_idx)

    # Inject synthetic <UNK>-masked open-domain questions so token ID 1 (<UNK>) strongly learns OPEN_REASONING_QA!
    unk_frames = [
        (["who", "<UNK>", "<UNK>"], "foxjz lnxpq"),
        (["who", "is", "<UNK>", "of", "<UNK>"], "prsdnt kznia"),
        (["who", "was", "the", "<UNK>", "of", "<UNK>"], "fndr zyxwv"),
        (["what", "is", "<UNK>"], "blckchn"),
        (["what", "is", "the", "<UNK>", "of", "<UNK>"], "cptl astrlia"),
        (["what", "are", "<UNK>", "and", "<UNK>"], "qntm prtcls"),
        (["how", "does", "<UNK>", "work"], "trnsfrmr"),
        (["how", "to", "<UNK>", "in", "<UNK>"], "cmpl rstlng"),
        (["why", "do", "<UNK>", "<UNK>"], "strs shne"),
        (["where", "is", "<UNK>", "<UNK>"], "mchu pcchu"),
        (["when", "was", "<UNK>", "<UNK>"], "lnx crtd"),
        (["explain", "<UNK>", "<UNK>"], "grdt dscnt"),
        (["tell", "me", "about", "<UNK>"], "astrnmy"),
        (["meaning", "of", "<UNK>", "in", "marathi"], "tlphn"),
    ]

    W_list, C_list, M_list, Y_i, Y_s = [], [], [], [], []
    for toks, slots, intent in samples:
        toks = toks[:max_len]
        slots = slots[:max_len]
        T = len(toks)
        w_ids = [word_to_idx[w] for w in toks] + [0] * (max_len - T)
        m_ids = [True] * T + [False] * (max_len - T)
        c_ids = encode_chars(toks, max_len=max_len)
        s_ids = [SLOT_TO_IDX[s] for s in slots] + [-100] * (max_len - T)

        W_list.append(w_ids)
        C_list.append(c_ids)
        M_list.append(m_ids)
        Y_i.append(INTENT_TO_IDX[intent])
        Y_s.append(s_ids)

    for frame_toks, rand_words_hint in unk_frames * 14:
        T = len(frame_toks)
        w_ids = [1 if w == "<UNK>" else word_to_idx.get(w, 1) for w in frame_toks] + [0] * (max_len - T)
        # Random unseen character strings for <UNK> positions so CharCNN also learns open-domain neutrality
        synth_toks = [
            "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=random.randint(4, 9))) if w == "<UNK>" else w
            for w in frame_toks
        ]
        c_ids = encode_chars(synth_toks, max_len=max_len)
        m_ids = [True] * T + [False] * (max_len - T)
        s_ids = [SLOT_TO_IDX["O"]] * T + [-100] * (max_len - T)

        W_list.append(w_ids)
        C_list.append(c_ids)
        M_list.append(m_ids)
        Y_i.append(INTENT_TO_IDX["OPEN_REASONING_QA"])
        Y_s.append(s_ids)

    ds = TensorDataset(
        torch.tensor(W_list, dtype=torch.long),
        torch.tensor(C_list, dtype=torch.long),
        torch.tensor(M_list, dtype=torch.bool),
        torch.tensor(Y_i, dtype=torch.long),
        torch.tensor(Y_s, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    model = DualHeadDesktopNLU(
        vocab_size=len(word_to_idx),
        num_intents=len(INTENT_LABELS),
        num_slots=len(SLOT_LABELS),
        max_len=max_len,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)

    model.train()
    for epoch in range(22):
        total_loss = 0.0
        correct_i, total_i = 0, 0
        for wb, cb, mb, yi, ys in loader:
            opt.zero_grad()
            i_logits, s_logits = model(wb, cb, mb)
            loss_i = F.cross_entropy(i_logits, yi)
            loss_s = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), ys.reshape(-1), ignore_index=-100)
            loss = loss_i + 1.2 * loss_s
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            correct_i += int((i_logits.argmax(dim=-1) == yi).sum().item())
            total_i += yi.size(0)

    acc = 100.0 * correct_i / max(1, total_i)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "word_to_idx": word_to_idx,
            "vocab_size": len(word_to_idx),
            "num_intents": len(INTENT_LABELS),
            "num_slots": len(SLOT_LABELS),
            "max_len": max_len,
        },
        NLU_MODEL_PATH,
    )
    print(f"   -> Saved DualHeadDesktopNLU ({len(samples)} samples, vocab={len(word_to_idx)}, Intent Acc={acc:.1f}%)")


# ==================== 2. RvNN (Binary Tree-LSTM) TRAINER ====================

def train_math_rvnn():
    print("[2/8] Training MathASTRecursiveNet (Binary Tree-LSTM RvNN)...")
    import ast as py_ast
    expr_samples = [
        ("12 + 45 * 3", 0), ("(100 - 25) / 5", 0), ("2 ** 8 + 10", 0), ("50 * 12 - 7", 0), ("144 / 12 + 9 ** 2", 0),
        ("x ** 2 + 3 * x - 5", 1), ("2 * x ** 3 - x", 1), ("(x + 1) * (x - 2)", 1), ("a ** 2 + b ** 2", 1), ("4 * x + 7", 1),
        ("sin(x) + cos(x)", 2), ("tan(30) * sqrt(3)", 2), ("sin(2 * x) ** 2", 2), ("cos(pi) + exp(x)", 2), ("log(x) + sin(x)", 2),
    ] * 8

    model = MathASTRecursiveNet()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(25):
        random.shuffle(expr_samples)
        for expr, label in expr_samples:
            opt.zero_grad()
            tree = py_ast.parse(expr, mode="eval").body
            h_root, _ = model._encode_ast_node(tree, torch.device("cpu"))
            logits = model.classifier(h_root)
            loss = F.cross_entropy(logits, torch.tensor([label], dtype=torch.long))
            loss.backward()
            opt.step()

    torch.save(model.state_dict(), RVNN_MODEL_PATH)
    print("   -> Saved MathASTRecursiveNet (Tree-LSTM RvNN)")


# ==================== 3, 4, 5. FNN ROUTER, RERANKER & PROACTIVE TRAINERS ====================

def train_fnn_modules():
    print("[3/8] Training MetaRouterFNN, SemanticRerankerFNN & ProactiveHealthFNN...")

    # A. MetaRouterFNN (12 features -> 5 routes)
    X_r, Y_r = [], []
    for _ in range(300):
        # Route 0: High NLU confidence, slots complete, non-visual OS command
        X_r.append([random.uniform(0.75, 0.99), random.uniform(0.01, 0.25), random.uniform(0.7, 0.99), 1.0, 0.0,
                    random.uniform(0.1, 0.6), 0.1, 0.2, 0.2, random.uniform(0.6, 1.0), 0.0, 0.0])
        Y_r.append(0)
        # Route 1: High NLU confidence, slots complete, visual click/hover intent
        X_r.append([random.uniform(0.75, 0.99), random.uniform(0.01, 0.25), random.uniform(0.7, 0.99), 1.0, 1.0,
                    random.uniform(0.1, 0.5), 0.1, 0.2, 0.2, random.uniform(0.6, 1.0), 0.0, 0.0])
        Y_r.append(1)
        # Route 2: Strong Cosine RAG & Reranker hit
        X_r.append([random.uniform(0.05, 0.45), random.uniform(0.5, 0.95), 0.2, 0.0, 0.0,
                    random.uniform(0.65, 1.0), random.uniform(0.1, 0.6), random.uniform(0.65, 1.0), 0.3, 0.5, 1.0, 0.0])
        Y_r.append(2)
        # Route 3: Open-ended / Multi-step / Low local match -> Invoke Tier 4 SLM/Cloud
        X_r.append([random.uniform(0.05, 0.45), random.uniform(0.55, 0.99), 0.1, 0.0, 0.0,
                    random.uniform(0.0, 0.45), 0.05, random.uniform(0.0, 0.4), random.uniform(0.3, 1.0), 0.3, 1.0, random.choice([0.0, 1.0])])
        Y_r.append(3)
        # Route 4: Command intent detected but mandatory slot missing (slots_complete == 0)
        X_r.append([random.uniform(0.65, 0.92), random.uniform(0.2, 0.45), 0.2, 0.0, random.choice([0.0, 1.0]),
                    0.1, 0.05, 0.1, 0.1, 0.8, 0.0, 0.0])
        Y_r.append(4)

    router_model = MetaRouterFNN()
    opt_r = torch.optim.AdamW(router_model.parameters(), lr=3e-3)
    xr_t = torch.tensor(X_r, dtype=torch.float32)
    yr_t = torch.tensor(Y_r, dtype=torch.long)
    router_model.train()
    for _ in range(120):
        opt_r.zero_grad()
        probs = router_model(xr_t)
        loss = F.nll_loss(torch.log(probs.clamp(min=1e-9)), yr_t)
        loss.backward()
        opt_r.step()
    torch.save(router_model.state_dict(), META_ROUTER_PATH)

    # B. SemanticRerankerFNN (6 features: [cos_sim, content_jaccard, tri_jaccard, min_content_cov, entity_conflict, wh_match])
    X_s, Y_s = [], []
    for _ in range(400):
        # True semantic paraphrase (high content recall/precision, no entity conflict)
        X_s.append([random.uniform(0.62, 1.0), random.uniform(0.50, 1.0), random.uniform(0.45, 1.0), random.uniform(0.55, 1.0), 0.0, 1.0])
        Y_s.append(1.0)
        # Hard negative A: entity conflict (e.g. Mars vs Jupiter)
        X_s.append([random.uniform(0.60, 0.90), random.uniform(0.40, 0.75), random.uniform(0.45, 0.80), random.uniform(0.50, 0.90), 1.0, 1.0])
        Y_s.append(0.0)
        # Hard negative B: shared country/entity ('australia') but different predicate ('capital city' vs 'prime minister' -> min_content_cov <= 0.35)
        X_s.append([random.uniform(0.45, 0.75), random.uniform(0.15, 0.36), random.uniform(0.25, 0.55), random.uniform(0.0, 0.36), 0.0, random.choice([0.0, 1.0])])
        Y_s.append(0.0)
        # Unrelated query
        X_s.append([random.uniform(0.05, 0.48), random.uniform(0.0, 0.25), random.uniform(0.05, 0.35), random.uniform(0.0, 0.25), random.choice([0.0, 1.0]), 0.0])
        Y_s.append(0.0)

    reranker = SemanticRerankerFNN()
    opt_s = torch.optim.AdamW(reranker.parameters(), lr=4e-3)
    xs_t = torch.tensor(X_s, dtype=torch.float32)
    ys_t = torch.tensor(Y_s, dtype=torch.float32)
    reranker.train()
    for _ in range(150):
        opt_s.zero_grad()
        pred = reranker(xs_t)
        loss = F.binary_cross_entropy(pred, ys_t)
        loss.backward()
        opt_s.step()
    torch.save(reranker.state_dict(), RERANKER_PATH)

    # C. ProactiveHealthFNN (8 features -> 4 states)
    X_p, Y_p = [], []
    for _ in range(250):
        # 0: SILENT (healthy PC or charging)
        X_p.append([random.uniform(0.30, 1.0), random.uniform(-0.02, 0.02), random.choice([0.0, 1.0]),
                    random.uniform(0.05, 0.75), random.uniform(0.25, 0.82), 0.01, 0.0, 1.0])
        Y_p.append(0)
        # 1: WARN_BATTERY_TREND (unplugged & low/draining battery <= 22%)
        X_p.append([random.uniform(0.05, 0.22), random.uniform(-0.10, -0.01), 0.0,
                    random.uniform(0.1, 0.8), random.uniform(0.3, 0.8), 0.0, 0.2, 0.8])
        Y_p.append(1)
        # 2: WARN_RAM_PRESSURE (RAM >= 90% and rising)
        X_p.append([random.uniform(0.35, 1.0), 0.0, 1.0,
                    random.uniform(0.4, 0.99), random.uniform(0.90, 0.99), random.uniform(0.03, 0.15), 0.5, 0.5])
        Y_p.append(2)
        # 3: SUGGEST_BREAK (late night sustained high CPU/session)
        X_p.append([random.uniform(0.4, 1.0), 0.0, 1.0,
                    random.uniform(0.85, 0.99), random.uniform(0.6, 0.85), 0.01, -0.5, 0.86])
        Y_p.append(3)

    proactive_net = ProactiveHealthFNN()
    opt_p = torch.optim.AdamW(proactive_net.parameters(), lr=4e-3)
    xp_t = torch.tensor(X_p, dtype=torch.float32)
    yp_t = torch.tensor(Y_p, dtype=torch.long)
    proactive_net.train()
    for _ in range(140):
        opt_p.zero_grad()
        probs = proactive_net(xp_t)
        loss = F.nll_loss(torch.log(probs.clamp(min=1e-9)), yp_t)
        loss.backward()
        opt_p.step()
    torch.save(proactive_net.state_dict(), PROACTIVE_PATH)
    print("   -> Saved MetaRouterFNN, SemanticRerankerFNN & ProactiveHealthFNN")


# ==================== 6. VISION 2D-CNN & MULTIMODAL FNN TRAINER ====================

def _render_synthetic_ui_patch(cls_id: int) -> np.ndarray:
    """Synthesize (32, 96, 3) desktop UI widget patch for training UIRegionCNN."""
    bg = random.randint(18, 45) if random.random() < 0.5 else random.randint(225, 250)
    img = np.full((32, 96, 3), bg, dtype=np.uint8)

    if cls_id == 0:  # BUTTON: solid accent rectangle + centered label bar
        color = random.choice([(59, 130, 246), (16, 185, 129), (220, 38, 38), (99, 102, 241)])
        cv2.rectangle(img, (6, 4), (90, 28), color, -1)
        cv2.line(img, (24, 16), (72, 16), (255, 255, 255), 3)
    elif cls_id == 1:  # INPUT_FIELD: hollow bordered box + cursor/prompt left
        border = (140, 150, 165)
        cv2.rectangle(img, (3, 4), (93, 28), border, 2)
        cv2.line(img, (10, 9), (10, 23), (80, 120, 240), 2)
    elif cls_id == 2:  # ICON_CONTROL: compact centered glyph/circle
        cv2.circle(img, (48, 16), 10, (96, 165, 250), 2)
        cv2.circle(img, (48, 16), 4, (96, 165, 250), -1)
    elif cls_id == 3:  # LINK_TEXT: text line + bottom underline
        c = (59, 130, 246)
        cv2.line(img, (12, 14), (84, 14), c, 3)
        cv2.line(img, (12, 22), (84, 22), c, 1)
    elif cls_id == 4:  # MEDIA_CARD: dark thumbnail block + duration badge bottom-right
        img[:] = (35, 40, 52)
        cv2.rectangle(img, (62, 18), (92, 29), (0, 0, 0), -1)
        cv2.line(img, (66, 23), (88, 23), (255, 255, 255), 2)
    else:  # PLAIN_TEXT: plain unbordered text strokes
        fg = 220 if bg < 100 else 40
        cv2.line(img, (8, 15), (86, 15), (fg, fg, fg), 2)

    noise = np.random.randint(-8, 9, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def train_vision_models():
    print("[4/8] Training UIRegionCNN (2D-CNN) & VisualGroundingFNN...")
    patches, labels = [], []
    for cls_id in range(6):
        for _ in range(90):
            patch = _render_synthetic_ui_patch(cls_id)
            patches.append(patch.transpose(2, 0, 1) / 255.0)
            labels.append(cls_id)

    ds = TensorDataset(torch.tensor(np.array(patches), dtype=torch.float32), torch.tensor(labels, dtype=torch.long))
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    cnn = UIRegionCNN()
    opt = torch.optim.AdamW(cnn.parameters(), lr=3e-3)
    cnn.train()
    for _ in range(18):
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(cnn(xb), yb)
            loss.backward()
            opt.step()
    torch.save(cnn.state_dict(), UI_CNN_PATH)

    # Train VisualGroundingFNN
    s_feats, c_ids, y_target = [], [], []
    for _ in range(350):
        # Positive clickable target match
        s_feats.append([1.0, random.uniform(0.75, 1.0), random.uniform(0.6, 1.0), random.uniform(0.6, 1.0), random.uniform(0.7, 1.0), random.uniform(0.7, 1.0)])
        c_ids.append(random.choice([0, 1, 2, 3, 4]))
        y_target.append(1.0)
        # Fuzzy positive match
        s_feats.append([0.0, random.uniform(0.68, 0.92), random.uniform(0.5, 1.0), random.uniform(0.5, 1.0), random.uniform(0.65, 1.0), random.uniform(0.7, 1.0)])
        c_ids.append(random.choice([0, 3]))
        y_target.append(0.82)
        # Negative non-matching element
        s_feats.append([0.0, random.uniform(0.0, 0.52), random.uniform(0.0, 0.3), random.uniform(0.3, 1.0), random.uniform(0.2, 0.9), random.uniform(0.5, 1.0)])
        c_ids.append(random.randint(0, 5))
        y_target.append(0.02)

    vfnn = VisualGroundingFNN()
    opt_v = torch.optim.AdamW(vfnn.parameters(), lr=4e-3)
    st = torch.tensor(s_feats, dtype=torch.float32)
    ct = torch.tensor(c_ids, dtype=torch.long)
    yt = torch.tensor(y_target, dtype=torch.float32)
    vfnn.train()
    for _ in range(140):
        opt_v.zero_grad()
        pred = vfnn(st, ct)
        loss = F.mse_loss(pred, yt)
        loss.backward()
        opt_v.step()
    torch.save(vfnn.state_dict(), VISION_FNN_PATH)
    print("   -> Saved UIRegionCNN (2D-CNN) & VisualGroundingFNN")


# ==================== 7. AUDIO RNN & 1D-CNN / TDNN TRAINERS ====================

def train_audio_models():
    print("[5/8] Training StreamingVAD_RNN, WakeWordConvGRU & SpeakerTDNN...")

    # A. StreamingVAD_RNN (speech harmonic formants vs flat stationary fan noise)
    vad = StreamingVAD_RNN()
    opt_vad = torch.optim.AdamW(vad.parameters(), lr=3e-3)
    X_v, Y_v = [], []
    for _ in range(160):
        # Silence / stationary noise frame sequence (T=40, M=40)
        noise = torch.randn(40, 40) * 0.4 - 6.5
        X_v.append(noise)
        Y_v.append(torch.zeros(40))
        # Speech burst frame sequence (harmonic formant bands in bins 4..26)
        seq = torch.randn(40, 40) * 0.4 - 6.5
        s_start, s_end = random.randint(5, 12), random.randint(26, 36)
        seq[s_start:s_end, 4:26] += torch.rand(1, 22) * 4.5 + 2.5
        lbl = torch.zeros(40)
        lbl[s_start:s_end] = 1.0
        X_v.append(seq)
        Y_v.append(lbl)

    xv_t = torch.stack(X_v)
    yv_t = torch.stack(Y_v)
    vad.train()
    for _ in range(60):
        opt_vad.zero_grad()
        preds, _ = vad(xv_t)
        loss = F.binary_cross_entropy(preds, yv_t)
        loss.backward()
        opt_vad.step()
    torch.save(vad.state_dict(), VAD_RNN_PATH)

    # B. WakeWordConvGRU (3-syllable 'ba-bu-rao' formant pattern vs generic audio)
    wake = WakeWordConvGRU()
    opt_w = torch.optim.AdamW(wake.parameters(), lr=3e-3)
    X_w, Y_w = [], []
    for _ in range(140):
        pos = torch.randn(40, 100) * 0.35 - 5.0
        # 3 rhythmic voiced syllable bursts ('ba' - 'bu' - 'rao')
        pos[5:20, 15:32] += 3.8
        pos[4:16, 38:56] += 3.6
        pos[6:24, 62:86] += 4.0
        X_w.append(pos)
        Y_w.append(1.0)

        neg = torch.randn(40, 100) * 0.6 - 5.0
        if random.random() < 0.5:
            neg[10:35, random.randint(5, 50): random.randint(55, 95)] += 2.5
        X_w.append(neg)
        Y_w.append(0.0)

    xw_t = torch.stack(X_w)
    yw_t = torch.tensor(Y_w, dtype=torch.float32)
    wake.train()
    for _ in range(55):
        opt_w.zero_grad()
        preds = wake(xw_t)
        loss = F.binary_cross_entropy(preds, yw_t)
        loss.backward()
        opt_w.step()
    torch.save(wake.state_dict(), WAKEWORD_PATH)

    # C. SpeakerTDNN (Contrastive cosine embedding learning across synthetic speaker vocal-tract profiles)
    tdnn = SpeakerTDNN()
    opt_sp = torch.optim.AdamW(tdnn.parameters(), lr=2.5e-3)
    num_speakers = 16
    speaker_profiles = [torch.randn(40, 1) * 1.8 for _ in range(num_speakers)]
    tdnn.train()
    for _ in range(80):
        batch_a, batch_b, targets = [], [], []
        for _ in range(24):
            s1 = random.randint(0, num_speakers - 1)
            same = random.random() < 0.5
            s2 = s1 if same else random.choice([i for i in range(num_speakers) if i != s1])
            utt1 = speaker_profiles[s1] + torch.randn(40, 80) * 0.45
            utt2 = speaker_profiles[s2] + torch.randn(40, 80) * 0.45
            utt1 = utt1 - utt1.mean(dim=-1, keepdim=True)
            utt2 = utt2 - utt2.mean(dim=-1, keepdim=True)
            batch_a.append(utt1)
            batch_b.append(utt2)
            targets.append(1.0 if same else -0.2)

        opt_sp.zero_grad()
        emb_a = tdnn(torch.stack(batch_a))
        emb_b = tdnn(torch.stack(batch_b))
        cos = (emb_a * emb_b).sum(dim=-1)
        loss = F.mse_loss(cos, torch.tensor(targets, dtype=torch.float32))
        loss.backward()
        opt_sp.step()
    torch.save(tdnn.state_dict(), SPEAKER_TDNN_PATH)
    print("   -> Saved StreamingVAD_RNN, WakeWordConvGRU & SpeakerTDNN")


# ==================== 8. CLEAN DB + COSINE CHROMADB + TIER 2 BRAIN ====================

def seed_clean_knowledge_and_train_brain():
    print("[6/8] Initializing clean SQLite DB & seeding curated Q&A pairs...")
    from tools.database import init_db, DB_PATH
    from tools.vector_store import init_vector_store
    from tools.train_brain import _is_garbage_response, train as train_tier2_brain
    from tools.generate_huge_dataset import sync_sqlite_to_chromadb

    init_db()
    init_vector_store()

    data_dir = os.path.join(ROOT_DIR, "data")
    clean_pairs = []
    if os.path.exists(data_dir):
        for fn in sorted(os.listdir(data_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(data_dir, fn), "r", encoding="utf-8") as f:
                    d = json.load(f)
                for q, a in d.items():
                    if not _is_garbage_response(a):
                        clean_pairs.append((q.strip().lower(), a.strip()))

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    for q, a in clean_pairs:
        cur.execute("INSERT OR REPLACE INTO learned_responses (phrase, response) VALUES (?, ?)", (q, a))
    conn.commit()
    conn.close()
    print(f"   -> Seeded {len(clean_pairs)} clean domain Q&A pairs into SQLite")

    print("[7/8] Syncing Q&A pairs into ChromaDB Cosine Vector Store...")
    sync_sqlite_to_chromadb()

    print("[8/8] Training clean Tier 2 TransformerClassifier (local_brain_model.pt)...")
    train_tier2_brain()


if __name__ == "__main__":
    set_seeds(42)
    train_dual_head_nlu()
    train_math_rvnn()
    train_fnn_modules()
    train_vision_models()
    train_audio_models()
    seed_clean_knowledge_and_train_brain()
    print("\n=== ALL BABURAO 2.0 DEEP LEARNING MODELS TRAINED & SAVED SUCCESSFULLY ===")
