"""
Module 1: Joint Neural Command NLU (CharCNN + Transformer + BiGRU + Dual FNN/Slot Heads)
and Binary Tree-LSTM Recursive Neural Network (RvNN) for hierarchical expression ASTs.
"""

import os
import re
import ast
import math
import json
import urllib.parse
import torch
import torch.nn as nn

from neural import WEIGHTS_DIR

NLU_MODEL_PATH = os.path.join(WEIGHTS_DIR, "dual_head_nlu.pt")
RVNN_MODEL_PATH = os.path.join(WEIGHTS_DIR, "math_rvnn.pt")

INTENT_LABELS = [
    "GREETING",
    "SMALLTALK_STATUS",
    "BOT_IDENTITY",
    "USER_IDENTITY",
    "CREATOR_IDENTITY",
    "BOT_CAPABILITIES",
    "SET_VOLUME",
    "ADJUST_VOLUME",
    "MUTE_AUDIO",
    "SET_BRIGHTNESS",
    "ADJUST_BRIGHTNESS",
    "OPEN_APP",
    "CLOSE_WINDOW",
    "LIST_WINDOWS",
    "TOGGLE_RADIO",
    "TAKE_SCREENSHOT",
    "CLICK_ELEMENT",
    "MOVE_CURSOR",
    "SCROLL_SCREEN",
    "PLAY_MEDIA",
    "MEDIA_CONTROL",
    "QUERY_BATTERY",
    "QUERY_TIME_DATE",
    "OPEN_REASONING_QA",
]

SLOT_LABELS = [
    "O",
    "B-APP", "I-APP",
    "B-LEVEL",
    "B-DIRECTION",
    "B-RADIO", "I-RADIO",
    "B-STATE",
    "B-TARGET", "I-TARGET",
    "B-QUERY", "I-QUERY",
    "B-LOCATION",
]

INTENT_TO_IDX = {name: i for i, name in enumerate(INTENT_LABELS)}
SLOT_TO_IDX = {name: i for i, name in enumerate(SLOT_LABELS)}

REQUIRED_SLOTS = {
    "SET_VOLUME": ["LEVEL"],
    "ADJUST_VOLUME": ["DIRECTION"],
    "SET_BRIGHTNESS": ["LEVEL"],
    "ADJUST_BRIGHTNESS": ["DIRECTION"],
    "OPEN_APP": ["APP"],
    "TOGGLE_RADIO": ["RADIO", "STATE"],
    "CLICK_ELEMENT": ["TARGET"],
    "MOVE_CURSOR": ["TARGET"],
    "SCROLL_SCREEN": ["DIRECTION"],
    "PLAY_MEDIA": ["QUERY"],
}


def tokenize_for_nlu(text: str) -> list[str]:
    """Clean and split utterance into lowercase word/number tokens while preserving Devanagari & symbols."""
    from config import normalize_emojis

    cleaned = normalize_emojis(text, strip_all=True, map_commands=True).lower().strip()
    cleaned = re.sub(r"([%?!.,])", r" \1 ", cleaned)
    tokens = [t for t in cleaned.split() if t not in ("?", "!", ".", ",", "%")]
    return tokens[:40]


def encode_chars(tokens: list[str], max_len: int = 40, max_word_chars: int = 12) -> list[list[int]]:
    """Convert each token into fixed-width character ordinal indices (0..127) for CharCNN."""
    matrix = []
    for tok in tokens[:max_len]:
        c_ids = [(ord(ch) % 126) + 1 for ch in tok[:max_word_chars]]
        if len(c_ids) < max_word_chars:
            c_ids += [0] * (max_word_chars - len(c_ids))
        matrix.append(c_ids)
    while len(matrix) < max_len:
        matrix.append([0] * max_word_chars)
    return matrix


class CharCNNEmbedding(nn.Module):
    """1D-CNN over characters inside each token so ASR/phonetic spelling variants map closely."""

    def __init__(self, char_vocab_size: int = 128, char_dim: int = 24, out_dim: int = 32):
        super().__init__()
        self.char_emb = nn.Embedding(char_vocab_size, char_dim, padding_idx=0)
        self.conv3 = nn.Conv1d(char_dim, out_dim // 2, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(char_dim, out_dim // 2, kernel_size=4, padding=2)
        self.act = nn.GELU()

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        B, T, W = char_ids.shape
        x = self.char_emb(char_ids.reshape(B * T, W)).transpose(1, 2)
        c3 = self.act(self.conv3(x)).max(dim=-1).values
        c4 = self.act(self.conv4(x)[:, :, :W]).max(dim=-1).values
        return torch.cat([c3, c4], dim=-1).reshape(B, T, -1)


class DualHeadDesktopNLU(nn.Module):
    """Joint Intent Classifier (FNN Head) + BIO Sequence Slot Tagger (Transformer + BiGRU)."""

    def __init__(
        self,
        vocab_size: int,
        num_intents: int = len(INTENT_LABELS),
        num_slots: int = len(SLOT_LABELS),
        word_dim: int = 96,
        char_out: int = 32,
        max_len: int = 40,
    ):
        super().__init__()
        d_model = word_dim + char_out  # 128
        self.max_len = max_len
        self.word_emb = nn.Embedding(vocab_size, word_dim, padding_idx=0)
        self.char_enc = CharCNNEmbedding(out_dim=char_out)
        self.pos_emb = nn.Embedding(max_len, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=256,
            dropout=0.12,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.bigru = nn.GRU(
            d_model,
            d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # Head 1: Feedforward Neural Network (FNN) Intent Classifier
        self.intent_fnn = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, num_intents),
        )

        # Head 2: Token-level BIO Sequence Slot Tagger
        self.slot_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, num_slots),
        )

    def forward(self, word_ids: torch.Tensor, char_ids: torch.Tensor, mask: torch.Tensor):
        B, T = word_ids.shape
        pos = torch.arange(T, device=word_ids.device).unsqueeze(0).expand(B, T)
        x = torch.cat([self.word_emb(word_ids), self.char_enc(char_ids)], dim=-1) + self.pos_emb(pos)

        x = self.transformer(x, src_key_padding_mask=~mask)
        seq_out, _ = self.bigru(x)

        mask_f = mask.unsqueeze(-1).float()
        mean_pool = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        max_pool = seq_out.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=-1)

        intent_logits = self.intent_fnn(pooled)
        slot_logits = self.slot_head(seq_out)
        return intent_logits, slot_logits


def decode_bio_slots(tokens: list[str], tag_names: list[str]) -> dict[str, str]:
    """Merge consecutive B-X / I-X token predictions into clean argument dictionary."""
    slots: dict[str, str] = {}
    cur_key = None
    cur_words: list[str] = []

    for tok, tag in zip(tokens, tag_names):
        if tag.startswith("B-"):
            if cur_key:
                slots[cur_key] = " ".join(cur_words)
            cur_key = tag[2:]
            cur_words = [tok]
        elif tag.startswith("I-") and cur_key == tag[2:]:
            cur_words.append(tok)
        else:
            if cur_key:
                slots[cur_key] = " ".join(cur_words)
            cur_key = None
            cur_words = []

    if cur_key:
        slots[cur_key] = " ".join(cur_words)
    return slots


# ==================== RvNN (Binary Tree-LSTM) FOR EXPRESSION ASTs ====================

AST_NODE_TYPES = [
    "PAD", "NUM", "VAR", "ADD", "SUB", "MUL", "DIV", "POW", "MOD", "NEG", "FUNC"
]
AST_NODE_TO_IDX = {k: i for i, k in enumerate(AST_NODE_TYPES)}


class BinaryTreeLSTMCell(nn.Module):
    """Child-Sum / Binary Tree-LSTM Cell (Recursive Neural Network / RvNN) over AST nodes."""

    def __init__(self, x_dim: int = 24, h_dim: int = 32):
        super().__init__()
        self.h_dim = h_dim
        self.W_iou = nn.Linear(x_dim, 3 * h_dim)
        self.U_iou = nn.Linear(2 * h_dim, 3 * h_dim)
        self.W_f = nn.Linear(x_dim, 2 * h_dim)
        self.U_f = nn.Linear(2 * h_dim, 2 * h_dim)

    def forward(
        self,
        x_node: torch.Tensor,
        child_l: tuple[torch.Tensor, torch.Tensor],
        child_r: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_l, c_l = child_l
        h_r, c_r = child_r
        h_cat = torch.cat([h_l, h_r], dim=-1)
        i, o, u = (self.W_iou(x_node) + self.U_iou(h_cat)).chunk(3, dim=-1)
        f_l, f_r = torch.sigmoid(self.W_f(x_node) + self.U_f(h_cat)).chunk(2, dim=-1)
        c_p = torch.sigmoid(i) * torch.tanh(u) + f_l * c_l + f_r * c_r
        h_p = torch.sigmoid(o) * torch.tanh(c_p)
        return h_p, c_p


class MathASTRecursiveNet(nn.Module):
    """Recursive Neural Network (RvNN) encoding mathematical AST trees into type classifications.
    Classes: 0 = ARITHMETIC_NUMERIC, 1 = SYMBOLIC_ALGEBRAIC, 2 = TRIG_TRANSCENDENTAL
    """

    def __init__(self, x_dim: int = 24, h_dim: int = 32, num_classes: int = 3):
        super().__init__()
        self.h_dim = h_dim
        self.node_emb = nn.Embedding(len(AST_NODE_TYPES), x_dim)
        self.tree_cell = BinaryTreeLSTMCell(x_dim=x_dim, h_dim=h_dim)
        self.classifier = nn.Sequential(
            nn.Linear(h_dim, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )

    def _encode_ast_node(self, node: ast.AST, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        zero_state = (
            torch.zeros(1, self.h_dim, device=device),
            torch.zeros(1, self.h_dim, device=device),
        )
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            idx = AST_NODE_TO_IDX["NUM"]
            x = self.node_emb(torch.tensor([idx], device=device))
            return self.tree_cell(x, zero_state, zero_state)
        if isinstance(node, ast.Name):
            idx = AST_NODE_TO_IDX["VAR"]
            x = self.node_emb(torch.tensor([idx], device=device))
            return self.tree_cell(x, zero_state, zero_state)
        if isinstance(node, ast.UnaryOp):
            idx = AST_NODE_TO_IDX["NEG"]
            x = self.node_emb(torch.tensor([idx], device=device))
            c_l = self._encode_ast_node(node.operand, device)
            return self.tree_cell(x, c_l, zero_state)
        if isinstance(node, ast.BinOp):
            op_map = {
                ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL",
                ast.Div: "DIV", ast.Pow: "POW", ast.Mod: "MOD",
            }
            op_name = op_map.get(type(node.op), "ADD")
            x = self.node_emb(torch.tensor([AST_NODE_TO_IDX[op_name]], device=device))
            c_l = self._encode_ast_node(node.left, device)
            c_r = self._encode_ast_node(node.right, device)
            return self.tree_cell(x, c_l, c_r)
        if isinstance(node, ast.Call):
            x = self.node_emb(torch.tensor([AST_NODE_TO_IDX["FUNC"]], device=device))
            c_l = self._encode_ast_node(node.args[0], device) if node.args else zero_state
            c_r = self._encode_ast_node(node.args[1], device) if len(node.args) > 1 else zero_state
            return self.tree_cell(x, c_l, c_r)

        x = self.node_emb(torch.tensor([0], device=device))
        return self.tree_cell(x, zero_state, zero_state)

    def forward_expr(self, expr_str: str) -> tuple[int, float]:
        clean = expr_str.strip().replace("^", "**")
        parsed = ast.parse(clean, mode="eval")
        device = next(self.parameters()).device
        h_root, _ = self._encode_ast_node(parsed.body, device)
        logits = self.classifier(h_root)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        conf, cls_id = torch.max(probs, dim=-1)
        return int(cls_id.item()), float(conf.item())


# ==================== RUNTIME INFERENCE & EXECUTION ENGINE ====================

_NLU_ENGINE_INSTANCE = None


class NLUInferenceEngine:
    """Lazy-loaded CPU inference wrapper around DualHeadDesktopNLU."""

    def __init__(self):
        self.model: DualHeadDesktopNLU | None = None
        self.word_to_idx: dict[str, int] = {}
        self.max_len: int = 40
        self._loaded = False

    def load(self) -> bool:
        if self._loaded and self.model is not None:
            return True
        if not os.path.exists(NLU_MODEL_PATH):
            return False
        try:
            ckpt = torch.load(NLU_MODEL_PATH, map_location="cpu", weights_only=False)
            self.word_to_idx = ckpt["word_to_idx"]
            self.max_len = ckpt.get("max_len", 40)
            model = DualHeadDesktopNLU(
                vocab_size=ckpt["vocab_size"],
                num_intents=ckpt["num_intents"],
                num_slots=ckpt["num_slots"],
                max_len=self.max_len,
            )
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.model = model
            self._loaded = True
            return True
        except Exception as e:
            print(f"[Neural NLU Warning] Failed to load DualHeadDesktopNLU: {e}")
            return False

    def predict(self, text: str) -> dict | None:
        if not self.load():
            return None
        tokens = tokenize_for_nlu(text)
        if not tokens:
            return None

        T = len(tokens)
        word_ids = [self.word_to_idx.get(t, 1) for t in tokens]  # 1 = <UNK>, 0 = <PAD>
        known_count = sum(1 for t in tokens if t in self.word_to_idx)
        known_ratio = known_count / max(1, T)

        pad_len = self.max_len - len(word_ids)
        if pad_len > 0:
            word_ids_padded = word_ids + [0] * pad_len
            mask = [True] * T + [False] * pad_len
        else:
            word_ids_padded = word_ids[: self.max_len]
            mask = [True] * self.max_len
            T = self.max_len

        char_matrix = encode_chars(tokens, max_len=self.max_len)

        w_tensor = torch.tensor([word_ids_padded], dtype=torch.long)
        c_tensor = torch.tensor([char_matrix], dtype=torch.long)
        m_tensor = torch.tensor([mask], dtype=torch.bool)

        with torch.no_grad():
            intent_logits, slot_logits = self.model(w_tensor, c_tensor, m_tensor)
            intent_probs = torch.softmax(intent_logits, dim=-1).squeeze(0)
            slot_probs = torch.softmax(slot_logits, dim=-1).squeeze(0)[:T]

            max_prob, best_intent_idx = torch.max(intent_probs, dim=-1)
            entropy = -(intent_probs * torch.log(intent_probs.clamp(min=1e-9))).sum().item()
            norm_entropy = entropy / math.log(len(INTENT_LABELS))

            slot_conf_vals, slot_tag_ids = torch.max(slot_probs, dim=-1)
            tag_names = [SLOT_LABELS[idx] for idx in slot_tag_ids.tolist()]
            non_o_confs = [
                float(c) for c, t_name in zip(slot_conf_vals.tolist(), tag_names) if t_name != "O"
            ]
            min_slot_prob = min(non_o_confs) if non_o_confs else float(slot_conf_vals.min().item())

        intent_name = INTENT_LABELS[int(best_intent_idx.item())]
        slots = decode_bio_slots(tokens[:T], tag_names)
        req = REQUIRED_SLOTS.get(intent_name, [])
        slots_complete = all(k in slots and bool(slots[k].strip()) for k in req)

        return {
            "intent": intent_name,
            "confidence": float(max_prob.item()),
            "entropy": float(norm_entropy),
            "slots": slots,
            "min_slot_prob": float(min_slot_prob),
            "slots_complete": slots_complete,
            "known_ratio": float(known_ratio),
            "token_count": T,
        }


def get_nlu_engine() -> NLUInferenceEngine:
    global _NLU_ENGINE_INSTANCE
    if _NLU_ENGINE_INSTANCE is None:
        _NLU_ENGINE_INSTANCE = NLUInferenceEngine()
    return _NLU_ENGINE_INSTANCE


def execute_neural_intent(intent: str, slots: dict[str, str], raw_text: str = "") -> str | None:
    """Execute predicted neural intent + BIO slot dictionary using Baburao's native OS tools."""
    from routers.system_router import (
        COMMON_APPS,
        launch_common_app,
        get_local_battery_percentage,
        resolve_timezone_time,
        toggle_system_radio,
        set_last_control_target,
    )
    from tools.system_control import (
        set_volume,
        get_volume,
        set_brightness,
        get_brightness,
        take_screenshot,
        scroll_mouse,
    )
    from tools.window_control import list_open_windows, start_application
    from tools.shell import run_command
    import datetime

    if intent == "GREETING":
        from local_router import synthesize_dynamic_answer
        return synthesize_dynamic_answer("Hello! How can I assist you today?", raw_text or "hello")
    elif intent == "SMALLTALK_STATUS":
        return "I'm doing great and all neural systems are online! How can I help you, Pratik?"
    elif intent == "BOT_IDENTITY":
        return "My name is Baburao, your offline desktop AI assistant."
    elif intent == "USER_IDENTITY":
        return "Your name is Pratik."
    elif intent == "CREATOR_IDENTITY":
        return "I was built and created by Pratik."
    elif intent == "BOT_CAPABILITIES":
        return "I can control volume, brightness, Wi-Fi, Bluetooth, open apps, click UI elements on screen, run code safely, and answer questions."
    elif intent == "SET_VOLUME":
        set_last_control_target("volume")
        lvl_str = re.sub(r"[^\d]", "", slots.get("LEVEL", ""))
        if lvl_str:
            return set_volume(max(0, min(100, int(lvl_str))))
    elif intent == "ADJUST_VOLUME":
        set_last_control_target("volume")
        direction = slots.get("DIRECTION", "up").lower()
        curr = get_volume()
        m = re.search(r"\d+", curr)
        val = int(m.group()) if m else 50
        delta = 10 if any(k in direction for k in ("up", "increase", "higher", "louder", "वाढवा")) else -10
        return set_volume(max(0, min(100, val + delta)))
    elif intent == "MUTE_AUDIO":
        set_last_control_target("volume")
        if "unmute" in raw_text.lower():
            return set_volume(50)
        return set_volume(0)
    elif intent == "SET_BRIGHTNESS":
        set_last_control_target("brightness")
        lvl_str = re.sub(r"[^\d]", "", slots.get("LEVEL", ""))
        if lvl_str:
            return set_brightness(max(0, min(100, int(lvl_str))))
    elif intent == "ADJUST_BRIGHTNESS":
        set_last_control_target("brightness")
        direction = slots.get("DIRECTION", "up").lower()
        curr = get_brightness()
        m = re.search(r"\d+", curr)
        val = int(m.group()) if m else 50
        delta = 10 if any(k in direction for k in ("up", "increase", "brighter", "वाढवा")) else -10
        return set_brightness(max(0, min(100, val + delta)))
    elif intent == "OPEN_APP":
        app = slots.get("APP", "").lower().strip()
        if app and app not in {"please", "me", "it", "that", "this", "you", "can", "the", "a", "an", "up", "now"}:
            if app in COMMON_APPS:
                return launch_common_app(app)
            return start_application(app)
    elif intent == "CLOSE_WINDOW":
        from tools.editor import gui_press_keys
        gui_press_keys(["alt", "f4"])
        return "I have closed the active window."
    elif intent == "LIST_WINDOWS":
        return list_open_windows()
    elif intent == "TOGGLE_RADIO":
        radio = slots.get("RADIO", "").lower()
        state = slots.get("STATE", "on").lower()
        if radio in ("wifi", "wi-fi", "bluetooth"):
            set_last_control_target(radio)
            return toggle_system_radio(radio, state)
        if "night" in radio or "eye" in radio:
            run_command("start ms-settings:nightlight")
            return f"Opened Night Light settings to turn {radio} {state}."
        if "saver" in radio or "battery" in radio:
            run_command("start ms-settings:batterysaver")
            return f"Opened Battery Saver settings to turn {radio} {state}."
    elif intent == "TAKE_SCREENSHOT":
        return take_screenshot()
    elif intent == "CLICK_ELEMENT":
        target = slots.get("TARGET", "").strip()
        if target:
            from tools.vision import click_text_on_screen
            return click_text_on_screen(target)
    elif intent == "MOVE_CURSOR":
        target = slots.get("TARGET", "").strip()
        if target:
            from tools.vision import move_cursor_to_text
            return move_cursor_to_text(target)
    elif intent == "SCROLL_SCREEN":
        direction = slots.get("DIRECTION", "down").lower()
        return scroll_mouse(300 if "up" in direction else -300)
    elif intent == "PLAY_MEDIA":
        query = slots.get("QUERY", "").strip()
        if query:
            from config import play_youtube_in_brave
            return play_youtube_in_brave(query)
    elif intent == "MEDIA_CONTROL":
        from tools.editor import gui_press_keys
        low = raw_text.lower()
        if "next" in low or "skip" in low:
            gui_press_keys(["shift", "n"])
            return "I have sent the media control command: shift+n."
        if "prev" in low:
            gui_press_keys(["shift", "p"])
            return "I have sent the media control command: shift+p."
        gui_press_keys(["k"])
        return "I have sent the media control command: k."
    elif intent == "QUERY_BATTERY":
        return get_local_battery_percentage()
    elif intent == "QUERY_TIME_DATE":
        loc = slots.get("LOCATION", "").strip()
        if loc:
            tz_ans = resolve_timezone_time(loc)
            if tz_ans:
                return tz_ans
        now = datetime.datetime.now()
        if "date" in raw_text.lower():
            return f"Today's date is {now.strftime('%A, %B %d, %Y')}."
        return f"The current local time is {now.strftime('%I:%M %p')} on {now.strftime('%A, %B %d, %Y')}."

    return None


# Domain anchor tokens ensuring zero-slot OS/identity intents never misfire on open-domain OOV questions
INTENT_ANCHORS = {
    "QUERY_BATTERY": ("battery", "charge", "power", "charging", "बॅटरी"),
    "QUERY_TIME_DATE": ("time", "date", "clock", "today", "today's", "वेळ", "वाजले", "तारीख"),
    "TAKE_SCREENSHOT": ("screenshot", "screen", "capture", "snap", "स्क्रीनशॉट", "फोटो"),
    "CLOSE_WINDOW": ("close", "shut"),
    "LIST_WINDOWS": ("windows", "applications", "running"),
    "MUTE_AUDIO": ("mute", "unmute", "silence", "आवाज", "म्युट"),
    "MEDIA_CONTROL": ("pause", "resume", "next", "skip", "previous", "prev", "stop", "music", "song"),
    "BOT_IDENTITY": ("your", "ur", "you", "u", "yourself", "baburao"),
    "USER_IDENTITY": ("my", "am", "i"),
    "CREATOR_IDENTITY": ("made", "created", "built", "creator", "owner"),
    "BOT_CAPABILITIES": ("can", "capabilities", "help", "features"),
    "SMALLTALK_STATUS": ("how", "whats", "what's", "doing", "going", "online"),
}


GREETING_LEXICON = {
    "hi", "hey", "hello", "helo", "yo", "sup", "wassup", "namaste", "namaskar", "hola", "greetings",
    "good", "morning", "afternoon", "evening", "baburao", "there", "buddy", "bro",
    "नमस्कार", "नमस्ते", "शुभ", "सकाळ", "संध्याकाळ",
}


def has_valid_intent_anchor(intent: str, raw_text: str, known_ratio: float, token_count: int) -> bool:
    """Verify zero-slot intents match domain semantics and are not triggered by negated, OOV, or multi-step commands."""
    low = raw_text.lower().strip()
    from routers.system_router import is_compound_command, is_non_app_open_target, is_negated_command
    if is_negated_command(low) or is_compound_command(low):
        return False
    if intent == "OPEN_APP":
        # Must actually contain an explicit launch verb so fragments like 'Can you please...' never launch 'please'
        if not re.search(r"\b(?:open|launch|start|run|opon|opan)\b", low):
            return False
        target_app = re.sub(r"^(?:please\s+|can\s+you\s+)*(?:open|launch|start|run|opon|opan)\s+", "", low).strip()
        if not target_app or target_app in {"please", "me", "it", "that", "this", "you", "can", "the", "a", "an", "up", "now"}:
            return False
        if is_non_app_open_target(target_app):
            return False
    if intent == "GREETING":
        # Every token must be a real greeting word (elongations like 'hiii'/'heyyy' collapse to 'hi'/'hey')
        toks = re.findall(r"[\w']+", low)
        if not toks or len(toks) > 4:
            return False
        return all(
            t in GREETING_LEXICON or re.sub(r"(.)\1+", r"\1", t) in GREETING_LEXICON
            for t in toks
        )

    if intent == "LIST_WINDOWS":
        # A bare word like 'windows' is a topic, not a command; require a listing verb
        if not any(v in low.split() for v in ("list", "show", "running", "active", "open", "opened", "which", "what", "all")):
            return False

    anchors = INTENT_ANCHORS.get(intent)
    if anchors is not None:
        if not any(a in low for a in anchors):
            return False
        # Multi-word questions containing unknown entities ('who invented linux', 'who is presedent of india') must go to QA
        if token_count >= 3 and known_ratio < 0.75:
            return False
    return True


def resolve_neural_command(user_text: str) -> str | None:
    """High-confidence neural command resolver using CharCNN + Transformer + BiGRU."""
    from routers.system_router import is_negated_command
    if is_negated_command(user_text):
        return None
    pred = get_nlu_engine().predict(user_text)
    if not pred:
        return None
    min_conf = 0.78 if pred["known_ratio"] >= 0.50 else 0.88
    if (
        pred["intent"] != "OPEN_REASONING_QA"
        and pred["confidence"] >= min_conf
        and pred["entropy"] <= 0.30
        and pred["slots_complete"]
        and has_valid_intent_anchor(pred["intent"], user_text, pred["known_ratio"], pred["token_count"])
    ):
        return execute_neural_intent(pred["intent"], pred["slots"], user_text)
    return None
