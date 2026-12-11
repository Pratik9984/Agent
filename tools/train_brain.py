import os
import sqlite3
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

DB_PATH = os.path.join(os.getcwd(), "agent_history.db")
MODEL_PATH = os.path.join(os.getcwd(), "local_brain_model.pt")
VOCAB_PATH = os.path.join(os.getcwd(), "local_brain_vocab.json")

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, ff_dim, num_classes, max_len):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=0.1,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False)
        
        self.fc1 = nn.Linear(embed_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(64, num_classes)
        self.max_len = max_len
        
    def forward(self, x):
        batch_size, seq_len = x.size()
        positions = torch.arange(0, seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        
        out = self.token_emb(x) + self.pos_emb(positions)
        out = self.transformer(out)
        out = out.mean(dim=1)
        
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out


# Responses that should NEVER be used as training targets (one-off action results, errors, tool outputs)
GARBAGE_RESPONSE_PATTERNS = [
    # Tool/action output results
    "successfully clicked",
    "successfully set volume",
    "successfully set brightness",
    "successfully set screen brightness",
    "successfully opened",
    "successfully saved screenshot",
    "successfully moved",
    "at screen coordinates",
    "with confidence 0.",
    # Provider switching & stale training confirmations
    "model provider switched",
    "hot-swapped to",
    "swapped to groq",
    "swapped to local",
    "cloud llm disabled",
    "cloud llm enabled",
    "local neural brain training",
    # Refusals / capability denials / uncertainty / advice instead of live action
    "i don't have access",
    "i do not have access",
    "i don’t have access",
    "i can't access",
    "i cannot access",
    "i can't tell you",
    "i cannot tell you",
    "i don't have the ability",
    "i'm unable to",
    "i am unable to",
    "i am not familiar with",
    "i'm not familiar with",
    "i couldn't find",
    "i could not find",
    "not a widely recognized",
    "since you already have",
    "you can check this quickly",
    "as an ai",
    "don't have your",
    "do not have your",
    "you haven't shared",
    "no way to know",
    "not on file",
    "based on the solar",
    "ulc",
    "custom_search",
    "qwen.ai",
    "general-purpose ai model",
    "not that specific local agent",
    "cannot directly see, control",
    "don't actually have a tool",
    "do not actually have a tool",
    "don't have access to pratik",
    "there might have been some misunderstanding",
    "i apologize for the confusion",
    "message got cut off",
    "not sure i understand",
    "are you referring to",
    "looking at your terminal",
    "based on the screen capture",
    "your open windows are",
    "your current memory",
    "here is your c: drive",
    "could not create the process",
    "couldn't find an installed application",
    "not able to send",
    "safety and compliance",
    "illicit drug",
    "send a different message",
    "i've started playing",
    "pandit jarafs",
    "samyuktikottu",
    "don't have any information about a model",
    "cannot directly access",
    "can't directly access",
    "don't have permission to read files",
    "do not have permission to read files",
    "didn't load properly",
    "did not load properly",
    "upload the image",
    "don't recognize that",
    "do not recognize that",
    "stray keyboard",
    "raw or unformatted text",
    "successfully generated pdf",
    "successfully converted",
    # Live hardware / screen / speed state answers (change over time)
    "connected to this pc",
    "system diagnostics:",
    "live internet speed test:",
    "here is what is currently running on your pc",
    "opened whatsapp and sent",
    "opened whatsapp chat for",
    "local image analysis",
    "local screen analysis",
    # Errors and offline messages
    "currently offline",
    "error communicating",
    "error executing",
    "error:",
    "i am currently offline",
    # Tier 1 local_router action confirmations (handled by DualHeadDesktopNLU / system_router)
    "your battery is at",
    "unable to determine battery",
    "failed to query system battery",
    "i have opened",
    "i have turned",
    "opened night light",
    "opened battery saver",
    "opened airplane mode",
    "i have printed the current time",
    "i have printed today",
    "i have listed the",
    "i have closed the window",
    "i have closed the active window",
    "i have sent the media control",
    "i have taken a screenshot",
    "the current time is",
    "the current local time is",
    "today's date is",
    "has been typed into",
    "you can now access the website",
    "am playing the first result",
    # Settings toggle confirmations
    "command confirmation",
    "wake word detection",
    "voice lock has been",
    # Scrolled/moved results
    "scrolled",
    "moved cursor",
]

def _is_garbage_response(response_text: str) -> bool:
    """Return True if a response should be excluded from training data."""
    r = response_text.strip().lower()
    if not r or len(r) < 5:
        return True
    # Skip known garbage patterns
    for pattern in GARBAGE_RESPONSE_PATTERNS:
        if pattern in r:
            return True
    # Skip responses that look like raw coordinates or tool output
    import re
    if re.search(r'\(\d+,\s*\d+\)', r):
        return True
    return False


def load_dataset():
    """Load training pairs from SQLite history, learned responses, and command logs."""
    pairs = []
    
    # 1. Fetch from learned_responses
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT phrase, response FROM learned_responses")
        for row in cursor.fetchall():
            if row[0] and row[1] and not _is_garbage_response(row[1]):
                pairs.append(("", row[0].strip().lower(), row[1].strip()))
    except Exception as e:
        print(f"[DB Loading Info] Failed to load learned responses: {e}")
        
    # 2. Fetch from conversation_history
    try:
        cursor.execute("SELECT id, speaker, text FROM conversation_history ORDER BY id ASC")
        rows = cursor.fetchall()
        for i in range(len(rows) - 1):
            curr_id, curr_speaker, curr_text = rows[i]
            next_id, next_speaker, next_text = rows[i+1]
            if curr_speaker.lower() == "user" and next_speaker.lower() in ("agent", "assistant"):
                if curr_text and next_text:
                    # Filter out garbage responses (errors, tool outputs, provider switches)
                    if _is_garbage_response(next_text):
                        continue
                    prev_context = ""
                    if i > 0:
                        for j in range(i-1, -1, -1):
                            if rows[j][1].lower() in ("agent", "assistant"):
                                prev_context = rows[j][2].strip().lower()
                                break
                    pairs.append((prev_context, curr_text.strip().lower(), next_text.strip()))
    except Exception as e:
        print(f"[DB Loading Info] Failed to load conversation history: {e}")
        
    # 3. Fetch from command_logs
    try:
        cursor.execute("SELECT command, result FROM command_logs")
        for row in cursor.fetchall():
            if row[0] and row[1] and not _is_garbage_response(row[1]):
                pairs.append(("", row[0].strip().lower(), row[1].strip()))
        conn.close()
    except Exception as e:
        print(f"[DB Loading Info] Failed to load command logs: {e}")

    # Always include the core default triggers so they are trained out of the box
    # Core Q&A pairs — only conversational responses that the brain should learn
    # NOTE: Provider switching, volume/app commands are handled by Tier 1 local_router.py, NOT the brain
    core_pairs = [
        ("", "hello", "Hello! How can I assist you today?"),
        ("", "hi", "Hello! How can I assist you today?"),
        ("", "hey", "Hello! How can I assist you today?"),
        ("", "what is your name", "My name is Baburao, your offline desktop AI assistant."),
        ("", "who are you", "My name is Baburao, your offline desktop AI assistant."),
        ("", "who is your creator", "I was built and created by Pratik."),
        ("", "who created you", "I was built and created by Pratik."),
        ("", "my name", "Your name is Pratik."),
        ("", "what is my name", "Your name is Pratik."),
        ("", "who am i", "Your name is Pratik."),
        ("", "what can you do", "I can control your system volume, brightness, take screenshots, click buttons, type text, open apps, search the web, and learn new commands."),
        ("", "show capabilities", "I can control your system volume, brightness, take screenshots, click buttons, type text, open apps, search the web, and learn new commands."),
        ("", "thank you", "You're welcome! Let me know if you need anything else."),
        ("", "thanks", "You're welcome! Let me know if you need anything else."),
        ("", "how are you", "I'm doing great, thanks for asking! How can I help you?"),
    ]
    pairs.extend(core_pairs)
    return pairs


def stem_word(word):
    """Normalize word endings using a simplified Porter Stemmer algorithm (NLP)."""
    w = word.lower().strip()
    if len(w) < 3:
        return w
    # Remove simple plurals
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-3] + "i"
    elif w.endswith("ss"):
        pass
    elif w.endswith("s") and not w.endswith("us") and not w.endswith("is") and not w.endswith("as"):
        w = w[:-1]
    # Remove simple tenses (ing / ed)
    if w.endswith("eed"):
        w = w[:-1]
    elif w.endswith("ing"):
        w = w[:-3]
    elif w.endswith("ed"):
        w = w[:-2]
    return w


STOP_WORDS = {"the", "a", "an", "and", "is", "are", "to", "in", "at", "for", "on", "with", "this", "that", "it", "of", "or", "about", "by"}


def clean_and_tokenize(text):
    """Clean, normalize emojis, filter out stop-words, and stem query tokens using NLP normalization."""
    import string
    from config import normalize_emojis

    text = normalize_emojis(text, strip_all=True, map_commands=True)
    # Remove all punctuation except '|' which acts as a context delimiter
    punctuation_to_remove = string.punctuation.replace("|", "")
    translator = str.maketrans("", "", punctuation_to_remove)
    text = text.lower().translate(translator)
    words = text.split()
    # Apply NLP stop-words filter & stemming
    processed = [stem_word(w) for w in words if w not in STOP_WORDS]
    return processed


def train():
    print("=== Training Local PyTorch Transformer Brain ===")
    pairs = load_dataset()
    print(f"Loaded {len(pairs)} training pairs from database memory.")
    
    unique_responses = list(set([p[2] for p in pairs]))
    response_to_idx = {resp: idx for idx, resp in enumerate(unique_responses)}
    
    # Build vocabulary (0 = <PAD>, 1 = <UNK> so out-of-vocabulary words are never silently dropped!)
    vocab = {"<UNK>": 1}
    word_idx = 2
    for prev, q, _ in pairs:
        full_q = f"{prev} | {q}" if prev else f" | {q}"
        words = clean_and_tokenize(full_q)
        for w in words:
            if w not in vocab:
                vocab[w] = word_idx
                word_idx += 1

    # Add synthetic Out-Of-Distribution (<UNK>-bearing) negative pairs mapped to __OOD__ class
    ood_label = "__OOD__"
    if ood_label not in response_to_idx:
        response_to_idx[ood_label] = len(unique_responses)
        unique_responses.append(ood_label)

    max_len = 25
    X = []
    Y = []

    for prev, q, r in pairs:
        full_q = f"{prev} | {q}" if prev else f" | {q}"
        words = clean_and_tokenize(full_q)
        seq = [vocab.get(w, 1) for w in words]
        if len(seq) < max_len:
            seq = seq + [0] * (max_len - len(seq))
        else:
            seq = seq[:max_len]
        X.append(seq)
        Y.append(response_to_idx[r])

    # Teach the Transformer that queries containing <UNK> (token id 1) mixed with 1-2 known words are __OOD__
    import random
    random.seed(42)
    known_ids = [idx for w, idx in vocab.items() if idx > 1]
    ood_idx = response_to_idx[ood_label]
    pipe_id = vocab.get("|", 1)
    for _ in range(120):
        n_unk = random.randint(2, 6)
        n_known = random.randint(1, 2)
        toks = [1] * n_unk + (random.sample(known_ids, min(n_known, len(known_ids))) if known_ids else [1])
        random.shuffle(toks)
        seq = ([pipe_id] + toks)[:max_len]
        seq = seq + [0] * (max_len - len(seq))
        X.append(seq)
        Y.append(ood_idx)

    X_tensor = torch.tensor(X, dtype=torch.long)
    Y_tensor = torch.tensor(Y, dtype=torch.long)

    vocab_size = max(vocab.values()) + 1
    num_classes = len(unique_responses)
    
    # Prepare DataLoader
    dataset = TensorDataset(X_tensor, Y_tensor)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # Initialize PyTorch Transformer model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerClassifier(
        vocab_size=vocab_size,
        embed_dim=64,
        num_heads=4,
        ff_dim=128,
        num_classes=num_classes,
        max_len=max_len
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training Loop with Backpropagation
    print("Fitting local PyTorch neural brain...")
    model.train()
    for epoch in range(85):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
    print("Training complete!")
    
    # Save Model Checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'num_classes': num_classes,
        'max_len': max_len
    }
    torch.save(checkpoint, MODEL_PATH)
    
    # Save Vocab Config
    config = {
        "word_index": vocab,
        "responses": unique_responses,
        "max_len": max_len
    }
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
        
    print(f"Local Brain Model saved successfully as '{MODEL_PATH}'.")
    print(f"Local Brain Vocab saved successfully as '{VOCAB_PATH}'.")


if __name__ == "__main__":
    train()
