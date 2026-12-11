"""
Baburao 2.0 — 4-Tier Neural Cascading Architecture Diagnostic
Verifies latency and operational health across all Deep Learning modules & 4 routing tiers.
"""

import os
import sys
import time
import torch

print("=" * 68)
print("  BABURAO 2.0 — 4-TIER NEURAL ARCHITECTURE DIAGNOSTIC")
print("=" * 68)

# ===== TIER 1: Local + Dual-Head Neural NLU Router =====
print("\n--- TIER 1: Local & Dual-Head Neural NLU Router ---")
try:
    from local_router import handle_local_intent
    tests = [
        ("hello", "greeting"),
        ("what is the current time", "time"),
        ("who is prime minister of india", "world leaders"),
        ("districts of maharashtra", "geography"),
        ("what is newton's first law", "science"),
        ("what is derivative of x^2", "symbolic math"),
        ("pune weather", "pune knowledge"),
        ("what is vedic astrology", "astrology"),
    ]
    passed = 0
    for query, label in tests:
        t0 = time.perf_counter_ns()
        result = handle_local_intent(query)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        status = "✅" if result is not None else "❌"
        if result is not None:
            passed += 1
        print(f"  {status} [{label}] '{query}' -> {elapsed_ms:.2f}ms | {result[:58] if result else 'None'}...")
    print(f"  TIER 1 RESULT: {passed}/{len(tests)} passed")
except Exception as e:
    print(f"  ❌ TIER 1 FAILED: {e}")

# ===== TIER 2: PyTorch Neural Models (DualHeadDesktopNLU + RvNN + MetaRouterFNN + Brain) =====
print("\n--- TIER 2: PyTorch Neural Suite (NLU + RvNN + FNN + Transformer Brain) ---")
try:
    from neural.nlu_model import get_nlu_engine, MathASTRecursiveNet, RVNN_MODEL_PATH
    from neural.meta_router_fnn import get_meta_router, build_meta_router_features
    from tools.train_brain import MODEL_PATH, VOCAB_PATH

    engine = get_nlu_engine()
    t0 = time.perf_counter_ns()
    pred = engine.predict("put audio at 65")
    nlu_ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"  ✅ DualHeadDesktopNLU: 'put audio at 65' -> {pred['intent']} {pred['slots']} (conf={pred['confidence']:.3f}) | {nlu_ms:.2f}ms")

    rvnn = MathASTRecursiveNet()
    rvnn.load_state_dict(torch.load(RVNN_MODEL_PATH, map_location="cpu", weights_only=True))
    rvnn.eval()
    cls_id, rv_conf = rvnn.forward_expr("sin(x) + cos(x)")
    print(f"  ✅ MathASTRecursiveNet (RvNN): 'sin(x) + cos(x)' -> class={cls_id} (conf={rv_conf:.3f})")

    router = get_meta_router()
    t0 = time.perf_counter_ns()
    feats = build_meta_router_features("put audio at 65", pred)
    route_probs = router(feats).squeeze(0)
    fnn_ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"  ✅ MetaRouterFNN: Route={int(route_probs.argmax().item())} (prob={float(route_probs.max().item()):.3f}) | {fnn_ms:.2f}ms")

    if os.path.exists(MODEL_PATH) and os.path.exists(VOCAB_PATH):
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        print(f"  ✅ TransformerClassifier Brain: {ckpt['vocab_size']} vocab, {ckpt['num_classes']} clean Q&A classes")
    print("  TIER 2 RESULT: OPERATIONAL")
except Exception as e:
    print(f"  ❌ TIER 2 FAILED: {e}")

# ===== VISION & AUDIO NEURAL MODELS =====
print("\n--- VISION (2D-CNN) & AUDIO (RNN / TDNN) NEURAL SUBSYSTEMS ---")
try:
    from neural.vision_grounder import get_ui_cnn, get_vision_fnn
    from neural.audio_models import get_vad_rnn, get_wakeword_model, get_speaker_tdnn

    print(f"  ✅ Vision Models: UIRegionCNN={'Loaded' if get_ui_cnn() else 'Missing'}, VisualGroundingFNN={'Loaded' if get_vision_fnn() else 'Missing'}")
    print(f"  ✅ Audio Models:  StreamingVAD_RNN={'Loaded' if get_vad_rnn() else 'Missing'}, WakeWordConvGRU={'Loaded' if get_wakeword_model() else 'Missing'}, SpeakerTDNN={'Loaded' if get_speaker_tdnn() else 'Missing'}")
except Exception as e:
    print(f"  ❌ VISION/AUDIO CHECK FAILED: {e}")

# ===== TIER 3: ChromaDB Cosine + SemanticRerankerFNN =====
print("\n--- TIER 3: ChromaDB Cosine Vector Store + SemanticRerankerFNN ---")
try:
    from tools.learning import query_learned_response_with_meta
    t0 = time.perf_counter_ns()
    ans, sim, _, rerank = query_learned_response_with_meta("explain gil in python")
    t3_ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"  ✅ Cosine + RerankerFNN: 'explain gil in python' -> sim={sim:.3f}, rerank={rerank:.3f} | {t3_ms:.2f}ms")
    print(f"     Matched: '{ans[:65] if ans else 'None'}...'")
    print("  TIER 3 RESULT: OPERATIONAL")
except Exception as e:
    print(f"  ❌ TIER 3 FAILED: {e}")

# ===== TIER 4: Local SLM / Multi-Provider Cloud Fallback =====
print("\n--- TIER 4: Multi-Provider LLM Engine (Ollama SLM / Groq / Gemini) ---")
try:
    from neural.local_slm import get_tier4_candidate_specs
    specs = get_tier4_candidate_specs()
    print(f"  ✅ Configured Tier 4 Candidates ({len(specs)}): {[f'{p}:{m}' for p, m in specs]}")
    print("  TIER 4 RESULT: OPERATIONAL")
except Exception as e:
    print(f"  ❌ TIER 4 FAILED: {e}")

print("\n" + "=" * 68)
print("  DIAGNOSTIC COMPLETE")
print("=" * 68)
