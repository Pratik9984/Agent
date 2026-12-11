import io
import os
import sys
import json
import wave
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


def _make_sine_wav_bytes(freq_hz: float = 220.0, duration_sec: float = 0.8, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = 0.4 * np.sin(2 * np.pi * freq_hz * t) + 0.2 * np.sin(2 * np.pi * (freq_hz * 2) * t)
    pcm16 = np.clip(sig * 32767, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class TestAgentComponents(unittest.TestCase):

    # --- 1. CORE NLP & INTENT NORMALIZATION ---

    def test_phonetic_normalization(self):
        """Test that Indian accent phonetic transcriptions are correctly normalized."""
        from routers.system_router import normalize_phonetics

        self.assertIn("open brave", normalize_phonetics("opon brave"))
        self.assertIn("open brave", normalize_phonetics("opan brave"))
        self.assertIn("move cursor to", normalize_phonetics("mu da cursor to"))
        self.assertIn("move cursor to", normalize_phonetics("mo da karsar to"))
        self.assertIn("youtube", normalize_phonetics("open u2"))
        self.assertIn("youtube", normalize_phonetics("u-du"))
        self.assertEqual("what do i love", normalize_phonetics("what do i low"))
        self.assertEqual("i live in pune", normalize_phonetics("i liu yin bune"))
        self.assertEqual("enable llm", normalize_phonetics("level dllm"))
        self.assertEqual("use gemini", normalize_phonetics("youtube, jimin"))

    # --- 2. SYSTEM CONTROL ROUTER ---

    @patch("routers.system_router.set_volume")
    @patch("routers.system_router.get_volume")
    def test_volume_intent_routing(self, mock_get_volume, mock_set_volume):
        from local_router import resolve_volume_brightness_intent

        mock_get_volume.return_value = "Current volume level is 50%."
        mock_set_volume.return_value = "Volume set to 70%."

        res = resolve_volume_brightness_intent("set volume to 70")
        self.assertEqual(res, "Volume set to 70%.")
        mock_set_volume.assert_called_with(70)

        resolve_volume_brightness_intent("volume up")
        mock_set_volume.assert_called_with(60)

        resolve_volume_brightness_intent("mute the system")
        mock_set_volume.assert_called_with(0)

    @patch("routers.system_router.set_brightness")
    @patch("routers.system_router.get_brightness")
    def test_brightness_intent_routing(self, mock_get_brightness, mock_set_brightness):
        from local_router import resolve_volume_brightness_intent

        mock_get_brightness.return_value = "Current brightness level is 40%."
        mock_set_brightness.return_value = "Screen brightness set to 80%."

        res = resolve_volume_brightness_intent("set brightness to 80")
        self.assertEqual(res, "Screen brightness set to 80%.")
        mock_set_brightness.assert_called_with(80)

        resolve_volume_brightness_intent("reduce brightness")
        mock_set_brightness.assert_called_with(30)

    # --- 3. AST CODE EXECUTION SANDBOX SECURITY ---

    def test_ast_code_sandbox_safe_execution(self):
        from tools.code_runner import run_python_code
        res = run_python_code("x = 10\ny = 20\nprint(x + y)")
        self.assertIn("STDOUT:\n30", res)

    def test_ast_code_sandbox_forbidden_imports(self):
        from tools.code_runner import validate_ast_safety, run_python_code

        is_safe, msg = validate_ast_safety("import os\nos.system('echo hack')")
        self.assertFalse(is_safe)
        self.assertIn("forbidden in sandbox", msg)

        res = run_python_code("import subprocess\nsubprocess.run(['dir'])")
        self.assertIn("AST Security Sandbox", res)

    def test_ast_code_sandbox_forbidden_calls(self):
        from tools.code_runner import validate_ast_safety

        is_safe, msg = validate_ast_safety("eval('2 + 2')")
        self.assertFalse(is_safe)
        self.assertIn("Security Violation", msg)

        is_safe_exec, _ = validate_ast_safety("exec('import os')")
        self.assertFalse(is_safe_exec)

    # --- 4. DESTRUCTIVE ACTION SAFEGUARDS (ISOLATED IN TEMPDIR) ---

    def test_file_ops_delete_file_trash_safeguard(self):
        import tools.file_ops as file_ops

        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = Path(tmpdir) / "test_trash_dummy.txt"
            test_file.write_text("dummy content", encoding="utf-8")
            temp_trash = Path(tmpdir) / ".trash_backup"
            with patch.object(file_ops, "TRASH_DIR", temp_trash):
                res = file_ops.delete_file(str(test_file))
                self.assertIn("trash backup safety folder", res)
                self.assertFalse(test_file.exists())
                self.assertEqual(len(list(temp_trash.iterdir())), 1)

    def test_system_info_protected_processes(self):
        from tools.system_info import kill_process
        res = kill_process("explorer.exe")
        self.assertIn("critical system process", res)

    # --- 5. FUZZY TOKEN OVERLAP MATCHER & KNOWLEDGE ENGINES ---

    def test_fuzzy_token_overlap_scoring(self):
        from routers.knowledge_router import fuzzy_match_knowledge

        sample_db = {
            "newton's first law": "Law of Inertia states objects remain at rest unless acted on.",
            "speed of light": "Approx 300,000 km/s in vacuum.",
        }
        match = fuzzy_match_knowledge("explain newton's first law to me", sample_db, threshold=0.5)
        self.assertIsNotNone(match)
        self.assertIn("Law of Inertia", match)

    def test_knowledge_updater_utility(self):
        import tools.knowledge_updater as ku

        with tempfile.TemporaryDirectory() as tmpdir:
            sci_file = Path(tmpdir) / "science.json"
            sci_file.write_text(json.dumps({"gravity": "Force between masses."}), encoding="utf-8")
            with patch.object(ku, "DATA_DIR", tmpdir):
                res = ku.update_knowledge_entry("science", "quantum entanglement", "Spooky action.")
                self.assertIn("Successfully updated", res)
                updated = json.loads(sci_file.read_text(encoding="utf-8"))
                self.assertEqual(updated["quantum entanglement"], "Spooky action.")

    def test_science_knowledge_queries(self):
        from routers.knowledge_router import resolve_science
        res_phys = resolve_science("what is newton's first law")
        self.assertIsNotNone(res_phys)
        self.assertIn("Inertia", res_phys)

        res_bio = resolve_science("what is mitochondria")
        self.assertIsNotNone(res_bio)
        self.assertIn("powerhouse", res_bio)

    def test_python_knowledge_queries(self):
        from routers.knowledge_router import resolve_python
        res_gil = resolve_python("what is gil in python")
        self.assertIsNotNone(res_gil)
        self.assertIn("Global Interpreter Lock", res_gil)

    def test_math_engine_symbolic_derivatives(self):
        from tools.math_engine import solve_symbolic_math
        res = solve_symbolic_math("derivative of x^2")
        self.assertIsNotNone(res)
        self.assertIn("2*x", res)

    def test_math_engine_symbolic_integrals(self):
        from tools.math_engine import solve_symbolic_math
        res = solve_symbolic_math("integral of x^2")
        self.assertIsNotNone(res)
        self.assertIn("x**3/3", res)

    def test_math_engine_arithmetic(self):
        from tools.math_engine import solve_arithmetic
        res = solve_arithmetic("calculate 50 * 12")
        self.assertIsNotNone(res)
        self.assertIn("600", res)

    def test_vedic_astrology_horoscope(self):
        from tools.astrology import generate_vedic_horoscope
        report = generate_vedic_horoscope("15/08/2002", "08:30 AM", "Pune")
        self.assertIn("Janma Rashi", report)
        self.assertIn("Janma Nakshatra", report)
        self.assertIn("Mangal Dosha", report)

    def test_tarot_card_reading_spreads(self):
        from tools.astrology import draw_tarot_reading
        tarot_1 = draw_tarot_reading(spread_type="1-card", question="Career guidance")
        self.assertIn("TAROT DAILY GUIDANCE", tarot_1)

        tarot_3 = draw_tarot_reading(spread_type="3-card")
        self.assertIn("PAST", tarot_3)
        self.assertIn("PRESENT", tarot_3)
        self.assertIn("FUTURE", tarot_3)

    def test_pune_knowledge_router(self):
        from routers.knowledge_router import resolve_pune
        res_w = resolve_pune("pune weather")
        self.assertIsNotNone(res_w)
        self.assertIn("tropical wet and dry", res_w)

        res_dam = resolve_pune("pune dams")
        self.assertIsNotNone(res_dam)
        self.assertIn("Khadakwasla", res_dam)

    def test_indian_geography_queries(self):
        from routers.knowledge_router import resolve_indian_geography
        res_st = resolve_indian_geography("how many states in india")
        self.assertIsNotNone(res_st)
        self.assertIn("28 States and 8 Union Territories", res_st)

    def test_indian_ministers_queries(self):
        from routers.knowledge_router import resolve_indian_ministers
        res_hm = resolve_indian_ministers("home minister of india")
        self.assertIsNotNone(res_hm)
        self.assertIn("Amit Shah", res_hm)

    def test_world_leaders_queries(self):
        from routers.knowledge_router import resolve_world_leaders
        res_pm = resolve_world_leaders("prime minister of india")
        self.assertIsNotNone(res_pm)
        self.assertIn("Narendra Modi", res_pm)

    # --- 6. PARSER & ROUTER INTEGRATION ---

    def test_parse_function_tag(self):
        from agent import parse_function_tag

        res = parse_function_tag('<function=kill_process>{"name_or_pid": "chrome.exe"}</function>')
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "kill_process")
        self.assertEqual(res[1], {"name_or_pid": "chrome.exe"})

        res_alt = parse_function_tag('<function=open_url,{"url":"https://google.com"}></function>')
        self.assertIsNotNone(res_alt)
        self.assertEqual(res_alt[0], "open_url")
        self.assertEqual(res_alt[1], {"url": "https://google.com"})

    def test_tokenizer_and_stemmer(self):
        from tools.train_brain import clean_and_tokenize, stem_word

        self.assertEqual(stem_word("running"), "runn")
        self.assertEqual(stem_word("classes"), "class")

        tokens = clean_and_tokenize("What is the time on the clock?")
        self.assertIn("what", tokens)
        self.assertIn("time", tokens)
        self.assertIn("clock", tokens)
        self.assertNotIn("is", tokens)
        self.assertNotIn("the", tokens)

    @patch("local_router.run_command")
    def test_local_router_actions(self, mock_run_command):
        from local_router import handle_local_intent

        mock_run_command.return_value = "Success"
        self.assertIn("assist you today", handle_local_intent("hello"))
        self.assertEqual(handle_local_intent("who are you"), "My name is Baburao, your offline desktop AI assistant.")
        self.assertEqual(handle_local_intent("who made you"), "I was built and created by Pratik.")
        self.assertEqual(handle_local_intent("what is my name"), "Your name is Pratik.")

        res_time = handle_local_intent("what is the current time")
        self.assertTrue(res_time and "time is" in res_time)

        res_date = handle_local_intent("what is today's date")
        self.assertTrue(res_date and "date is" in res_date)

    # --- 7. DEEP LEARNING ARCHITECTURE MODULES (CNN, RNN, RvNN, FNN, TRANSFORMER) ---

    def test_dual_head_neural_nlu_intent_and_slots(self):
        """Test CharCNN + Transformer + BiGRU + Dual FNN/BIO Slot Tagger predictions."""
        from neural.nlu_model import get_nlu_engine

        engine = get_nlu_engine()
        self.assertTrue(engine.load())

        p_vol = engine.predict("put audio at 65")
        self.assertEqual(p_vol["intent"], "SET_VOLUME")
        self.assertEqual(p_vol["slots"].get("LEVEL"), "65")
        self.assertGreaterEqual(p_vol["confidence"], 0.70)

        p_rad = engine.predict("switch bluetooth off")
        self.assertEqual(p_rad["intent"], "TOGGLE_RADIO")
        self.assertEqual(p_rad["slots"].get("RADIO"), "bluetooth")
        self.assertEqual(p_rad["slots"].get("STATE"), "off")

        p_open = engine.predict("please open brave browser")
        self.assertEqual(p_open["intent"], "OPEN_APP")
        self.assertIn("brave", p_open["slots"].get("APP", ""))

        p_qa = engine.predict("explain backpropagation and gradient descent")
        self.assertEqual(p_qa["intent"], "OPEN_REASONING_QA")

        # Verify unseen OOV entities in questions map to OPEN_REASONING_QA, NEVER battery/time
        p_linux = engine.predict("who invented linux")
        self.assertEqual(p_linux["intent"], "OPEN_REASONING_QA")

    def test_greeting_anchor_and_bare_topic_expansion(self):
        """Bare topic words must never be treated as greetings or window commands; they become definition requests."""
        from neural.nlu_model import has_valid_intent_anchor
        from agent import expand_bare_topic_query

        self.assertTrue(has_valid_intent_anchor("GREETING", "hiii", 0.0, 1))
        self.assertTrue(has_valid_intent_anchor("GREETING", "good morning baburao", 1.0, 3))
        self.assertFalse(has_valid_intent_anchor("GREETING", "windows", 1.0, 1))
        self.assertFalse(has_valid_intent_anchor("LIST_WINDOWS", "windows", 1.0, 1))
        self.assertTrue(has_valid_intent_anchor("LIST_WINDOWS", "list open windows", 1.0, 3))

        self.assertEqual(expand_bare_topic_query("linux"), "what is linux")
        self.assertEqual(expand_bare_topic_query("amazon prime"), "what is amazon prime")
        self.assertEqual(expand_bare_topic_query("open chrome"), "open chrome")
        self.assertEqual(expand_bare_topic_query("who invented linux"), "who invented linux")
        self.assertEqual(expand_bare_topic_query("पुणे"), "पुणे")

    def test_live_display_info_and_refusal_filter(self):
        """Display questions are answered from real hardware state; refusals are never cached."""
        from local_router import handle_local_intent
        from tools.train_brain import _is_garbage_response

        res = handle_local_intent("how many displays are connected now to this laptop")
        self.assertIsNotNone(res)
        self.assertRegex(res, r"\d+ displays? connected")
        self.assertTrue(_is_garbage_response("I don't have access to the hardware sensors or OS information on your laptop."))
        self.assertTrue(_is_garbage_response(res))

    def test_typo_tolerant_knowledge_and_zero_ood_misfire(self):
        """Test typo tolerance ('presedent of india') and zero false OS triggers on unseen questions."""
        from local_router import handle_local_intent
        from neural.nlu_model import resolve_neural_command

        pres = handle_local_intent("who is presedent of india")
        self.assertIsNotNone(pres)
        self.assertIn("Droupadi Murmu", pres)

        self.assertIsNone(resolve_neural_command("who invented linux"))
        self.assertIsNone(resolve_neural_command("who wrote hamlet"))
        self.assertIsNone(resolve_neural_command("what is the tallest mountain in africa"))

    @patch("routers.system_router.set_volume")
    @patch("routers.system_router.set_brightness")
    def test_pronoun_follow_up_control_context(self, mock_set_bright, mock_set_vol):
        """'set it to 100' after 'set brightness to 0' must adjust brightness, not volume."""
        from routers.system_router import resolve_system_intent

        mock_set_bright.side_effect = lambda lvl: f"Successfully set screen brightness to {lvl}%."
        mock_set_vol.side_effect = lambda lvl: f"Successfully set volume to {lvl}%."

        res1 = resolve_system_intent("set brightness to 0", "set brightness to 0")
        self.assertEqual(res1, "Successfully set screen brightness to 0%.")
        res2 = resolve_system_intent("set it to 100", "set it to 100")
        self.assertEqual(res2, "Successfully set screen brightness to 100%.")
        mock_set_vol.assert_not_called()

    @patch("tools.window_control.subprocess.Popen")
    def test_uwp_and_fuzzy_app_launcher(self, mock_popen):
        """Start Menu / UWP Store apps ('whatsapp', typo 'whatsap') launch via shell:AppsFolder."""
        import tools.window_control as wc

        fake_apps = {"whatsapp": ("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App")}
        with patch.object(wc, "_START_APPS_CACHE", fake_apps):
            res = wc.start_application("whatsap")
            self.assertEqual(res, "I have opened WhatsApp.")
            mock_popen.assert_called_with(["explorer.exe", r"shell:AppsFolder\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"])

    def test_ephemeral_and_uncertainty_not_cached(self):
        """Live tool snapshots and uncertain/hallucinated-advice replies must not be cached in learned_responses."""
        from tools.train_brain import _is_garbage_response
        from agent import Agent

        self.assertTrue(_is_garbage_response("I am not familiar with \"yung dsa\" as a well-known public figure."))
        self.assertTrue(_is_garbage_response("Here is what is currently running on your PC:\n- VLC"))
        self.assertTrue(_is_garbage_response("Since you already have Fast.com open in Google Chrome..."))

        ag = Agent.__new__(Agent)
        with patch("agent.learn_response") as mock_learn:
            ag._auto_learn_and_distill(
                "what is on display now",
                "You currently have 2 monitors and Chrome open.",
                "groq:qwen/qwen3.8-27b",
                [{"tool": "list_open_windows", "args": {}}],
            )
            mock_learn.assert_not_called()

    @patch("tools.system_info.test_internet_speed", return_value="Live Internet Speed Test:\n- Download Speed: 85.40 Mbps\n- Ping Latency: 12.3 ms")
    def test_internet_speed_routing(self, mock_speed):
        """'test the internet speed' routes to live speed test instead of cached advice."""
        from local_router import handle_local_intent

        res = handle_local_intent("test the internet speed")
        self.assertIn("Live Internet Speed Test", res)
        self.assertIn("85.40 Mbps", res)

    def test_compound_command_not_hijacked_as_single_app(self):
        """'open whatsapp and send hii too uday' must NOT be treated as a single app name in Tier 1/Tier 2."""
        from local_router import handle_local_intent
        from neural.nlu_model import resolve_neural_command, has_valid_intent_anchor
        from neural.local_slm import select_relevant_tools
        from tools import TOOL_FUNCTIONS

        self.assertIsNone(handle_local_intent("open whatsapp and send hii too uday"))
        self.assertIsNone(resolve_neural_command("open whatsapp and send hii too uday"))
        self.assertFalse(has_valid_intent_anchor("OPEN_APP", "open notepad and type hello", 1.0, 5))

        chosen_names = [fn.__name__ for fn in select_relevant_tools("open whatsapp and send hii too uday", TOOL_FUNCTIONS, [])]
        self.assertIn("send_whatsapp_message", chosen_names)
        self.assertIn("start_application", chosen_names)

    @patch("tools.window_control.open_whatsapp_chat", return_value="Opened WhatsApp chat for 'raj lokare'.")
    def test_open_whatsapp_chat_routing_and_non_app_guard(self, mock_open_chat):
        """'open chat of uday' & 'open whatsapp chat of raj lokare' must route to open_whatsapp_chat, not start_application."""
        from local_router import handle_local_intent
        from neural.nlu_model import has_valid_intent_anchor

        res1 = handle_local_intent("open chat of uday")
        mock_open_chat.assert_called_with("uday")
        self.assertIn("raj lokare", res1)

        res2 = handle_local_intent("open whatsapp chat of raj lokare")
        mock_open_chat.assert_called_with("raj lokare")
        self.assertIn("raj lokare", res2)

        with patch("tools.window_control.send_whatsapp_message", return_value="Opened WhatsApp and sent 'hii' to uday.") as mock_send_wa:
            res_wa1 = handle_local_intent("send hii to uday on whatsapp")
            mock_send_wa.assert_called_with("uday", "hii")
            self.assertIn("hii", res_wa1)

            handle_local_intent("open whatsapp and send Hello Uday to raj lokare")
            mock_send_wa.assert_called_with("raj lokare", "Hello Uday")

            handle_local_intent("send whatsapp message to Uday saying good morning")
            mock_send_wa.assert_called_with("Uday", "good morning")

        self.assertFalse(has_valid_intent_anchor("OPEN_APP", "open chat of uday", 0.5, 4))
        self.assertFalse(has_valid_intent_anchor("OPEN_APP", "open whatsapp chat of raj lokare", 0.5, 6))

    def test_rvnn_math_tree_lstm(self):
        """Test Binary Tree-LSTM Recursive Neural Network (RvNN) over parsed math ASTs."""
        import torch
        from neural.nlu_model import MathASTRecursiveNet, RVNN_MODEL_PATH

        rvnn = MathASTRecursiveNet()
        rvnn.load_state_dict(torch.load(RVNN_MODEL_PATH, map_location="cpu", weights_only=True))
        rvnn.eval()

        cls_num, conf_num = rvnn.forward_expr("50 * 12 - 7")
        self.assertEqual(cls_num, 0)
        self.assertGreater(conf_num, 0.5)

        cls_alg, conf_alg = rvnn.forward_expr("x^2 + 3 * x - 5")
        self.assertEqual(cls_alg, 1)
        self.assertGreater(conf_alg, 0.5)

        cls_trig, conf_trig = rvnn.forward_expr("sin(x) + cos(x)")
        self.assertEqual(cls_trig, 2)
        self.assertGreater(conf_trig, 0.5)

    def test_meta_router_and_reranker_fnns(self):
        """Test MetaRouterFNN, SemanticRerankerFNN (entity conflict rejection), and ProactiveHealthFNN."""
        import torch
        from neural.meta_router_fnn import (
            get_meta_router,
            score_semantic_pair,
            get_proactive_fnn,
        )

        router = get_meta_router()
        self.assertIsNotNone(router)

        # High NLU prob + complete slots -> Route 0 (EXECUTE_OS_TOOL)
        f_tool = torch.tensor([[0.95, 0.05, 0.90, 1.0, 0.0, 0.2, 0.1, 0.2, 0.2, 0.9, 0.0, 0.0]])
        self.assertEqual(int(router(f_tool).argmax(dim=-1).item()), 0)

        # Reranker accepts valid match and rejects entity collision
        good_score = score_semantic_pair("distance between sun and neptune", "distance between sun and neptune", 0.05)
        bad_score = score_semantic_pair("distance between sun and neptune", "distance between sun and earth", 0.20)
        self.assertGreater(good_score, 0.70)
        self.assertLess(bad_score, 0.35)

        proactive = get_proactive_fnn()
        self.assertIsNotNone(proactive)
        low_bat = torch.tensor([[0.12, -0.05, 0.0, 0.35, 0.55, 0.0, 0.2, 0.8]])
        self.assertEqual(int(proactive(low_bat).argmax(dim=-1).item()), 1)

    def test_vision_ui_cnn_and_grounding_fnn(self):
        """Test UIRegionCNN (2D-CNN) + VisualGroundingFNN candidate ranking."""
        from neural.vision_grounder import rank_screen_candidates

        fake_screen = np.full((600, 800, 3), 30, dtype=np.uint8)
        fake_ocr = [
            ([[50, 50], [150, 50], [150, 80], [50, 80]], "Cancel", 0.92),
            ([[300, 200], [420, 200], [420, 236], [300, 236]], "Sign In", 0.96),
        ]
        ranked = rank_screen_candidates("sign in button", fake_ocr, screen_rgb=fake_screen, screen_size=(800, 600))
        self.assertIsNotNone(ranked)
        self.assertEqual(ranked[1], "Sign In")
        self.assertGreater(ranked[2], 0.5)

    def test_audio_rnn_vad_wakeword_and_speaker_tdnn(self):
        """Test StreamingVAD_RNN, WakeWordConvGRU (1D-CNN+BiGRU), and SpeakerTDNN (1D-CNN d-vectors)."""
        from neural.audio_models import check_speech_activity_rnn, extract_speaker_embedding
        from voice import detect_wake_word_neural

        wav_bytes = _make_sine_wav_bytes(freq_hz=210.0, duration_sec=0.8)
        emb = extract_speaker_embedding(wav_bytes)
        self.assertIsNotNone(emb)
        self.assertEqual(len(emb), 128)
        norm = math.sqrt(sum(v * v for v in emb))
        self.assertAlmostEqual(norm, 1.0, places=3)

        self.assertIsInstance(check_speech_activity_rnn(wav_bytes), bool)
        wake_prob = detect_wake_word_neural(wav_bytes)
        self.assertTrue(0.0 <= wake_prob <= 1.0)

    def test_fastapi_dashboard_endpoints(self):
        """Test that all FastAPI REST endpoints respond cleanly without SQL column errors."""
        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        for ep in ["/api/status", "/api/facts", "/api/history", "/api/learned", "/api/command_logs", "/api/macros"]:
            resp = client.get(ep)
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertNotIn("error", body, f"Endpoint {ep} returned SQL/runtime error: {body}")

    def test_emoji_normalization_pipeline(self):
        """Test emoji normalization across input routing, NLU tokenization, TTS speech, and Devanagari preservation."""
        from config import normalize_emojis
        from routers.system_router import normalize_phonetics
        from neural.nlu_model import tokenize_for_nlu
        from tools.train_brain import clean_and_tokenize
        from voice import clean_text_for_speech

        self.assertEqual(normalize_emojis("Hi there! 👋 How can I help you?"), "Hi there! How can I help you?")
        self.assertEqual(normalize_emojis("Local Stack ✅", strip_all=False), "Local Stack [OK]")
        self.assertEqual(normalize_emojis("Local Stack ✅", strip_all=True), "Local Stack")

        # Preserve Marathi/Devanagari and math operators
        self.assertEqual(normalize_emojis("पुणे आणि आवाज वाढवा 😊"), "पुणे आणि आवाज वाढवा")
        self.assertEqual(normalize_emojis("√144 + π = 15.14 🎯"), "√144 + π = 15.14")

        # Input routing, NLU, Brain tokenizer, and TTS speech
        self.assertEqual(normalize_phonetics("hii 👋"), "hi")
        self.assertEqual(normalize_phonetics("👋"), "hello")
        self.assertEqual(normalize_phonetics("🔇"), "mute")
        self.assertEqual(tokenize_for_nlu("volume up 🔊"), ["volume", "up"])
        self.assertEqual(clean_and_tokenize("hello 😊"), ["hello"])
        self.assertEqual(clean_text_for_speech("Hi there! 👋"), "Hi there!")

    def test_whatsapp_cropped_ocr_selection(self):
        """Verify _open_and_select_whatsapp_contact uses cropped chat-pane OCR instead of full multi-monitor OCR."""
        import ctypes
        import types
        from tools import window_control

        fake_el = types.SimpleNamespace(handle=12345)

        def fake_get_window_rect(hwnd, ptr):
            rect = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_long * 4)).contents
            # 2000x1600 window starting at (0, 0), 200% DPI (192)
            rect[0], rect[1], rect[2], rect[3] = 0, 0, 2000, 1600
            return 1

        # Proportions matching live WhatsApp screenshot:
        # 19% (y=304) search bar 'raj lokare', 26% (y=416) 'Unread 41', 35% (y=560) 'Chats',
        # 42% (y=672) chat row 'Raj Lokare', 55% (y=880) 'Messages', 65% (y=1040) '@Raj Lokare'
        fake_ocr_results = [
            ([[180, 290], [380, 290], [380, 318], [180, 318]], "raj lokare", 0.97),
            ([[180, 404], [300, 404], [300, 428], [180, 428]], "Unread 41", 0.99),
            ([[110, 548], [190, 548], [190, 572], [110, 572]], "Chats", 0.85),
            ([[200, 656], [360, 656], [360, 688], [200, 688]], "Raj Lokare", 0.72),
            ([[110, 868], [210, 868], [210, 892], [110, 892]], "Messages", 0.99),
            ([[200, 1025], [360, 1025], [360, 1055], [200, 1055]], "@Raj Lokare", 0.95),
        ]

        with (
            patch("tools.window_control.find_elements", return_value=[fake_el]),
            patch("tools.window_control.launch_installed_app", return_value="Opened WhatsApp"),
            patch.object(ctypes.windll.user32, "ShowWindow", create=True),
            patch.object(ctypes.windll.user32, "SetForegroundWindow", create=True),
            patch.object(ctypes.windll.user32, "GetWindowRect", side_effect=fake_get_window_rect, create=True),
            patch.object(ctypes.windll.user32, "GetDpiForWindow", return_value=192, create=True),
            patch("pyautogui.hotkey"),
            patch("pyautogui.press"),
            patch("pyautogui.write"),
            patch("time.sleep"),
            patch("pywinauto.Application", side_effect=RuntimeError("force OCR fallback")),
            patch("tools.vision._grab_and_ocr", return_value=fake_ocr_results) as mock_ocr,
            patch("tools.vision._win32_move_and_click") as mock_click,
        ):
            ok, msg = window_control._open_and_select_whatsapp_contact("raj lokare")

        self.assertTrue(ok, msg)
        self.assertIn("Raj Lokare", msg)
        mock_ocr.assert_called_once()
        crop_rect = mock_ocr.call_args.kwargs.get("crop_rect")
        self.assertIsNotNone(crop_rect)
        # Left pane cropped proportionally: left=0, top=210, right=920, bottom=1240
        self.assertEqual(crop_rect, (0, 210, 920, 1240))
        mock_click.assert_called_once_with(280, 672)

    def test_groq_max_tokens_and_installed_apps_routing(self):
        """Verify Groq model_settings stay <= 800 max_tokens, installed-apps lists locally, and live queries never auto-learn."""
        from neural.local_slm import build_pydantic_agent_for_spec
        from local_router import handle_local_intent
        from agent import Agent

        os.environ.setdefault("GROQ_API_KEY", "dummy")
        p_agent = build_pydantic_agent_for_spec("groq", "qwen/qwen3.8-27b", "sys", [])
        self.assertEqual(p_agent.model_settings.get("timeout"), 15.0)
        self.assertLessEqual(p_agent.model_settings.get("max_tokens", 9999), 800)

        with patch("tools.window_control.list_installed_applications", return_value="Installed Applications (2 total):\n- Chrome\n- VS Code") as mock_list_apps:
            res = handle_local_intent("list all application in my laptop")
            mock_list_apps.assert_called_once()
            self.assertIn("Installed Applications", res)

        dummy_ag = Agent.__new__(Agent)
        with patch("agent.learn_response") as mock_learn, patch("neural.local_slm.record_distillation_example"):
            dummy_ag._auto_learn_and_distill("list all application in my laptop", "340 apps installed", "groq:qwen/qwen3.8-27b", [])
            mock_learn.assert_not_called()

    def test_draft_email_tool_and_selection(self):
        """Verify draft_email pastes To/Subject/Body into connected Mail (or mailto fallback) and Tier 1 routes draft & send."""
        from tools import TOOL_FUNCTIONS
        from tools.window_control import draft_email
        from neural.local_slm import select_relevant_tools
        from agent import Agent
        from local_router import handle_local_intent

        prompt = "write a mail to pratikshinde0165@gmail.com about you are best boy"
        chosen = [fn.__name__ for fn in select_relevant_tools(prompt, TOOL_FUNCTIONS, [])]
        self.assertIn("draft_email", chosen)

        # Fallback mailto path when no connected Mail UIA window appears
        with (
            patch("tools.window_control._compose_in_connected_mail_app", return_value=(False, "No window")),
            patch("os.startfile") as mock_startfile,
        ):
            res = draft_email("pratikshinde0165@gmail.com", "Appreciation Note", "Hi Pratik,\nYou are the best boy!")

        mock_startfile.assert_called_once()
        uri = mock_startfile.call_args.args[0]
        self.assertTrue(uri.startswith("mailto:pratikshinde0165%40gmail.com?subject=Appreciation%20Note&body="))
        self.assertIn("To: pratikshinde0165@gmail.com", res)

        # Connected Mail app path (pastes To, Subject, Body and clicks Send when send_now=True)
        class _FakeRect:
            def __init__(self, l, t, r, b):
                self.left, self.top, self.right, self.bottom = l, t, r, b

        class _FakeInfo:
            def __init__(self, ctype, name):
                self.control_type, self.name = ctype, name

        class _FakeCtrl:
            def __init__(self, ctype, name, rect):
                self._ctype, self._name, self._rect = ctype, name, _FakeRect(*rect)
                self.element_info = _FakeInfo(ctype, name)
            def friendly_class_name(self): return self._ctype
            # Simulate WebView2/UWP where window_text() is blank "" and ARIA label sits in element_info.name
            def window_text(self): return ""
            def rectangle(self): return self._rect

        fake_controls = [
            _FakeCtrl("Button", "New mail", (20, 80, 120, 110)),
            _FakeCtrl("Edit", "To", (350, 140, 800, 170)),
            _FakeCtrl("Edit", "Add a subject", (350, 185, 800, 215)),
            _FakeCtrl("Document", "Message body", (350, 240, 800, 500)),
            _FakeCtrl("Button", "Send", (350, 85, 420, 115)),
        ]

        class _FakeWinUIA:
            def descendants(self, control_type=None):
                if control_type is None:
                    return fake_controls
                return [c for c in fake_controls if c.friendly_class_name() == control_type]

        class _FakeApp:
            def __init__(self, backend="uia"): pass
            def connect(self, **kw): return self
            def window(self, **kw): return _FakeWinUIA()

        import ctypes, types
        fake_el = types.SimpleNamespace(handle=54321)
        pasted = []
        with (
            patch("tools.window_control.find_elements", return_value=[fake_el]),
            patch.object(ctypes.windll.user32, "ShowWindow", create=True),
            patch.object(ctypes.windll.user32, "SetForegroundWindow", create=True),
            patch.object(ctypes.windll.user32, "GetWindowRect", return_value=0, create=True),
            patch("tools.window_control.Application", _FakeApp),
            patch("tools.vision._win32_move_and_click") as mock_click,
            patch("tools.system_info.set_clipboard", side_effect=lambda txt: (pasted.append(txt), "OK")[1]),
            patch("pyautogui.hotkey"),
            patch("pyautogui.press"),
            patch("time.sleep"),
        ):
            res_mail = draft_email("pratikshinde0165@gmail.com", "Best Boy", "You are the best boy!", send_now=True)

        self.assertIn("Drafted and sent", res_mail)
        self.assertEqual(pasted, ["pratikshinde0165@gmail.com", "Best Boy", "You are the best boy!"])
        self.assertTrue(any(c.args == (385, 100) for c in mock_click.call_args_list))

        dummy_ag = Agent.__new__(Agent)
        with patch("agent.learn_response") as mock_learn, patch("neural.local_slm.record_distillation_example"):
            dummy_ag._auto_learn_and_distill(prompt, "Draft opened", "groq:qwen/qwen3.8-27b", [])
            mock_learn.assert_not_called()

        # Verify Tier 1 routes draft-only and draft-and-send variants cleanly
        with patch("tools.window_control.compose_and_open_email_draft", return_value="Opened connected Mail draft.") as mock_compose:
            handle_local_intent("write a mail to pratikshinde0165@gmail.com about you are best boy")
            mock_compose.assert_called_with("pratikshinde0165@gmail.com", "you are best boy", send_now=False)

            handle_local_intent("open mail and draft a mai to pratikshinde0165 the topic is you are best boy")
            mock_compose.assert_called_with("pratikshinde0165", "you are best boy", send_now=False)

            handle_local_intent("draft and send mail to pratikshinde0165@gmail.com about you are best boy using mail connected")
            mock_compose.assert_called_with("pratikshinde0165@gmail.com", "you are best boy", send_now=True)

        with patch("tools.window_control.send_open_mail_draft", return_value="Clicked Send in your open Mail compose window.") as mock_send_open:
            res_open = handle_local_intent("send this mail")
            mock_send_open.assert_called_once()
            self.assertIn("Clicked Send", res_open)

    def test_always_use_brave_browser(self):
        """Verify URLs, web shortcuts, and YouTube searches always launch via Brave Browser."""
        import config
        from local_router import handle_local_intent
        from tools.system_info import open_url

        fake_brave = r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"
        with (
            patch("config.get_brave_executable", return_value=fake_brave),
            patch("subprocess.Popen") as mock_popen,
        ):
            self.assertTrue(config.open_url_in_brave("youtube.com"))
            mock_popen.assert_called_once()
            self.assertEqual(mock_popen.call_args.args[0], [fake_brave, "https://youtube.com"])

        with patch("config.open_url_in_brave", return_value=True) as mock_brave:
            res_yt = handle_local_intent("open youtube")
            self.assertIn("Brave Browser", res_yt)
            mock_brave.assert_called_with("https://www.youtube.com/")

            res_search = handle_local_intent("search lo-fi beats on youtube")
            self.assertIn("Brave Browser", res_search)
            mock_brave.assert_called_with("https://www.youtube.com/results?search_query=lo-fi+beats")

            res_url = open_url("https://github.com")
            self.assertIn("Brave Browser", res_url)
            mock_brave.assert_called_with("https://github.com")

        # Verify 'play <song> on brave on you tube' strips trailing browser modifiers and opens /watch?v=
        class _FakeResp:
            def read(self):
                return b'{"videoRenderer":{"videoId":"dQw4w9WgXcQ"}}'

        with (
            patch("urllib.request.urlopen", return_value=_FakeResp()),
            patch("config.open_url_in_brave", return_value=True) as mock_brave_play,
        ):
            res_play = handle_local_intent("play yeda yung song on brave on you tube")
            self.assertIn("Playing 'yeda yung song' on YouTube in Brave Browser", res_play)
            mock_brave_play.assert_called_once_with("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    def test_compound_facts_rag_self_knowledge_and_bare_topic_guards(self):
        """Verify compound facts normalize all pronouns, RAG/Baburao queries resolve locally, and conversational noise isn't expanded."""
        from local_router import handle_local_intent
        from agent import expand_bare_topic_query
        from tools.train_brain import _is_garbage_response

        with (
            patch("routers.learning_router.learn_fact", side_effect=lambda f: f"Got it, {f.replace(chr(39), '')}.") as mock_fact,
            patch("routers.learning_router.learn_response"),
        ):
            res_fact = handle_local_intent("my age is 21 and my birth date is 15 march 2005")
            self.assertEqual(mock_fact.call_count, 2)
            self.assertEqual(mock_fact.call_args_list[0].args[0], "User's age is 21")
            self.assertEqual(mock_fact.call_args_list[1].args[0], "User's birth date is 15 march 2005")
            self.assertNotIn("my birth", res_fact.lower())

        self.assertIn("ChromaDB", handle_local_intent("are you using rag?"))
        self.assertIn("DualHeadDesktopNLU", handle_local_intent("what type of deep learning model are you using?"))
        self.assertIn("Baburao 2.0", handle_local_intent("I am asking you about baburao"))
        self.assertEqual(expand_bare_topic_query("not ever, mine"), "not ever, mine")
        self.assertTrue(_is_garbage_response("I don't have your age on file."))
        self.assertTrue(_is_garbage_response("I am based on the Solar LLM."))

    def test_conversational_context_and_followup_routing(self):
        """Verify previous input/output tracking, Tier 1 entity-swap follow-ups, and Tier 4 context injection."""
        from local_router import (
            clear_conversation_context,
            record_conversation_turn,
            handle_local_intent,
            is_contextual_followup,
        )
        from agent import Agent

        clear_conversation_context()
        record_conversation_turn("who is prime minister of india", "The Prime Minister of India is Narendra Modi.")

        prev_in = handle_local_intent("what did i just ask?")
        self.assertIn("who is prime minister of india", prev_in)

        prev_out = handle_local_intent("what did you say?")
        self.assertIn("Narendra Modi", prev_out)

        hist_sum = handle_local_intent("summarize our conversation")
        self.assertIn("Recent conversation context", hist_sum)

        # Follow-up entity swap resolves in Tier 1 knowledge router
        pm_pak = handle_local_intent("and pakistan?")
        self.assertIsNotNone(pm_pak)
        self.assertIn("Shehbaz Sharif", pm_pak)

        record_conversation_turn("what is distance between sun and earth", "approx 149.6 million km")
        dist_mars = handle_local_intent("what about mars?")
        self.assertIsNotNone(dist_mars)
        self.assertIn("million", dist_mars.lower())

        # Follow-ups skip Tier 3 static cache, inject previous turns into Tier 4, and never auto-learn
        self.assertTrue(is_contextual_followup("tell me more about it"))
        ag = Agent.__new__(Agent)
        ag.messages = []
        ag.last_assistant_reply = ""
        ag.facts_prompt = ""
        ag.local_brain_model = None
        ag.local_brain_vocab = None
        ag.last_query_time = 0.0
        ag._load_facts_prompt = lambda: "\nUSER FACTS:\n- User's age is 21\n"

        captured_inputs = []

        class _FakeResult:
            output = "Based on Mars's orbit from our previous turn, it takes 687 days."
            def new_messages(self): return []

        def _fake_run(current_input):
            captured_inputs.append(current_input)
            return _FakeResult(), "groq:qwen/qwen3.8-27b"

        ag._run_pydantic_agent_sync = _fake_run
        with (
            patch("tools.database.log_conversation"),
            patch("tools.learning.query_learned_response_with_meta") as mock_chroma,
            patch("agent.learn_response") as mock_auto_learn,
            patch("neural.local_slm.record_distillation_example"),
        ):
            reply, tier = ag.send_with_meta("tell me more about it")

        mock_chroma.assert_not_called()
        mock_auto_learn.assert_not_called()
        self.assertIn("687 days", reply)
        self.assertIn("RECENT CONVERSATION CONTEXT", captured_inputs[0])
        self.assertIn("distance between sun and earth", captured_inputs[0])
        self.assertIn("approx 149.6 million km", captured_inputs[0])
        clear_conversation_context()

    def test_local_opencv_dl_image_and_tab_vision(self):
        """Verify local OpenCV + YOLOv8 + EasyOCR + UIRegionCNN extraction for dropped image paths, opened tabs, and brightness context."""
        import tempfile
        import numpy as np
        import cv2
        from local_router import (
            handle_local_intent,
            clear_conversation_context,
            record_conversation_turn,
        )
        from agent import expand_bare_topic_query

        clear_conversation_context()

        # 1. Never corrupt URLs or PowerShell file drops into "what is ..."
        self.assertEqual(expand_bare_topic_query("https://www.hotstar.com/home"), "https://www.hotstar.com/home")
        sample_drop = "& 'c:\\Users\\prati\\OneDrive\\Pictures\\Dipex logo.png'"
        self.assertEqual(expand_bare_topic_query(sample_drop), sample_drop)

        # 2. Generate a real synthetic PNG logo image locally and analyze via Tier 1 OpenCV + DL models
        img = np.full((240, 480, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (460, 220), (200, 90, 20), 6)  # Blue border in BGR
        cv2.circle(img, (90, 120), 42, (0, 140, 255), -1)           # Orange circle in BGR
        cv2.putText(img, "DIPEX", (165, 138), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 5, cv2.LINE_AA)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, img)
            res = handle_local_intent(f"& '{tmp_path}'")
            self.assertIsNotNone(res)
            self.assertIn("Local Deep Learning & OpenCV Analysis", res)
            self.assertIn("480x240 px", res)
            self.assertIn("OpenCV Dominant Colors", res)
            self.assertIn("EasyOCR CRNN Extracted Text", res)
            self.assertIn("YOLOv8 CNN Object Detection", res)
            self.assertIn("UIRegionCNN Classification", res)
            self.assertIn("DIPEX", res.upper())

            # 3. Record turn and verify "i have opened image in other tab extract the details and features from it"
            # is NOT hijacked as a personal fact and runs local OpenCV + DL analysis on tab + context image
            record_conversation_turn(f"& '{tmp_path}'", res)
            with patch("tools.vision._capture_other_tab_or_screen_bgr", return_value=(img, "Open Tab/Window ('Brave - Image')")):
                tab_res = handle_local_intent("i have opened image in other tab extract the details and features from it")
            self.assertIsNotNone(tab_res)
            self.assertNotIn("Got it, you have", tab_res)
            self.assertIn("Local Deep Learning & OpenCV Analysis", tab_res)
            self.assertIn("DIPEX", tab_res.upper())
        finally:
            clear_conversation_context()
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        # 4. Hardware context retention when omitting "it": increase brightness -> set to 100
        with (
            patch("routers.system_router.get_brightness", return_value="60%"),
            patch("routers.system_router.set_brightness", return_value="Successfully set screen brightness to 100%.") as mock_set_b,
            patch("routers.system_router.set_volume") as mock_set_v,
        ):
            handle_local_intent("increase brightness")
            lvl_res = handle_local_intent("set to 100")
            self.assertIn("brightness", lvl_res.lower())
            mock_set_b.assert_called_with(100)
            mock_set_v.assert_not_called()

    def test_local_pdf_generation_and_gibberish_context(self):
        """Verify local PDF generation from pasted text, previous answers, and images without cloud request_limit errors."""
        import tempfile
        from pathlib import Path
        from PIL import Image
        from local_router import (
            handle_local_intent,
            clear_conversation_context,
            record_conversation_turn,
            is_gibberish_input,
            is_contextual_followup,
        )
        from agent import expand_bare_topic_query
        from tools import TOOL_FUNCTIONS
        from neural.local_slm import select_relevant_tools

        clear_conversation_context()

        # 1. Capability check & gibberish detection (never rewritten to 'what is ...')
        cap_reply = handle_local_intent("can you generate pdf")
        self.assertIsNotNone(cap_reply)
        self.assertIn("generate PDFs directly offline", cap_reply)

        gib = "gdkjndhdsjhdkhd gdk gyudgkjsgakjuhsjygvdydg"
        self.assertTrue(is_gibberish_input(gib))
        self.assertFalse(is_gibberish_input("pratikshinde maharashtra cryptocurrency"))
        self.assertEqual(expand_bare_topic_query(gib), gib)
        self.assertTrue(is_contextual_followup("convert this text to pdf"))

        # 2. Tier 4 tool selector exposes generate_pdf on topic-authoring PDF prompts
        chosen_tools = select_relevant_tools("generate a 1-page summary pdf on Nikola Tesla", TOOL_FUNCTIONS, [])
        chosen_names = [fn.__name__ for fn in chosen_tools]
        self.assertIn("generate_pdf", chosen_names)

        # 3. End-to-end offline PDF creation inside an isolated temp directory
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir_path = Path(tmp_dir)
            with patch("tools.pdf_generator._default_pdf_dir", return_value=tmp_dir_path):
                # 3a. Exact user scenario: raw text turn -> "convert this text to pdf"
                gib_reply = handle_local_intent(gib)
                self.assertIn("session context", gib_reply)
                record_conversation_turn(gib, gib_reply)

                pdf_res = handle_local_intent("convert this text to pdf")
                self.assertIsNotNone(pdf_res)
                self.assertIn("Successfully generated PDF:", pdf_res)
                out_pdf_1 = Path(pdf_res.split("Successfully generated PDF:")[1].strip())
                self.assertTrue(out_pdf_1.exists())
                raw_bytes_1 = out_pdf_1.read_bytes()
                self.assertTrue(raw_bytes_1.startswith(b"%PDF-1.4"))
                self.assertIn(b"gdkjndhdsjhdkhd", raw_bytes_1)

                # 3b. Normal Q&A turn -> "save your last answer as pdf"
                record_conversation_turn("how ai works", "# Artificial Intelligence\n- Learns patterns from data.\n- Uses neural networks.")
                ans_pdf_res = handle_local_intent("save your last answer as pdf")
                self.assertIn("Successfully generated PDF:", ans_pdf_res)
                out_pdf_2 = Path(ans_pdf_res.split("Successfully generated PDF:")[1].strip())
                self.assertTrue(out_pdf_2.exists())
                self.assertIn(b"Artificial Intelligence", out_pdf_2.read_bytes())

                # 3c. Local Image -> PDF conversion
                sample_img = tmp_dir_path / "sample_logo.png"
                Image.new("RGBA", (300, 180), (30, 120, 220, 255)).save(sample_img)
                img_pdf_res = handle_local_intent(f"convert '{sample_img}' to pdf")
                self.assertIn("Successfully converted image", img_pdf_res)
                expected_img_pdf = tmp_dir_path / "sample_logo.pdf"
                self.assertTrue(expected_img_pdf.exists())
                self.assertTrue(expected_img_pdf.read_bytes().startswith(b"%PDF-"))

        clear_conversation_context()

    def test_knowledge_router_word_boundaries_no_substring_hijack(self):
        """Ensure short glossary keys like 'rna' never match inside words like 'external' or hijack shopping/task queries."""
        from local_router import handle_local_intent, clear_conversation_context

        clear_conversation_context()

        # Substring & conversational task queries must NOT trigger glossary entries
        self.assertIsNone(handle_local_intent("i want ti buy an external ssd"))
        self.assertIsNone(handle_local_intent("i want to buy an external ssd for my Pc"))
        self.assertIsNone(handle_local_intent("why does my python pip command fail behind a corporate proxy"))
        self.assertIsNone(handle_local_intent("i am working on a samsung display integration"))

        # Legitimate glossary & definition queries still resolve cleanly in Tier 1
        rna_ans = handle_local_intent("what is rna")
        self.assertIsNotNone(rna_ans)
        self.assertIn("Ribonucleic Acid", rna_ans)

        dna_ans = handle_local_intent("define dna")
        self.assertIsNotNone(dna_ans)
        self.assertIn("Deoxyribonucleic", dna_ans)

    def test_followup_fragments_truncation_guard_and_self_limits(self):
        """Verify prepositional/detail follow-ups, Groq reasoning settings, history compaction, truncation filter, and honest limitations."""
        from local_router import (
            handle_local_intent,
            clear_conversation_context,
            record_conversation_turn,
            is_contextual_followup,
        )
        from agent import Agent, expand_bare_topic_query, _is_truncated_reply
        from neural.local_slm import build_pydantic_agent_for_spec

        clear_conversation_context()

        # 1. Prepositional / detail follow-ups are marked contextual and never expanded into 'what is ...'
        for frag in ("in more detail", "of local agent", "for my pc", "in marathi", "with examples"):
            self.assertTrue(is_contextual_followup(frag), f"Expected contextual=True for {frag!r}")
            self.assertEqual(expand_bare_topic_query(frag), frag)

        # 2. Truncation detector catches mid-heading, ellipsis ('...'), numbered stub, open table row, and mid-sentence cutoffs
        self.assertTrue(_is_truncated_reply("## 1. What AI Means\n\n##"))
        self.assertTrue(_is_truncated_reply("### 2 · Why RAG exists (the problem it solves)\n\n..."))
        self.assertTrue(_is_truncated_reply("Just tell me:\n\n1. **Capacity**"))
        self.assertTrue(_is_truncated_reply("| Browser | • Navigate to URL<br>• Login to a site"))
        self.assertTrue(_is_truncated_reply("A" * 240 + " hard to explain *why"))
        self.assertFalse(_is_truncated_reply("Baburao 2.0 persists memory across sessions in SQLite and ChromaDB."))

        # 3. Accurate capabilities & limitations (including contextual 'what are your limitations' -> 'of local agent')
        caps = handle_local_intent("what type of task can you perform")
        self.assertIsNotNone(caps)
        self.assertIn("Baburao 2.0", caps)
        self.assertIn("generate_pdf", caps)

        lims = handle_local_intent("what are your limitations")
        self.assertIsNotNone(lims)
        self.assertIn("Baburao 2.0", lims)
        self.assertNotIn("no real memory between sessions", lims.lower())

        record_conversation_turn("what are your limitations", lims)
        lims_followup = handle_local_intent("of local agent")
        self.assertEqual(lims_followup, lims)

        # 4. Groq reasoning effort & whole-turn history window (never injecting '...' into assistant ModelResponse history)
        os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy")
        qwen_agent = build_pydantic_agent_for_spec("groq", "qwen/qwen3.8-27b", "sys", [])
        self.assertEqual(qwen_agent.model_settings.get("groq_reasoning_effort"), "none")
        self.assertEqual(qwen_agent.model_settings.get("max_tokens"), 800)

        gpt_agent = build_pydantic_agent_for_spec("groq", "openai/gpt-oss-120b", "sys", [])
        self.assertEqual(gpt_agent.model_settings.get("groq_reasoning_effort"), "low")
        self.assertEqual(gpt_agent.model_settings.get("max_tokens"), 2048)

        ag = Agent.__new__(Agent)
        ag.messages = []
        for idx in range(8):
            ag.add_local_message("user", f"question {idx}")
            ag.add_local_message("assistant", f"answer {idx} " + ("x" * 1200) + ".")
        ag._truncate_history()
        self.assertLessEqual(len(ag.messages), 6)  # <= 3 complete (user, assistant) pairs
        for msg in ag.messages:
            for part in msg.parts:
                self.assertFalse(str(getattr(part, "content", "")).endswith("..."))

        # 5. Automatic seamless continuation when primary Tier 4 output hits max_tokens / cutoff
        ag.last_assistant_reply = ""
        ag.facts_prompt = ""
        ag.local_brain_model = None
        ag.local_brain_vocab = None
        ag.last_query_time = 0.0

        class _CutoffMsg:
            finish_reason = "length"
            parts = []

        class _CutoffResult:
            output = "### 1. What RAG Is\nRAG retrieves local vectors before generation.\n\n### 2. Why RAG Exists\n..."
            def new_messages(self): return [_CutoffMsg()]

        class _ContAgent:
            def run_sync(self, *_a, **_kw):
                class _R:
                    output = "It grounds answers in your local ChromaDB and SQLite memory so the model stays accurate."
                return _R()

        ag._run_pydantic_agent_sync = lambda _inp: (_CutoffResult(), "groq:qwen/qwen3.8-27b")
        with (
            patch("tools.database.log_conversation"),
            patch("tools.learning.query_learned_response_with_meta", return_value=(None, 0.0, 0.0, 0.0)),
            patch("agent.learn_response"),
            patch("neural.local_slm.record_distillation_example"),
            patch("neural.local_slm.build_pydantic_agent_for_spec", return_value=_ContAgent()),
            patch("neural.local_slm.get_tier4_candidate_specs", return_value=[("groq", "qwen/qwen3.8-27b"), ("groq", "openai/gpt-oss-120b")]),
        ):
            full_reply, tier_lbl = ag.send_with_meta("explain rag and how you use it locally")

        self.assertNotIn("\n...", full_reply)
        self.assertIn("grounds answers in your local ChromaDB", full_reply)
        self.assertIn("groq:openai/gpt-oss-120b", tier_lbl)

        clear_conversation_context()

    def test_optimized_voice_pipeline_dsp_vad_asr_and_tts(self):
        """Verify fast DSP denoising, offline Silero VAD, cached Mel/float32 biometrics, in-memory ASR flags, Groq timeout, and TTS preemption."""
        import time
        import types
        import voice
        from neural.audio_models import (
            StreamingSileroVAD,
            _MEL_TRANSFORMS,
            check_speech_activity_silero,
            extract_speaker_embedding,
        )

        sr = 16000
        t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)

        # 1. DSP preprocessing removes DC offset + 30 Hz hum, preserves voice band, and never amplifies silence
        dc_plus_hum = (0.35 + 0.12 * np.sin(2 * np.pi * 30.0 * t)).astype(np.float32)
        cleaned_hum = voice.preprocess_audio_float32(dc_plus_hum, sample_rate=sr)
        self.assertLess(abs(float(np.mean(cleaned_hum))), 0.02)
        self.assertLess(float(np.sqrt(np.mean(cleaned_hum[sr // 4 :] ** 2))), 0.05)

        quiet_voice = (0.004 * np.sin(2 * np.pi * 400.0 * t)).astype(np.float32)
        cleaned_voice = voice.preprocess_audio_float32(quiet_voice, sample_rate=sr)
        self.assertGreater(float(np.sqrt(np.mean(cleaned_voice ** 2))), 0.03)
        self.assertLessEqual(float(np.max(np.abs(cleaned_voice))), 1.0)

        silence = (np.random.default_rng(0).normal(0, 0.0005, size=sr // 2)).astype(np.float32)
        cleaned_sil = voice.preprocess_audio_float32(silence, sample_rate=sr)
        self.assertLess(float(np.max(np.abs(cleaned_sil))), 0.01)

        wav_in = _make_sine_wav_bytes(freq_hz=300.0, duration_sec=0.5, sr=sr)
        wav_out = voice.denoise_audio_bytes(wav_in)
        self.assertTrue(wav_out.startswith(b"RIFF"))

        # 2. Offline Silero VAD & zero-copy float32 SpeakerTDNN + cached MelSpectrogram
        vad = StreamingSileroVAD()
        self.assertTrue(vad.is_available())
        sil_prob = vad.score_frame(np.zeros(512, dtype=np.float32))
        self.assertLess(sil_prob, 0.35)
        self.assertFalse(check_speech_activity_silero(np.zeros(sr, dtype=np.float32), sample_rate=sr))

        emb_arr = extract_speaker_embedding(cleaned_voice, sample_rate=sr)
        self.assertIsNotNone(emb_arr)
        self.assertEqual(len(emb_arr), 128)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in emb_arr)), 1.0, places=3)
        self.assertIn((16000, 40), _MEL_TRANSFORMS)

        # 3. Speech text cleanup strips URLs & markdown links while keeping readable labels and sentence boundaries
        cleaned_txt = voice.clean_text_for_speech("Check [Brave Docs](https://brave.com/docs) at https://example.com/a/b! 👋")
        self.assertEqual(cleaned_txt, "Check Brave Docs at!")
        long_txt = "First sentence! Second sentence? " + ("Detailed technical explanation. " * 20)
        short_txt = voice.clean_text_for_speech(long_txt)
        self.assertIn("First sentence! Second sentence?", short_txt)
        self.assertIn("printed the full details in the terminal", short_txt)

        # 4. In-memory Faster-Whisper flags & hallucination filter
        captured_calls = []

        class _FakeWhisper:
            def transcribe(self, audio, **kwargs):
                captured_calls.append((audio, kwargs))
                seg = types.SimpleNamespace(text=" Open Brave browser ", no_speech_prob=0.05, avg_logprob=-0.2)
                return [seg], None

        with patch.object(voice, "get_whisper_model", return_value=_FakeWhisper()):
            out_txt = voice.transcribe_audio_array(cleaned_voice)

        self.assertEqual(out_txt, "Open Brave browser")
        self.assertIsInstance(captured_calls[0][0], np.ndarray)
        kw = captured_calls[0][1]
        self.assertEqual(kw["beam_size"], 1)
        self.assertFalse(kw["word_timestamps"])
        self.assertFalse(kw["without_timestamps"])
        self.assertFalse(kw["vad_filter"])
        self.assertEqual(kw["max_new_tokens"], 64)
        self.assertEqual(kw["no_repeat_ngram_size"], 3)
        self.assertNotIn("hotwords", kw)
        self.assertTrue(voice._is_repetitive_hallucination("YouTube Marathi Chrome WhatsApp Bluetooth WiFi Chrome WhatsApp"))
        self.assertFalse(voice._is_repetitive_hallucination("Open Brave browser and set volume to 70"))

        # Hallucinated / high no_speech_prob segments are filtered out
        class _FakeHallucinationWhisper:
            def transcribe(self, audio, **kwargs):
                return [types.SimpleNamespace(text="Thank you for watching.", no_speech_prob=0.1, avg_logprob=-0.2)], None

        with patch.object(voice, "get_whisper_model", return_value=_FakeHallucinationWhisper()):
            self.assertEqual(voice.transcribe_audio_array(cleaned_voice), "")

        # 5. Groq fallback uses whisper-large-v3-turbo with strict timeout <= 15s
        groq_calls = []

        class _FakeGroqTranscriptions:
            def create(self, **kwargs):
                groq_calls.append(kwargs)
                return types.SimpleNamespace(text="set volume to 50")

        fake_groq = types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=_FakeGroqTranscriptions()))
        with patch.object(voice, "get_whisper_model", side_effect=RuntimeError("offline")):
            groq_txt = voice.transcribe_audio_array(cleaned_voice, groq_client=fake_groq)

        self.assertEqual(groq_txt, "set volume to 50")
        self.assertEqual(groq_calls[0]["model"], "whisper-large-v3-turbo")
        self.assertEqual(groq_calls[0]["language"], "en")
        self.assertLessEqual(groq_calls[0]["timeout"], 15.0)

        # 6. Offline-first fast-fail (<5ms) when cached failure flag is set
        orig_wf = voice._local_whisper_failed
        orig_pf = voice._local_piper_failed
        try:
            voice._local_whisper_failed = True
            t0 = time.perf_counter()
            with self.assertRaises(RuntimeError):
                voice.get_whisper_model()
            self.assertLess((time.perf_counter() - t0) * 1000.0, 5.0)

            voice._local_piper_failed = True
            t0 = time.perf_counter()
            with self.assertRaises(RuntimeError):
                voice.get_piper_voice()
            self.assertLess((time.perf_counter() - t0) * 1000.0, 5.0)
        finally:
            voice._local_whisper_failed = orig_wf
            voice._local_piper_failed = orig_pf

        # 7. Streaming TTS preemption, stop_speaking generation increment & live telemetry metrics
        gen_before = voice._speech_generation
        voice.stop_speaking()
        self.assertGreater(voice._speech_generation, gen_before)
        self.assertTrue(voice._speech_stop_event.is_set())
        metrics = voice.get_voice_metrics()
        for k in ("piper_loaded", "whisper_loaded", "silero_vad_loaded", "fillers_cached", "last_asr_ms", "last_tts_ttfa_ms"):
            self.assertIn(k, metrics)

        # 8. Wake-word prefix stripping routes spoken commands straight into Tier 1 (<5ms) while keeping standalone greetings
        from routers.system_router import normalize_phonetics
        from local_router import handle_local_intent

        self.assertEqual(normalize_phonetics("Hey, Baburao open Brave"), "open brave")
        self.assertEqual(normalize_phonetics("Baburao, set volume to 50"), "set volume to 50")
        self.assertEqual(normalize_phonetics("Hey Baburao"), "hey baburao")
        self.assertEqual(normalize_phonetics("Baburao is awesome"), "baburao is awesome")
        with patch("routers.system_router.launch_common_app", return_value="I have opened Brave Browser.") as mock_launch:
            t1_res = handle_local_intent("Hey, Baburao open Brave")
            mock_launch.assert_called_with("brave")
            self.assertIn("Brave Browser", t1_res)

        # 9. Dashboard voice endpoints (/api/voice/status and /api/voice/listen)
        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        st = client.get("/api/voice/status")
        self.assertEqual(st.status_code, 200)
        self.assertEqual(st.json().get("status"), "online")
        self.assertIn("active_whisper_model", st.json())

        with (
            patch("server.listen_and_transcribe", return_value="who made you"),
            patch("server.speak_async") as mock_speak_async,
        ):
            lr = client.post("/api/voice/listen", json={"speak_reply": True})
        self.assertEqual(lr.status_code, 200)
        body = lr.json()
        self.assertEqual(body.get("status"), "ok")
        self.assertEqual(body.get("transcript"), "who made you")
        self.assertIn("Pratik", body.get("reply", ""))
        mock_speak_async.assert_called_once()

    def test_negation_safety_fast_search_and_caching(self):
        """Verify negation guard, safe discourse correction, parallel cached web_search, HTTP-first fetch, play_youtube tool, singleton ChromaDB, and stop_event."""
        import threading
        import time
        from routers.system_router import (
            is_negated_command,
            strip_discourse_correction,
            normalize_phonetics,
        )
        from local_router import handle_local_intent
        from neural.local_slm import select_relevant_tools
        from tools import TOOL_FUNCTIONS
        import tools.browser_automation as ba
        from tools.vector_store import get_chroma_client, embed_query_cached, _EMBED_CACHE
        import voice

        # 1. Negation guard blocks prohibited actions while preserving exact words
        for neg in (
            "don't open brave",
            "do not open chrome",
            "no, don't play song of sambata",
            "please do not mute",
            "never delete that file",
            "no, do not turn off wifi",
        ):
            self.assertTrue(is_negated_command(neg), f"Expected negated=True for {neg!r}")
            self.assertEqual(strip_discourse_correction(neg), neg)

        # Quantifiers ('no sound', 'no wifi', 'no thanks') and mid-sentence 'no' stay untouched
        for keep in ("no sound", "no wifi", "no thanks", "no", "is there no oxygen on mars"):
            self.assertEqual(strip_discourse_correction(keep), keep)

        # Discourse correction ('No, play ...') resolves directly in Tier 1 without global stop-word stripping
        self.assertEqual(
            normalize_phonetics("No, Play Song of Sambata, the Marathi rapper."),
            "no, play song of sambata, the marathi rapper",
        )
        self.assertEqual(
            strip_discourse_correction("no, play song of sambata, the marathi rapper"),
            "play song of sambata, the marathi rapper",
        )
        with patch("config.play_youtube_in_brave", return_value="Playing 'sambata' on YouTube in Brave Browser.") as mock_play:
            res_play = handle_local_intent("No, Play Song of Sambata, the Marathi rapper.")
            mock_play.assert_called_once_with("song of sambata, the marathi rapper")
            self.assertIn("Brave Browser", res_play)

            # Negated play must NEVER trigger play_youtube_in_brave
            mock_play.reset_mock()
            res_neg = handle_local_intent("No, don't play song of Sambata")
            self.assertIsNone(res_neg)
            mock_play.assert_not_called()

        with patch("routers.system_router.launch_common_app") as mock_launch:
            self.assertIsNone(handle_local_intent("don't open brave"))
            mock_launch.assert_not_called()

        # 2. Tier 4 tool selector exposes play_youtube for music/rapper/song queries
        self.assertIn("play_youtube", TOOL_FUNCTIONS)
        selected = [fn.__name__ for fn in select_relevant_tools("play song of Sambata the Marathi rapper", TOOL_FUNCTIONS, [])]
        self.assertIn("play_youtube", selected)

        # 3. Parallel web_search + TTL cache hits without repeat network requests
        ba._SEARCH_CACHE.clear()
        with (
            patch.object(ba, "_search_ddg", return_value=["[DuckDuckGo Instant Answer] X-rays are high-energy EM waves."]) as m_ddg,
            patch.object(ba, "_search_wikipedia", return_value=["[Wikipedia: X-ray] Form of electromagnetic radiation."]) as m_wiki,
        ):
            r1 = ba.web_search("what is x-ray")
            r2 = ba.web_search("what is x-ray")
        self.assertEqual(r1, r2)
        self.assertIn("DuckDuckGo", r1)
        self.assertIn("Wikipedia", r1)
        m_ddg.assert_called_once()
        m_wiki.assert_called_once()

        # 4. HTTP-first fetch_webpage_text skips Playwright on normal HTML pages
        rich_html = "<html><body><h1>X-ray Physics</h1><p>" + ("High-energy electromagnetic radiation discovered in 1895. " * 10) + "</p></body></html>"
        with patch.object(ba, "_http_get_text", return_value=(200, rich_html)) as m_http:
            page_txt = ba.fetch_webpage_text("https://example.org/physics/xray")
        m_http.assert_called_once()
        self.assertIn("X-ray Physics", page_txt)
        self.assertIn("1895", page_txt)

        # 5. Singleton ChromaDB client & shared 384-D query embedding cache
        self.assertIs(get_chroma_client(), get_chroma_client())
        vec = embed_query_cached("what is x-ray")
        self.assertIsNotNone(vec)
        self.assertEqual(len(vec), 384)
        self.assertIn("what is x-ray", _EMBED_CACHE)

        # 6. Voice stop_event returns immediately (<5 ms) without opening mic
        ev = threading.Event()
        ev.set()
        t0 = time.perf_counter()
        self.assertEqual(voice.listen_and_transcribe(stop_event=ev), "")
        self.assertLess((time.perf_counter() - t0) * 1000.0, 10.0)

        # 7. PydanticAI uses `instructions=` (not `system_prompt=`) so SYSTEM_PROMPT survives non-empty message_history,
        #    and Qwen.ai / persona-break replies are rejected by garbage filter
        from neural.local_slm import build_pydantic_agent_for_spec
        from tools.train_brain import _is_garbage_response
        os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy")
        pa = build_pydantic_agent_for_spec("groq", "qwen/qwen3.8-27b", "YOU ARE BABURAO", [])
        self.assertTrue(getattr(pa, "_instructions", None))
        self.assertTrue(_is_garbage_response("Check out Qwen.ai for API access."))
        self.assertTrue(_is_garbage_response("I am a general-purpose AI model and not that specific local agent."))
        self.assertIn("py main.py", handle_local_intent("how can i use you offline"))

    def test_strong_hybrid_rag_engine_and_grounding(self):
        """Verify Hybrid Dense+BM25 RRF RAG, answer-body generalization, entity-conflict & freshness guards, doc ingestion, Tier 4 grounding, and /api/rag/*."""
        from tools.rag_engine import (
            HybridRAGEngine,
            chunk_text,
            is_realtime_sensitive_query,
            tokenize_for_rag,
        )
        from tools.learning import query_learned_response_with_meta
        from tools import TOOL_FUNCTIONS
        from neural.local_slm import select_relevant_tools
        from agent import Agent
        from fastapi.testclient import TestClient
        import server

        # 1. Freshness guard prevents stale static cache on live queries while allowing timeless topics
        for live_q in ("what is the weather in pune today", "latest tech news headlines", "current bitcoin price right now"):
            self.assertTrue(is_realtime_sensitive_query(live_q), f"Expected realtime=True for {live_q!r}")
        self.assertIsNone(query_learned_response_with_meta("weather in pune today")[0])
        self.assertFalse(is_realtime_sensitive_query("who discovered x-ray in 1895"))

        # 2. Negation-preserving RAG tokenizer & overlapping semantic chunker
        toks_neg = tokenize_for_rag("python without gil and not slow")
        self.assertIn("without", toks_neg)
        self.assertIn("not", toks_neg)
        self.assertIn("gil", toks_neg)

        long_doc = (
            "Section 1: Hybrid RAG combines dense 384-D vector embeddings with lexical Okapi BM25 ranking. " * 6
            + "\n\nSection 2: Reciprocal Rank Fusion merges both lists with k=60 so exact names and paraphrases both rank first. " * 6
        )
        chunks = chunk_text(long_doc, max_chars=300, overlap_chars=50)
        self.assertGreaterEqual(len(chunks), 3)
        for ch in chunks:
            self.assertLessEqual(len(ch), 300)

        # 3. Isolated HybridRAGEngine tests: answer-body generalization, entity-conflict guard & local doc ingestion
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            iso_chroma = os.path.join(tmpdir, "chroma")
            iso_db = os.path.join(tmpdir, "hist.db")
            eng = HybridRAGEngine(chroma_dir=iso_chroma, db_path=iso_db)
            eng.ensure_initialized()

            eng.index_qa_pair(
                "what is x-ray",
                "An X-ray is high-energy electromagnetic radiation discovered in 1895 by Wilhelm Conrad Rontgen, widely used in medical radiography and crystallography.",
            )
            eng.index_qa_pair(
                "atmosphere of earth",
                "Earth has a nitrogen and oxygen atmosphere supporting liquid water and human life.",
            )
            eng.index_qa_pair(
                "atmosphere of mars",
                "Mars has a thin carbon dioxide atmosphere with frequent global dust storms.",
            )

            # Generalized question targeting fact inside answer body (not in stored phrase!)
            hits_xr = eng.retrieve("who discovered x-ray in 1895?", top_k=3, include_memory=False)
            self.assertTrue(hits_xr)
            self.assertIn("Rontgen", hits_xr[0]["text"])

            # Entity-conflict guard: asking about Mars must NOT return Earth passage
            hits_mars = eng.retrieve("carbon dioxide atmosphere of mars", top_k=3, include_memory=False)
            self.assertTrue(hits_mars)
            self.assertTrue(all("earth" not in h["title"].lower() for h in hits_mars))
            self.assertIn("dust storms", hits_mars[0]["text"])

            # Local file ingestion & immediate retrieval
            n_ch = eng.ingest_text(
                "Baburao custom design doc: Hybrid retrieval uses Okapi BM25 plus Reciprocal Rank Fusion with k=60 and SemanticRerankerFNN.",
                title="baburao_rag_spec.md",
                source="local_doc",
            )
            self.assertGreaterEqual(n_ch, 1)
            hits_doc = eng.retrieve("what fusion constant k does Baburao RAG use?", top_k=3, include_memory=False)
            self.assertTrue(hits_doc)
            self.assertIn("k=60", hits_doc[0]["text"])

            # Tier 4 RAG grounding block injection
            rag_block, rag_hits = eng.build_rag_context_block("medical radiography uses of x-ray", top_k=3)
            self.assertIn("RETRIEVED LOCAL HYBRID RAG KNOWLEDGE", rag_block)
            self.assertIn("radiography", rag_block)
            self.assertGreaterEqual(len(rag_hits), 1)

            # Verify Agent.send_with_meta injects [RETRIEVED LOCAL HYBRID RAG KNOWLEDGE] into Tier 4 prompt
            ag = Agent.__new__(Agent)
            ag.messages = []
            ag.last_assistant_reply = ""
            ag.facts_prompt = ""
            ag.local_brain_model = None
            ag.local_brain_vocab = None
            ag.last_query_time = 0.0
            captured_prompts = []

            class _FakeRes:
                output = "X-rays were discovered by Wilhelm Conrad Rontgen in 1895 and are used in medical radiography."
                def new_messages(self): return []

            ag._run_pydantic_agent_sync = lambda inp: (captured_prompts.append(inp), (_FakeRes(), "groq:qwen/qwen3.8-27b"))[1]
            with (
                patch("tools.database.log_conversation"),
                patch("tools.learning.query_learned_response_with_meta", return_value=(None, 0.0, 0.0, 0.0)),
                patch("tools.rag_engine.get_rag_engine", return_value=eng),
                patch("agent.learn_response"),
                patch("neural.local_slm.record_distillation_example"),
            ):
                reply, _ = ag.send_with_meta("how are x-rays used in medical radiography and who discovered them?")
            self.assertIn("Rontgen", reply)
            self.assertTrue(captured_prompts)
            self.assertIn("RETRIEVED LOCAL HYBRID RAG KNOWLEDGE", captured_prompts[0])
            self.assertIn("1895", captured_prompts[0])

        # 4. RAG tools registered & selectable + dashboard endpoints 200 OK
        self.assertIn("ingest_rag_document", TOOL_FUNCTIONS)
        self.assertIn("search_rag_knowledge", TOOL_FUNCTIONS)
        chosen = [fn.__name__ for fn in select_relevant_tools("index my notes into rag knowledge base", TOOL_FUNCTIONS, [])]
        self.assertIn("ingest_rag_document", chosen)
        self.assertIn("search_rag_knowledge", chosen)

        client = TestClient(server.app)
        st = client.get("/api/rag/status")
        self.assertEqual(st.status_code, 200)
        self.assertEqual(st.json().get("status"), "online")
        self.assertIn("bm25_indexed_chunks", st.json())

        sr_resp = client.get("/api/rag/search", params={"q": "x-ray radiation", "top_k": 3})
        self.assertEqual(sr_resp.status_code, 200)
        self.assertIn("hits", sr_resp.json())

        # 5. Live hardware/screen/terminal routing, OPEN_APP launch-verb guard, phonetics & voice-mode brevity
        from local_router import handle_local_intent
        from routers.system_router import normalize_phonetics
        from neural.nlu_model import resolve_neural_command, has_valid_intent_anchor
        from neural.local_slm import build_pydantic_agent_for_spec
        from agent import expand_bare_topic_query

        # 'Can you please...' must NEVER launch 'please.exe'
        self.assertFalse(has_valid_intent_anchor("OPEN_APP", "Can you please...", 1.0, 3))
        self.assertIsNone(resolve_neural_command("Can you please..."))

        # Cut-off fragments must never be expanded to 'what is ...'
        self.assertEqual(expand_bare_topic_query("The question was..."), "The question was...")
        self.assertEqual(expand_bare_topic_query("The question was"), "The question was")

        # Phonetic repairs
        self.assertEqual(normalize_phonetics("Open orbs up."), "open whatsapp")
        self.assertEqual(normalize_phonetics("Open World 6"), "open whatsapp")
        self.assertEqual(normalize_phonetics("Open Art Sub."), "open whatsapp")
        self.assertEqual(normalize_phonetics("Open, hard, up."), "open whatsapp")
        self.assertEqual(normalize_phonetics("Open Offset"), "open whatsapp")
        self.assertEqual(normalize_phonetics("What's App?"), "open whatsapp")
        self.assertEqual(normalize_phonetics("What's up?"), "what's up")
        self.assertIn("laws of newton", normalize_phonetics("Let me loss off Newton."))

        # All ASR WhatsApp send variants (trailing '.', 'high'/'hai', 'onwards up') route directly to Tier 1 send_whatsapp_message
        with patch("tools.window_control.send_whatsapp_message", return_value="Opened WhatsApp and sent 'hi' to Test.") as m_wa:
            handle_local_intent("send high to Udaekaya on WhatsApp.")
            m_wa.assert_called_with("Udaekaya", "hi")
            handle_local_intent("Send high onwards up to Uday Khae.")
            m_wa.assert_called_with("Uday Khae", "hi")
            handle_local_intent("Send message to Udaykae Hai.")
            m_wa.assert_called_with("Udaykae", "hi")

        # Verify messaging commands & safety refusals are never auto-learned
        from tools.train_brain import _is_garbage_response
        self.assertTrue(_is_garbage_response("I am not able to send a message with illicit drug-related terminology."))
        self.assertTrue(_is_garbage_response("I've started playing 'Udaykae Hai' on YouTube for you in Brave Browser!"))
        ag_wa = Agent.__new__(Agent)
        with patch("agent.learn_response") as mock_learn_wa:
            ag_wa._auto_learn_and_distill(
                "send high to Udaekaya on WhatsApp.",
                "Some generic answer about messaging.",
                "groq:qwen/qwen3.8-27b",
                [],
            )
            mock_learn_wa.assert_not_called()

        # Verify _focus_whatsapp_composer clicks directly without triggering UIA descendants freeze
        import ctypes
        import types
        from tools import window_control as wc_mod
        def _fake_rect(hwnd, ptr):
            rect = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_long * 4)).contents
            rect[0], rect[1], rect[2], rect[3] = 0, 0, 1200, 900
            return 1
        with (
            patch("tools.window_control.find_elements", return_value=[types.SimpleNamespace(handle=999, class_name="WinUIDesktopWin32WindowClass", name="WhatsApp")]),
            patch.object(ctypes.windll.user32, "GetWindowRect", side_effect=_fake_rect, create=True),
            patch.object(ctypes.windll.user32, "GetDpiForWindow", return_value=96, create=True),
            patch("pywinauto.Application", side_effect=AssertionError("Must not call slow UIA descendants")),
            patch("tools.vision._win32_move_and_click") as m_comp_click,
        ):
            wc_mod._focus_whatsapp_composer()
            m_comp_click.assert_called_once()

        # Live RAM / Storage / Open Tabs / Terminal & Screen OCR resolve locally in Tier 1 (never fabricated!)
        with patch("tools.system_info.get_system_info", return_value="CPU: 12% | RAM: 45% | Disk: 20%") as m_sys:
            self.assertIn("RAM: 45%", handle_local_intent("What is memory percentage?"))
            self.assertIn("Disk: 20%", handle_local_intent("What is my storage?"))
            self.assertEqual(m_sys.call_count, 2)

        with patch("tools.vision.ocr_screen", return_value="Terminal OCR text") as m_ocr:
            self.assertEqual(handle_local_intent("Read what is on my current screen."), "Terminal OCR text")
            self.assertEqual(handle_local_intent("Read the details from the terminal."), "Terminal OCR text")
            self.assertEqual(m_ocr.call_count, 2)

        with patch("tools.vision.analyze_active_tab_or_screen", return_value="Edge tab analysis") as m_tab:
            self.assertEqual(
                handle_local_intent("No, I have opened Microsoft Edge and what is on it?"),
                "Edge tab analysis",
            )
            m_tab.assert_called_once()

        with patch("routers.system_router.list_open_windows", return_value="Window: Brave") as m_win:
            self.assertEqual(handle_local_intent("What times are currently open?"), "Window: Brave")
            m_win.assert_called_once()

        # Voice mode enforces strict concise max_tokens=260
        os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy")
        pa_voice = build_pydantic_agent_for_spec("groq", "qwen/qwen3.8-27b", "sys", [], voice_mode=True)
        self.assertEqual(pa_voice.model_settings.get("max_tokens"), 260)


if __name__ == "__main__":
    unittest.main()
