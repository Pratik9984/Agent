import os
from tools.vision import _grab_and_ocr, detect_screen_objects, analyze_active_tab_or_screen
from tools.window_control import list_open_windows

ANALYZE_SCREEN_QA_SCHEMA = {
    "name": "analyze_screen_qa",
    "description": "Analyze visible screen content (text, UI elements, OpenCV features, YOLO objects, active open windows) locally to answer questions about what is on screen (e.g., 'what is this error?', 'extract features from this image', 'where do I click?').",
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "The question to ask about the visible screen content.",
            }
        },
        "required": ["question"],
    },
}


def analyze_screen_qa(question: str) -> str:
    """Analyze current screen state locally using OpenCV, OCR, UIRegionCNN, YOLO, and open window titles.

    Args:
        question: The user's question about the screen.
    """
    question = question.strip()
    if not question:
        return "Error: Question about screen cannot be empty."

    try:
        output_parts = [f"Visual Screen Context for Question: '{question}'"]

        # 1. Capture Open Windows
        win_info = list_open_windows()
        if win_info:
            output_parts.append(f"\n[ACTIVE WINDOWS]\n{win_info}")

        # 2. Local OpenCV + YOLOv8 + UIRegionCNN + EasyOCR CRNN analysis on active tab/screen
        visual_report = analyze_active_tab_or_screen(question=question)
        if visual_report:
            output_parts.append(f"\n[LOCAL OPENCV & DEEP LEARNING VISION]\n{visual_report}")

        # 3. Full OCR Text & Coordinates (useful for clicking/location questions)
        ocr_results = _grab_and_ocr()
        extracted_text = []
        for (bbox, text, prob) in ocr_results:
            if prob > 0.35 and len(text.strip()) > 1:
                cx = int((bbox[0][0] + bbox[2][0]) / 2)
                cy = int((bbox[0][1] + bbox[2][1]) / 2)
                extracted_text.append(f"'{text}' at ({cx}, {cy})")

        if extracted_text:
            output_parts.append("\n[VISIBLE SCREEN TEXT & LOCATIONS]\n" + "\n".join(extracted_text[:30]))

        return "\n".join(output_parts)
    except Exception as e:
        return f"Error analyzing visual screen state: {e}"
