"""
Tool registry.

To add a new tool later (e.g. a screenshot/click tool for Phase 2, or a
speak() tool for Phase 3):
  1. Write it in a new file in this folder, following the pattern in
     files.py / shell.py (a SCHEMA dict + a plain function).
  2. Import it below and add its schema to TOOLS and its function to
     TOOL_FUNCTIONS.
That's it — agent.py never needs to change.
"""

from . import files, shell, editor, voice_tool, system_control, window_control, browser_automation, file_ops, system_info, vision, memory, code_runner, macro_recorder, playwright_browser, screen_qa, astrology, pdf_generator, rag_engine

TOOLS = [
    files.READ_FILE_SCHEMA,
    files.WRITE_FILE_SCHEMA,
    files.LIST_FILES_SCHEMA,
    files.CREATE_DIRECTORY_SCHEMA,
    files.SEARCH_FILES_SCHEMA,
    memory.STORE_IN_MEMORY_SCHEMA,
    memory.QUERY_MEMORY_SCHEMA,
    shell.RUN_COMMAND_SCHEMA,
    editor.OPEN_VSCODE_SCHEMA,
    editor.EDIT_FILE_REPLACE_SCHEMA,
    editor.GUI_TYPE_TEXT_SCHEMA,
    editor.GUI_PRESS_KEYS_SCHEMA,
    voice_tool.SPEAK_SCHEMA,
    system_control.SET_VOLUME_SCHEMA,
    system_control.GET_VOLUME_SCHEMA,
    system_control.SET_BRIGHTNESS_SCHEMA,
    system_control.GET_BRIGHTNESS_SCHEMA,
    system_control.MOVE_CURSOR_SCHEMA,
    system_control.CLICK_MOUSE_SCHEMA,
    system_control.TAKE_SCREENSHOT_SCHEMA,
    system_control.SCROLL_MOUSE_SCHEMA,
    window_control.LIST_OPEN_WINDOWS_SCHEMA,
    window_control.START_APPLICATION_SCHEMA,
    window_control.PRINT_WINDOW_CONTROLS_SCHEMA,
    window_control.CONTROL_CLICK_SCHEMA,
    window_control.CONTROL_TYPE_TEXT_SCHEMA,
    browser_automation.WEB_SEARCH_SCHEMA,
    browser_automation.FETCH_WEBPAGE_TEXT_SCHEMA,
    browser_automation.PLAY_YOUTUBE_SCHEMA,
    code_runner.RUN_PYTHON_CODE_SCHEMA,
    macro_recorder.RECORD_MACRO_SCHEMA,
    macro_recorder.PLAY_MACRO_SCHEMA,
    macro_recorder.LIST_MACROS_SCHEMA,
    playwright_browser.PLAYWRIGHT_WEB_ACTION_SCHEMA,
    screen_qa.ANALYZE_SCREEN_QA_SCHEMA,
    pdf_generator.GENERATE_PDF_SCHEMA,
    rag_engine.INGEST_RAG_DOCUMENT_SCHEMA,
    rag_engine.SEARCH_RAG_KNOWLEDGE_SCHEMA,
]

TOOL_FUNCTIONS = {
    "read_file": files.read_file,
    "write_file": files.write_file,
    "list_files": files.list_files,
    "create_directory": files.create_directory,
    "search_files": files.search_files,
    "store_in_memory": memory.store_in_memory,
    "query_memory": memory.query_memory,
    "run_command": shell.run_command,
    "open_in_vscode": editor.open_in_vscode,
    "edit_file_replace": editor.edit_file_replace,
    "gui_type_text": editor.gui_type_text,
    "gui_press_keys": editor.gui_press_keys,
    "speak": voice_tool.speak_tool,
    "set_volume": system_control.set_volume,
    "get_volume": system_control.get_volume,
    "set_brightness": system_control.set_brightness,
    "get_brightness": system_control.get_brightness,
    "move_cursor": system_control.move_cursor,
    "click_mouse": system_control.click_mouse,
    "take_screenshot": system_control.take_screenshot,
    "scroll_mouse": system_control.scroll_mouse,
    "list_open_windows": window_control.list_open_windows,
    "start_application": window_control.start_application,
    "print_window_controls": window_control.print_window_controls,
    "control_click": window_control.control_click,
    "control_type_text": window_control.control_type_text,
    "open_whatsapp_chat": window_control.open_whatsapp_chat,
    "send_whatsapp_message": window_control.send_whatsapp_message,
    "draft_email": window_control.draft_email,
    "web_search": browser_automation.web_search,
    "fetch_webpage_text": browser_automation.fetch_webpage_text,
    "play_youtube": browser_automation.play_youtube,
    # Extended System & Desktop Tools
    "copy_file": file_ops.copy_file,
    "move_file": file_ops.move_file,
    "delete_file": file_ops.delete_file,
    "generate_pdf": pdf_generator.generate_pdf,
    "get_system_info": system_info.get_system_info,
    "get_display_info": system_info.get_display_info,
    "test_internet_speed": system_info.test_internet_speed,
    "get_clipboard": system_info.get_clipboard,
    "set_clipboard": system_info.set_clipboard,
    "kill_process": system_info.kill_process,
    "open_url": system_info.open_url,
    # Computer Vision Tools
    "ocr_screen": vision.ocr_screen,
    "click_text_on_screen": vision.click_text_on_screen,
    "detect_screen_objects": vision.detect_screen_objects,
    "analyze_image_file": vision.analyze_image_file,
    # Code Execution Runner
    "run_python_code": code_runner.run_python_code,
    # GUI Macro Workflow Recorder
    "record_macro": macro_recorder.record_macro,
    "play_macro": macro_recorder.play_macro,
    "list_macros": macro_recorder.list_macros,
    # Playwright Web Subagent
    "playwright_web_action": playwright_browser.playwright_web_action,
    # Visual Screen Q&A Tool
    "analyze_screen_qa": screen_qa.analyze_screen_qa,
    # Vedic Astrology & Tarot Reading Engine
    "generate_vedic_horoscope": astrology.generate_vedic_horoscope,
    "draw_tarot_reading": astrology.draw_tarot_reading,
    # Strong Local Hybrid RAG (Dense + BM25 + RRF)
    "ingest_rag_document": rag_engine.ingest_rag_document,
    "search_rag_knowledge": rag_engine.search_rag_knowledge,
}
