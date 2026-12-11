import os
import re
import mss
import time
import json
import atexit
import ctypes
import tempfile
import threading
import subprocess
import numpy as np
import cv2
from PIL import Image
import pyautogui
from difflib import SequenceMatcher

pyautogui.PAUSE = 0.0
pyautogui.MINIMUM_DURATION = 0.0

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")

_EASYOCR_READER = None
_ocr_cache = {"results": None, "rgb": None, "timestamp": 0.0}
_OCR_CACHE_TTL = 1.0  # seconds

_WINRT_OCR_LOCK = threading.Lock()
_WINRT_OCR_PROC: subprocess.Popen | None = None
_WINRT_OCR_DISABLED = False
_WINRT_TMP_SEQ = 0
_WINRT_TMP_DIR = os.path.join(tempfile.gettempdir(), f"baburao_winrt_ocr_{os.getpid()}")

_WINRT_PS_SCRIPT = r'''
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {
    Write-Output "UNAVAILABLE"
    [Console]::Out.Flush()
    exit 1
}
Write-Output "READY"
[Console]::Out.Flush()
while ($true) {
    $path = [Console]::In.ReadLine()
    if ($null -eq $path -or $path -eq "__EXIT__") { break }
    $path = $path.Trim()
    if (-not $path) {
        Write-Output "[]"
        [Console]::Out.Flush()
        continue
    }
    $stream = $null
    $bitmap = $null
    try {
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $out = @()
        foreach ($line in $res.Lines) {
            $words = @($line.Words | ForEach-Object { $b = $_.BoundingRect; [PSCustomObject]@{t=$_.Text; x=[int]$b.X; y=[int]$b.Y; w=[int]$b.Width; h=[int]$b.Height} })
            $out += [PSCustomObject]@{text=$line.Text; words=$words}
        }
        Write-Output (ConvertTo-Json -InputObject @($out) -Compress -Depth 4)
    } catch {
        Write-Output "[]"
    } finally {
        if ($null -ne $bitmap) { try { $bitmap.Dispose() } catch {} }
        if ($null -ne $stream) { try { $stream.Dispose() } catch {} }
        $decoder = $null
        $file = $null
    }
    [Console]::Out.Flush()
}
'''


def _shutdown_winrt_worker():
    global _WINRT_OCR_PROC
    proc = _WINRT_OCR_PROC
    _WINRT_OCR_PROC = None
    if proc is not None and proc.poll() is None:
        try:
            proc.stdin.write("__EXIT__\n")
            proc.stdin.flush()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    import shutil
    if os.path.isdir(_WINRT_TMP_DIR):
        shutil.rmtree(_WINRT_TMP_DIR, ignore_errors=True)


atexit.register(_shutdown_winrt_worker)


def _ensure_winrt_worker() -> subprocess.Popen | None:
    global _WINRT_OCR_PROC, _WINRT_OCR_DISABLED
    if _WINRT_OCR_DISABLED or os.name != "nt":
        return None
    if _WINRT_OCR_PROC is not None and _WINRT_OCR_PROC.poll() is None:
        return _WINRT_OCR_PROC

    try:
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", _WINRT_PS_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=0x08000000,  # CREATE_NO_WINDOW
        )
        banner = proc.stdout.readline().strip()
        if banner != "READY":
            _WINRT_OCR_DISABLED = True
            try:
                proc.kill()
            except Exception:
                pass
            return None
        _WINRT_OCR_PROC = proc
        return _WINRT_OCR_PROC
    except Exception:
        _WINRT_OCR_DISABLED = True
        return None


def _winrt_ocr_read(
    img_gray_or_rgb: np.ndarray,
    offset_x: int,
    offset_y: int,
    inv_scale: float,
) -> list[tuple[list[list[int]], str, float]] | None:
    """Run Windows 11 native WinRT OcrEngine (~35ms cropped / ~200ms full, zero PyTorch RAM overhead)."""
    global _WINRT_TMP_SEQ
    if os.name != "nt" or img_gray_or_rgb is None or img_gray_or_rgb.size == 0:
        return None

    with _WINRT_OCR_LOCK:
        proc = _ensure_winrt_worker()
        if proc is None:
            return None
        try:
            os.makedirs(_WINRT_TMP_DIR, exist_ok=True)
            _WINRT_TMP_SEQ += 1
            tmp_img = os.path.join(_WINRT_TMP_DIR, f"frame_{_WINRT_TMP_SEQ}.bmp")
            if not cv2.imwrite(tmp_img, img_gray_or_rgb):
                return None
            proc.stdin.write(tmp_img + "\n")
            proc.stdin.flush()
            raw_json = proc.stdout.readline()
            try:
                os.remove(tmp_img)
            except Exception:
                pass
            if not raw_json:
                # Worker exited unexpectedly; reset handle cleanly
                _shutdown_winrt_worker()
                return None
            raw_json = re.sub(r"[\x00-\x1f]", " ", raw_json).strip()
            parsed = json.loads(raw_json or "[]", strict=False)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list):
                return []

            scaled_results = []
            h_img, w_img = img_gray_or_rgb.shape[:2]
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                txt = str(item.get("text", "")).strip()
                words = item.get("words") or []
                if isinstance(words, dict):
                    words = [words]
                if not txt:
                    continue
                xs1, ys1, xs2, ys2 = [], [], [], []
                for w in words:
                    if not isinstance(w, dict):
                        continue
                    x = int(w.get("x", 0))
                    y = int(w.get("y", 0))
                    ww = max(1, int(w.get("w", 1)))
                    hh = max(1, int(w.get("h", 1)))
                    xs1.append(x)
                    ys1.append(y)
                    xs2.append(x + ww)
                    ys2.append(y + hh)
                x1 = min(xs1) if xs1 else 0
                y1 = min(ys1) if ys1 else 0
                x2 = max(xs2) if xs2 else w_img
                y2 = max(ys2) if ys2 else h_img
                bbox = [
                    [int(x1 * inv_scale) + offset_x, int(y1 * inv_scale) + offset_y],
                    [int(x2 * inv_scale) + offset_x, int(y1 * inv_scale) + offset_y],
                    [int(x2 * inv_scale) + offset_x, int(y2 * inv_scale) + offset_y],
                    [int(x1 * inv_scale) + offset_x, int(y2 * inv_scale) + offset_y],
                ]
                scaled_results.append((bbox, txt, 0.95))
            return scaled_results
        except Exception:
            _shutdown_winrt_worker()
            return None


def _win32_move_and_click(x: int, y: int, right_click: bool = False):
    """Place cursor cleanly and perform mouse click using native Win32 User32 APIs."""
    try:
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
        time.sleep(0.03)
        if right_click:
            ctypes.windll.user32.mouse_event(0x0008, 0, 0, 0, 0)
            time.sleep(0.02)
            ctypes.windll.user32.mouse_event(0x0010, 0, 0, 0, 0)
        else:
            ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
            time.sleep(0.02)
            ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
    except Exception:
        pyautogui.click(x, y)


def _get_reader():
    """Retrieve the cached EasyOCR CRNN (CNN + BiLSTM + CTC) reader instance."""
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import io
        import contextlib
        import easyocr
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def _grab_and_ocr(crop_rect: tuple[int, int, int, int] = None, scale: float = 0.55):
    """Capture screen (or cropped rect), run fast OCR (WinRT OcrEngine -> PyTesseract -> EasyOCR CRNN fallback)."""
    global _ocr_cache
    import warnings
    warnings.filterwarnings("ignore", message=".*pin_memory.*")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\.utils\.data.*")
    now = time.time()
    use_cache = crop_rect is None and abs(scale - 0.55) < 0.01
    if use_cache and _ocr_cache["results"] is not None and (now - _ocr_cache["timestamp"]) < _OCR_CACHE_TTL:
        return _ocr_cache["results"]

    with mss.mss() as sct:
        if crop_rect is not None:
            left, top, right, bottom = [int(v) for v in crop_rect]
            grab_region = {
                "left": left,
                "top": top,
                "width": max(1, right - left),
                "height": max(1, bottom - top),
            }
        else:
            grab_region = sct.monitors[0] if len(sct.monitors) > 1 else sct.monitors[1]
        screenshot = sct.grab(grab_region)
        img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

    offset_x = int(grab_region.get("left", 0))
    offset_y = int(grab_region.get("top", 0))
    orig_w, orig_h = img.size
    img_np_large = np.array(img)
    if use_cache:
        _ocr_cache["rgb"] = img_np_large

    gray_img = cv2.cvtColor(img_np_large, cv2.COLOR_RGB2GRAY)
    scaled_w = max(1, int(orig_w * scale))
    scaled_h = max(1, int(orig_h * scale))
    img_np = cv2.resize(gray_img, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    inv_scale = 1.0 / scale

    # 1. Windows native WinRT OcrEngine (~35ms cropped, ~200ms full screen, zero PyTorch RAM overhead)
    winrt_results = _winrt_ocr_read(img_np, offset_x, offset_y, inv_scale)
    if winrt_results is not None:
        if use_cache:
            _ocr_cache["results"] = winrt_results
            _ocr_cache["timestamp"] = now
        return winrt_results

    # 2. Optional PyTesseract if binary installed
    try:
        import pytesseract
        from pytesseract import Output
        data = pytesseract.image_to_data(img_np, output_type=Output.DICT)
        scaled_results = []
        n_boxes = len(data["text"])
        for i in range(n_boxes):
            txt = data["text"][i].strip()
            conf = float(data["conf"][i])
            if txt and conf > 30:
                x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                bbox = [
                    [int(x * inv_scale) + offset_x, int(y * inv_scale) + offset_y],
                    [int((x + w) * inv_scale) + offset_x, int(y * inv_scale) + offset_y],
                    [int((x + w) * inv_scale) + offset_x, int((y + h) * inv_scale) + offset_y],
                    [int(x * inv_scale) + offset_x, int((y + h) * inv_scale) + offset_y],
                ]
                scaled_results.append((bbox, txt, conf / 100.0))
        if scaled_results:
            if use_cache:
                _ocr_cache["results"] = scaled_results
                _ocr_cache["timestamp"] = now
            return scaled_results
    except Exception:
        pass

    # 3. EasyOCR CRNN fallback (only if WinRT & Tesseract both unavailable)
    reader = _get_reader()
    raw_results = reader.readtext(img_np)

    scaled_results = []
    for bbox, text, prob in raw_results:
        scaled_bbox = [
            [int(pt[0] * inv_scale) + offset_x, int(pt[1] * inv_scale) + offset_y]
            for pt in bbox
        ]
        scaled_results.append((scaled_bbox, text, prob))

    if use_cache:
        _ocr_cache["results"] = scaled_results
        _ocr_cache["timestamp"] = now
    return scaled_results


def _fuzzy_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def ocr_screen() -> str:
    """Capture the computer screen and extract all visible text along with their center coordinates."""
    try:
        results = _grab_and_ocr()
        output = []
        for bbox, text, prob in results:
            if prob > 0.4:
                center_x = int((bbox[0][0] + bbox[2][0]) / 2)
                center_y = int((bbox[0][1] + bbox[2][1]) / 2)
                output.append(f"Text: '{text}' at position ({center_x}, {center_y})")

        if not output:
            return "No text detected on the screen."
        return "\n".join(output)
    except ImportError:
        return "Error: easyocr is not installed. Please run 'pip install easyocr' first."
    except Exception as e:
        return f"Error performing OCR on screen: {e}"


def click_text_on_screen(target_text: str) -> str:
    """Locate a UI element/button/text on screen using UIRegionCNN + VisualGroundingFNN + OCR and click it."""
    try:
        results = _grab_and_ocr()
        screen_rgb = _ocr_cache.get("rgb")
        target_lower = target_text.lower().strip()

        if target_lower in ("first song", "first video", "video", "first result"):
            duration_pattern = re.compile(r"^\d{1,2}:\d{2}$")
            for bbox, text, _ in results:
                if duration_pattern.match(text.strip()):
                    cx = int((bbox[0][0] + bbox[2][0]) / 2)
                    cy = int((bbox[0][1] + bbox[2][1]) / 2)
                    _win32_move_and_click(cx, cy)
                    return f"Successfully clicked the first video duration overlay '{text}' at screen coordinates ({cx}, {cy})."
            for bbox, text, _ in results:
                if "views" in text.lower() or "ago" in text.lower():
                    cx = int((bbox[0][0] + bbox[2][0]) / 2)
                    cy = int((bbox[0][1] + bbox[2][1]) / 2)
                    _win32_move_and_click(cx, cy)
                    return f"Successfully clicked the first video metadata '{text}' at screen coordinates ({cx}, {cy})."
            _win32_move_and_click(600, 350)
            return "Successfully clicked default first video coordinates at (600, 350)."

        # Neural Multimodal Grounding (UIRegionCNN 2D-CNN + VisualGroundingFNN)
        scr_size = pyautogui.size()
        from neural.vision_grounder import rank_screen_candidates
        ranked = rank_screen_candidates(
            target_text,
            results,
            screen_rgb=screen_rgb,
            screen_size=(scr_size.width, scr_size.height),
        )
        if ranked is not None:
            bbox, matched_text, score, ui_cls = ranked
            cx = max(0, min(int((bbox[0][0] + bbox[2][0]) / 2), scr_size.width - 1))
            cy = max(0, min(int((bbox[0][1] + bbox[2][1]) / 2), scr_size.height - 1))
            _win32_move_and_click(cx, cy)
            return f"Successfully clicked {ui_cls} '{matched_text}' at screen coordinates ({cx}, {cy}) with neural score {score:.2f}."

        return f"Target text '{target_text}' was not found anywhere on the screen."
    except Exception as e:
        return f"Error clicking target text: {e}"


def move_cursor_to_text(target_text: str) -> str:
    """Locate a UI element or text string on screen using CNN+FNN grounding and move mouse cursor to it."""
    try:
        results = _grab_and_ocr()
        screen_rgb = _ocr_cache.get("rgb")
        scr_size = pyautogui.size()

        from neural.vision_grounder import rank_screen_candidates
        ranked = rank_screen_candidates(
            target_text,
            results,
            screen_rgb=screen_rgb,
            screen_size=(scr_size.width, scr_size.height),
        )
        if ranked is not None:
            bbox, matched_text, score, ui_cls = ranked
            cx = max(0, min(int((bbox[0][0] + bbox[2][0]) / 2), scr_size.width - 1))
            cy = max(0, min(int((bbox[0][1] + bbox[2][1]) / 2), scr_size.height - 1))
            ctypes.windll.user32.SetCursorPos(cx, cy)
            return f"Successfully moved cursor to {ui_cls} '{matched_text}' at screen coordinates ({cx}, {cy}) with neural score {score:.2f}."

        return f"Target text '{target_text}' was not found anywhere on the screen."
    except Exception as e:
        return f"Error moving cursor to target text: {e}"


_YOLO_MODEL = None


def _get_yolo_model():
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        from ultralytics import YOLO
        _YOLO_MODEL = YOLO("yolov8n.pt")
    return _YOLO_MODEL


def detect_screen_objects() -> str:
    """Capture the screen and run YOLOv8 2D-CNN object detection."""
    try:
        model = _get_yolo_model()
        with mss.mss() as sct:
            monitor = sct.monitors[0] if len(sct.monitors) > 1 else sct.monitors[1]
            screenshot = sct.grab(monitor)
            img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
            img_np = np.array(img)

        results = model(img_np, imgsz=320, device="cpu", verbose=False)
        output = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].numpy()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])
                output.append(f"Detected '{label}' at center ({cx}, {cy}) with confidence {conf:.2f}")

        if not output:
            return "No common objects detected on the screen."
        return "\n".join(output)
    except ImportError:
        return "Error: ultralytics is not installed."
    except Exception as e:
        return f"Error performing object detection: {e}"


def extract_image_path_from_text(text: str) -> str | None:
    """Extract a local image path from plain text, quoted strings, PowerShell '& ...' drops, or file:// URIs."""
    if not text:
        return None

    raw = text.strip()
    ext_group = r"(?:png|jpe?g|webp|bmp|gif|tiff?)"

    # 1. Quoted path (e.g. & 'c:\Users\...\Dipex logo.png' or "C:\img.jpg")
    quoted_matches = re.findall(rf"['\"]([a-zA-Z]:[\\/][^'\"]+?\.{ext_group}|file:///[^'\"]+?\.{ext_group}|[^'\"]+?\.{ext_group})['\"]", raw, re.IGNORECASE)
    for cand in quoted_matches:
        c = cand.strip()
        if c.lower().startswith("file:///"):
            c = c[8:].replace("/", os.sep)
        if c:
            return os.path.normpath(c)

    # 2. Unquoted Windows drive path (supports spaces up to image extension)
    win_m = re.search(rf"([a-zA-Z]:[\\/][^\r\n\"'\<\>\|]+?\.{ext_group})(?=$|\s|[,;\)])", raw, re.IGNORECASE)
    if win_m:
        return os.path.normpath(win_m.group(1).strip())

    # 3. Relative or POSIX image filename if the file exists or query is explicitly a file reference
    rel_m = re.search(rf"((?:[a-zA-Z0-9_\-./\\ ]+)[\\/])?([a-zA-Z0-9_\-. ]+\.{ext_group})\b", raw, re.IGNORECASE)
    if rel_m:
        candidate = (rel_m.group(0) or "").strip(" &'\"").strip()
        if candidate and os.path.exists(candidate):
            return os.path.normpath(candidate)

    return None


def _describe_rgb_color(r: int, g: int, b: int) -> str:
    """Map an RGB triplet to a readable color name plus hex code."""
    rgb_pixel = np.uint8([[[r, g, b]]])
    hsv = cv2.cvtColor(rgb_pixel, cv2.COLOR_RGB2HSV)[0][0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])  # H in [0..179], S,V in [0..255]
    hex_code = f"#{r:02X}{g:02X}{b:02X}"

    if v < 38:
        name = "Black"
    elif s < 32 and v > 218:
        name = "White"
    elif s < 36:
        name = "Light Gray" if v > 150 else "Dark Gray"
    elif h < 8 or h >= 170:
        name = "Red"
    elif h < 22:
        name = "Orange" if v > 120 else "Brown"
    elif h < 34:
        name = "Yellow/Gold"
    elif h < 78:
        name = "Green"
    elif h < 98:
        name = "Cyan/Teal"
    elif h < 130:
        name = "Dark Navy/Blue" if v < 110 else "Blue"
    elif h < 152:
        name = "Purple/Violet"
    else:
        name = "Pink/Magenta"
    return f"{name} ({hex_code})"


def _extract_opencv_visual_features(
    img_bgr: np.ndarray,
    alpha_mask: np.ndarray | None = None,
) -> dict:
    """Compute local OpenCV visual descriptors: dimensions, contrast, edge density, shapes, and k-means palette."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.count_nonzero(edges)) / max(1, edges.size) * 100.0

    # Contour & geometric shape classification
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh) > 200:
        thresh = cv2.bitwise_not(thresh)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(25.0, (w * h) * 0.001)
    sig_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    shape_counts: dict[str, int] = {}
    for cnt in sig_contours[:40]:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        circularity = 4.0 * np.pi * area / (peri * peri)
        verts = len(approx)
        if verts == 3:
            s_lbl = "triangle"
        elif verts == 4:
            bx, by, bw, bh = cv2.boundingRect(approx)
            ar = bw / max(1, bh)
            s_lbl = "square" if 0.85 <= ar <= 1.15 else "rectangle"
        elif circularity >= 0.72:
            s_lbl = "circle/oval"
        else:
            s_lbl = "polygon/emblem"
        shape_counts[s_lbl] = shape_counts.get(s_lbl, 0) + 1

    # Dominant colors via OpenCV K-Means on non-transparent foreground pixels
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    small_rgb = cv2.resize(img_rgb, (96, 96), interpolation=cv2.INTER_AREA)
    pixels = small_rgb.reshape(-1, 3)
    if alpha_mask is not None:
        small_alpha = cv2.resize(alpha_mask, (96, 96), interpolation=cv2.INTER_NEAREST).reshape(-1)
        fg_pixels = pixels[small_alpha > 32]
        if len(fg_pixels) >= 16:
            pixels = fg_pixels

    palette = []
    if len(pixels) >= 4:
        k = min(4, len(np.unique(pixels, axis=0)))
        if k >= 1:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
            _, labels, centers = cv2.kmeans(
                np.float32(pixels), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
            )
            counts = np.bincount(labels.flatten(), minlength=k)
            order = np.argsort(-counts)
            total = float(counts.sum()) or 1.0
            for idx in order[:4]:
                r, g, b = [int(np.clip(c, 0, 255)) for c in centers[idx]]
                pct = counts[idx] / total * 100.0
                palette.append((_describe_rgb_color(r, g, b), pct))

    return {
        "width": w,
        "height": h,
        "aspect_ratio": round(w / max(1, h), 2),
        "has_alpha": alpha_mask is not None and bool(np.any(alpha_mask < 250)),
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "edge_density_pct": edge_density,
        "contour_count": len(sig_contours),
        "shape_counts": shape_counts,
        "palette": palette,
    }


def _run_local_dl_models_on_image(img_rgb: np.ndarray) -> dict:
    """Run local deep learning stack (YOLOv8, UIRegionCNN, EasyOCR CRNN) on an RGB numpy image."""
    import warnings
    warnings.filterwarnings("ignore", message=".*pin_memory.*")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\.utils\.data.*")

    h, w = img_rgb.shape[:2]

    # 1. EasyOCR CRNN (upscale smaller graphics/logos for crisp text recognition)
    ocr_items: list[tuple[str, float, tuple[int, int]]] = []
    try:
        reader = _get_reader()
        scale = 1.0
        if min(h, w) < 420:
            scale = min(3.0, 420.0 / max(1, min(h, w)))
        proc_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC) if scale > 1.0 else img_rgb
        raw_ocr = reader.readtext(proc_rgb)
        if not raw_ocr:
            # Contrast-enhanced grayscale fallback pass for low-contrast / stylized logos
            gray = cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
            raw_ocr = reader.readtext(clahe)
        seen_txt = set()
        for bbox, text, prob in raw_ocr:
            txt_clean = (text or "").strip()
            if txt_clean and float(prob) >= 0.25 and txt_clean.lower() not in seen_txt:
                seen_txt.add(txt_clean.lower())
                cx = int(((bbox[0][0] + bbox[2][0]) / 2.0) / scale)
                cy = int(((bbox[0][1] + bbox[2][1]) / 2.0) / scale)
                ocr_items.append((txt_clean, float(prob), (cx, cy)))
    except Exception:
        pass

    # 2. YOLOv8 2D-CNN Object Detection
    yolo_items: list[tuple[str, float, tuple[int, int]]] = []
    try:
        model = _get_yolo_model()
        results = model(img_rgb, imgsz=min(640, max(320, max(h, w))), conf=0.25, device="cpu", verbose=False)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].numpy()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])
                yolo_items.append((label, conf, (cx, cy)))
    except Exception:
        pass

    # 3. UIRegionCNN (2D-CNN) whole-image / region type classification
    ui_region_label = "UNKNOWN"
    ui_clickable_prob = 0.0
    try:
        from neural.vision_grounder import classify_screen_patch, UI_CONTROL_CLASSES
        full_bbox = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
        cls_id, click_prob = classify_screen_patch(img_rgb, full_bbox)
        if 0 <= cls_id < len(UI_CONTROL_CLASSES):
            ui_region_label = UI_CONTROL_CLASSES[cls_id]
        ui_clickable_prob = float(click_prob)
    except Exception:
        pass

    return {
        "ocr_items": ocr_items,
        "yolo_items": yolo_items,
        "ui_region_label": ui_region_label,
        "ui_clickable_prob": ui_clickable_prob,
    }


def analyze_image_features(
    img_bgr: np.ndarray,
    source_label: str = "Image",
    alpha_mask: np.ndarray | None = None,
) -> str:
    """Format a combined OpenCV + local Deep Learning (YOLOv8 + UIRegionCNN + EasyOCR CRNN) feature report."""
    cv_feats = _extract_opencv_visual_features(img_bgr, alpha_mask=alpha_mask)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    dl_feats = _run_local_dl_models_on_image(img_rgb)

    palette_str = ", ".join(f"{name} (~{pct:.0f}%)" for name, pct in cv_feats["palette"]) or "Unavailable"
    shapes_str = ", ".join(f"{cnt} {lbl}" for lbl, cnt in cv_feats["shape_counts"].items()) or "No distinct contours"

    ocr_items = dl_feats["ocr_items"]
    ocr_str = (
        "; ".join(f"'{txt}' ({prob:.2f} at {pt})" for txt, prob, pt in ocr_items[:15])
        if ocr_items
        else "No embedded text detected"
    )

    yolo_items = dl_feats["yolo_items"]
    yolo_str = (
        "; ".join(f"{lbl} ({conf:.2f} at {pt})" for lbl, conf, pt in yolo_items[:12])
        if yolo_items
        else "No standard COCO objects detected (typical for stylized logos, diagrams, or UI screens)"
    )

    tone_desc = (
        "Bright" if cv_feats["brightness"] > 170 else ("Dark" if cv_feats["brightness"] < 85 else "Balanced")
    )
    transp_desc = "Yes (RGBA alpha transparency)" if cv_feats["has_alpha"] else "No (opaque RGB)"

    return (
        f"Local Deep Learning & OpenCV Analysis for {source_label}:\n"
        f"- Dimensions & Transparency: {cv_feats['width']}x{cv_feats['height']} px "
        f"(aspect {cv_feats['aspect_ratio']}:1), Alpha: {transp_desc}\n"
        f"- OpenCV Dominant Colors (K-Means): {palette_str}\n"
        f"- OpenCV Visual Metrics: Brightness {cv_feats['brightness']:.1f}/255 ({tone_desc}), "
        f"Contrast {cv_feats['contrast']:.1f}, Sharpness {cv_feats['sharpness']:.1f}, "
        f"Canny Edge Density {cv_feats['edge_density_pct']:.2f}%\n"
        f"- OpenCV Contours & Shapes: {cv_feats['contour_count']} primary contour(s) ({shapes_str})\n"
        f"- EasyOCR CRNN Extracted Text: {ocr_str}\n"
        f"- YOLOv8 CNN Object Detection: {yolo_str}\n"
        f"- UIRegionCNN Classification: {dl_feats['ui_region_label']} (interactive likelihood {dl_feats['ui_clickable_prob']:.2f})"
    )


def analyze_image_file(image_path: str) -> str:
    """Load a local image file and extract its features locally using OpenCV, YOLOv8, UIRegionCNN, and EasyOCR CRNN."""
    cleaned = extract_image_path_from_text(image_path) or image_path.strip(" &'\"").strip()
    if cleaned.lower().startswith("file:///"):
        cleaned = cleaned[8:].replace("/", os.sep)
    cleaned = os.path.normpath(cleaned)

    if not os.path.exists(cleaned):
        return f"Error: Image file not found at '{cleaned}'."

    try:
        raw_bytes = np.fromfile(cleaned, dtype=np.uint8)
        decoded = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if decoded is None:
            with Image.open(cleaned) as pil_img:
                rgba = pil_img.convert("RGBA")
                arr = np.array(rgba)
                alpha_mask = arr[:, :, 3]
                rgb = arr[:, :, :3]
                img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif decoded.ndim == 2:
            alpha_mask = None
            img_bgr = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
        elif decoded.shape[2] == 4:
            alpha_mask = decoded[:, :, 3]
            # Composite transparent background onto neutral white for clean color/edge analysis
            fg = decoded[:, :, :3].astype(np.float32)
            a = (alpha_mask.astype(np.float32) / 255.0)[:, :, None]
            comp = (fg * a + 255.0 * (1.0 - a)).astype(np.uint8)
            img_bgr = comp
        else:
            alpha_mask = None
            img_bgr = decoded[:, :, :3]

        return analyze_image_features(
            img_bgr,
            source_label=f"'{cleaned}'",
            alpha_mask=alpha_mask,
        )
    except Exception as e:
        return f"Error analyzing local image '{cleaned}': {e}"


def _capture_other_tab_or_screen_bgr() -> tuple[np.ndarray, str]:
    """Capture an open browser/image-viewer window if visible, otherwise capture the active display locally."""
    target_title = None
    target_rect = None
    try:
        import win32gui

        viewer_hints = (
            ".png", ".jpg", ".jpeg", ".webp", ".bmp", "photos", "paint",
            "brave", "chrome", "edge", "firefox", "image", "viewer", "preview",
        )
        terminal_hints = ("powershell", "cmd.exe", "windows terminal", "baburao", "visual studio code")

        candidates = []

        def _enum_cb(hwnd, _):
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return
            low = title.lower()
            rect = win32gui.GetWindowRect(hwnd)
            w = rect[2] - rect[0]
            h = rect[3] - rect[1]
            if w < 180 or h < 120:
                return
            is_viewer = any(k in low for k in viewer_hints)
            is_term = any(k in low for k in terminal_hints)
            if is_viewer and not is_term:
                candidates.append((0 if any(e in low for e in IMAGE_EXTENSIONS) else 1, title, rect))

        win32gui.EnumWindows(_enum_cb, None)
        if candidates:
            candidates.sort(key=lambda item: item[0])
            _, target_title, target_rect = candidates[0]
    except Exception:
        pass

    with mss.mss() as sct:
        if target_rect is not None:
            left, top, right, bottom = target_rect
            region = {
                "left": int(left),
                "top": int(top),
                "width": max(1, int(right - left)),
                "height": max(1, int(bottom - top)),
            }
            label = f"Open Tab/Window ('{target_title}')"
        else:
            region = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            label = "Active Screen Display"
        shot = sct.grab(region)
        img_rgb = np.array(Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX"))
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), label


def analyze_active_tab_or_screen(question: str = "", context_image_path: str | None = None) -> str:
    """Analyze the open tab/screen and optionally a referenced local image path using local OpenCV + DL models."""
    reports: list[str] = []

    if context_image_path and os.path.exists(context_image_path):
        reports.append(analyze_image_file(context_image_path))

    try:
        screen_bgr, label = _capture_other_tab_or_screen_bgr()
        reports.append(analyze_image_features(screen_bgr, source_label=label))
    except Exception as e:
        if not reports:
            return f"Error capturing open tab/screen locally: {e}"

    return "\n\n".join(reports)
