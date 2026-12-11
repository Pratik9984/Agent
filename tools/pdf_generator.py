"""
Local Offline PDF Generator for Baburao 2.0.
Converts raw text, Markdown notes, conversation responses, local text/code files,
and local images (PNG/JPG/WEBP/BMP) into clean multi-page PDF documents offline.
"""

import os
import re
import datetime
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

GENERATE_PDF_SCHEMA = {
    "name": "generate_pdf",
    "description": (
        "Generate a clean local PDF file from text/Markdown content, a local text/code file, "
        "or a local image file (PNG/JPG/WEBP/BMP). Returns the saved PDF path."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "Text or Markdown body to write into the PDF (optional if source_file is provided).",
            },
            "title": {
                "type": "string",
                "description": "Optional document title shown at the top of page 1 and used for default filename.",
            },
            "output_path": {
                "type": "string",
                "description": "Optional target .pdf file path. Defaults to next to source_file or ~/Documents/Baburao_PDFs/.",
            },
            "source_file": {
                "type": "string",
                "description": "Optional local image or text file path to convert directly into a PDF.",
            },
        },
        "required": [],
    },
}

_UNICODE_TYPO_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2026": "...",
        "\u2192": "->",
        "\u2190": "<-",
        "\u21d2": "=>",
        "\u2022": "\x95",
        "\u00a0": " ",
        "\u2011": "-",
        "\u2212": "-",
        "\u2713": "[OK]",
        "\u2714": "[OK]",
    }
)


def _default_pdf_dir() -> Path:
    docs = Path.home() / "Documents"
    base = (docs / "Baburao_PDFs") if docs.exists() else (Path(os.getcwd()) / "generated_pdfs")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _slugify(text: str, fallback: str = "document") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip()).strip("_").lower()
    return (cleaned[:36] or fallback)


def _resolve_output_pdf_path(output_path: str = "", title: str = "", source_file: str = "") -> Path:
    if output_path and output_path.strip():
        raw = output_path.strip().strip("'\"")
        p = Path(os.path.expanduser(raw))
        if p.is_dir() or raw.endswith(("\\", "/")):
            p.mkdir(parents=True, exist_ok=True)
            stem = Path(source_file).stem if source_file else _slugify(title)
            return p / f"{stem}.pdf"
        if p.suffix.lower() != ".pdf":
            p = p.with_suffix(".pdf")
        if not p.is_absolute():
            p = _default_pdf_dir() / p
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    if source_file:
        sp = Path(source_file)
        if sp.parent.exists():
            candidate = sp.with_suffix(".pdf")
            if candidate.exists():
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                candidate = sp.parent / f"{sp.stem}_{stamp}.pdf"
            return candidate

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = _slugify(title, fallback="baburao_note")
    return _default_pdf_dir() / f"{slug}_{stamp}.pdf"


def _can_encode_winansi(text: str) -> bool:
    norm = text.translate(_UNICODE_TYPO_MAP)
    try:
        norm.encode("cp1252")
        return True
    except UnicodeEncodeError:
        return False


def _pdf_escape_bytes(text: str) -> bytes:
    norm = text.translate(_UNICODE_TYPO_MAP)
    raw = norm.encode("cp1252", errors="replace")
    raw = raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    return raw


def _wrap_line_chars(text: str, max_chars: int) -> list[str]:
    """Word-wrap text within max_chars, hard-splitting any single token longer than max_chars."""
    if not text:
        return [""]
    words = text.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        while len(w) > max_chars:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(w[:max_chars])
            w = w[max_chars:]
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    if cur or not lines:
        lines.append(cur)
    return lines


def _parse_markdown_blocks(content: str) -> list[tuple[str, float, float, str]]:
    """Convert plain text / Markdown into (font_key, font_size, leading, rendered_line) items."""
    items: list[tuple[str, float, float, str]] = []
    in_code = False

    for raw_line in content.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue

        if in_code or (stripped.startswith("|") and stripped.endswith("|")):
            for sub in _wrap_line_chars(raw_line.expandtabs(4), 80):
                items.append(("F3", 9.5, 13.5, sub))
            continue

        if not stripped:
            items.append(("F1", 11.0, 9.0, ""))
            continue

        if re.match(r"^-{3,}$|^\*{3,}$", stripped):
            items.append(("RULE", 0.0, 12.0, ""))
            continue

        h_m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h_m:
            lvl = len(h_m.group(1))
            h_txt = re.sub(r"\*\*(.*?)\*\*", r"\1", h_m.group(2).strip())
            size = {1: 15.5, 2: 13.5, 3: 12.0, 4: 11.0}[lvl]
            max_c = int(495 / (size * 0.54))
            items.append(("F1", 11.0, 5.0, ""))
            for sub in _wrap_line_chars(h_txt, max_c):
                items.append(("F2", size, size + 5.0, sub))
            continue

        b_m = re.match(r"^(?:[-*+]\s+|\d+\.\s+)(.*)$", stripped)
        if b_m:
            prefix = "\x95  " if stripped[0] in "-*+" else (stripped.split()[0] + " ")
            body = re.sub(r"\*\*(.*?)\*\*", r"\1", b_m.group(1).strip())
            body = re.sub(r"`([^`]+)`", r"\1", body)
            wrapped = _wrap_line_chars(body, 78)
            for idx, sub in enumerate(wrapped):
                line_txt = f"  {prefix}{sub}" if idx == 0 else f"      {sub}"
                items.append(("F1", 11.0, 15.5, line_txt))
            continue

        clean = re.sub(r"\*\*(.*?)\*\*", r"\1", stripped)
        clean = re.sub(r"`([^`]+)`", r"\1", clean)
        is_bold_line = stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4
        f_key = "F2" if is_bold_line else "F1"
        max_c = 78 if is_bold_line else 84
        for sub in _wrap_line_chars(clean, max_c):
            items.append((f_key, 11.0, 15.5, sub))

    return items


def _write_vector_text_pdf(content: str, title: str, out_path: Path):
    """Write a standards-compliant multi-page vector PDF 1.4 with selectable Type1 text."""
    page_w, page_h = 595.28, 841.89
    margin_x = 50.0
    top_y = page_h - 56.0
    bottom_y = 54.0

    items = _parse_markdown_blocks(content)
    pages_ops: list[list[bytes]] = []
    cur_ops: list[bytes] = []
    y = top_y

    if title.strip():
        t_clean = re.sub(r"\*\*(.*?)\*\*", r"\1", title.strip())
        for sub in _wrap_line_chars(t_clean, 48):
            y -= 21.0
            esc = _pdf_escape_bytes(sub)
            cur_ops.append(f"BT /F2 17 Tf 0.10 0.14 0.22 rg {margin_x:.1f} {y:.1f} Td (".encode("ascii") + esc + b") Tj ET")
        y -= 10.0
        cur_ops.append(f"0.82 0.85 0.90 RG 0.8 w {margin_x:.1f} {y:.1f} m {page_w - margin_x:.1f} {y:.1f} l S".encode("ascii"))
        y -= 12.0

    for f_key, f_size, leading, line_txt in items:
        if y - leading < bottom_y:
            pages_ops.append(cur_ops)
            cur_ops = []
            y = top_y

        y -= leading
        if f_key == "RULE":
            cur_ops.append(
                f"0.85 0.87 0.90 RG 0.6 w {margin_x:.1f} {y + 4:.1f} m {page_w - margin_x:.1f} {y + 4:.1f} l S".encode("ascii")
            )
            continue
        if not line_txt:
            continue

        esc = _pdf_escape_bytes(line_txt)
        color = "0.12 0.16 0.24 rg" if f_key == "F2" else ("0.18 0.20 0.24 rg" if f_key == "F3" else "0.13 0.13 0.15 rg")
        cur_ops.append(
            f"BT /{f_key} {f_size:.1f} Tf {color} {margin_x:.1f} {y:.1f} Td (".encode("ascii") + esc + b") Tj ET"
        )

    if cur_ops or not pages_ops:
        pages_ops.append(cur_ops)

    total_pages = len(pages_ops)
    ts_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    for idx, ops in enumerate(pages_ops, 1):
        footer_l = _pdf_escape_bytes(f"Generated by Baburao 2.0  |  {ts_str}")
        footer_r = _pdf_escape_bytes(f"Page {idx} of {total_pages}")
        ops.append(f"0.88 0.89 0.92 RG 0.5 w {margin_x:.1f} 38.0 m {page_w - margin_x:.1f} 38.0 l S".encode("ascii"))
        ops.append(f"BT /F1 8.5 Tf 0.45 0.48 0.52 rg {margin_x:.1f} 25.0 Td (".encode("ascii") + footer_l + b") Tj ET")
        ops.append(f"BT /F1 8.5 Tf 0.45 0.48 0.52 rg {page_w - margin_x - 58:.1f} 25.0 Td (".encode("ascii") + footer_r + b") Tj ET")

    # Assemble PDF objects:
    # 1: Catalog, 2: Pages, 3: Helvetica, 4: Helvetica-Bold, 5: Courier, 6..: Page + Content pairs
    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    objects[4] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
    objects[5] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"

    kid_refs: list[str] = []
    next_id = 6
    for ops in pages_ops:
        page_id = next_id
        stream_id = next_id + 1
        next_id += 2
        kid_refs.append(f"{page_id} 0 R")

        stream_bytes = b"\n".join(ops)
        objects[stream_id] = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.2f} {page_h:.2f}] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
            f"/Contents {stream_id} 0 R >>"
        ).encode("ascii")

    kids_str = " ".join(kid_refs)
    objects[2] = f"<< /Type /Pages /Kids [{kids_str}] /Count {len(kid_refs)} >>".encode("ascii")

    max_obj_id = next_id - 1
    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}

    for oid in range(1, max_obj_id + 1):
        offsets[oid] = len(buf)
        buf.extend(f"{oid} 0 obj\n".encode("ascii"))
        buf.extend(objects[oid])
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {max_obj_id + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for oid in range(1, max_obj_id + 1):
        buf.extend(f"{offsets[oid]:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {max_obj_id + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    out_path.write_bytes(bytes(buf))


def _load_unicode_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for fname in ("Nirmala.ttf", "segoeui.ttf", "arial.ttf", "calibri.ttf"):
        fpath = win_fonts / fname
        if fpath.exists():
            try:
                return ImageFont.truetype(str(fpath), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _write_unicode_pillow_pdf(content: str, title: str, out_path: Path):
    """Render full Unicode/Devanagari multi-page A4 PDF at 180 DPI via Pillow TrueType fonts."""
    dpi = 180.0
    pw, ph = int(8.27 * dpi), int(11.69 * dpi)  # 1488 x 2104 px
    mx, my = 110, 120
    body_font = _load_unicode_font(26)
    title_font = _load_unicode_font(38)

    pages: list[Image.Image] = []
    img = Image.new("RGB", (pw, ph), "white")
    draw = ImageDraw.Draw(img)
    y = my

    if title.strip():
        for sub in _wrap_line_chars(title.strip(), 46):
            draw.text((mx, y), sub, fill=(24, 34, 54), font=title_font)
            y += 48
        y += 12
        draw.line([(mx, y), (pw - mx, y)], fill=(205, 212, 224), width=2)
        y += 24

    for raw_line in content.replace("\r\n", "\n").split("\n"):
        for sub in _wrap_line_chars(raw_line, 66):
            if y + 38 > ph - my:
                pages.append(img)
                img = Image.new("RGB", (pw, ph), "white")
                draw = ImageDraw.Draw(img)
                y = my
            draw.text((mx, y), sub, fill=(32, 34, 38), font=body_font)
            y += 36

    pages.append(img)
    pages[0].save(
        str(out_path),
        "PDF",
        resolution=dpi,
        save_all=True,
        append_images=pages[1:],
    )


def _convert_image_to_pdf(image_path: Path, out_path: Path) -> str:
    """Convert a local image (PNG/JPG/WEBP/BMP/TIFF) to a crisp A4-fitted PDF offline."""
    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")

        iw, ih = rgb.size
        # Place centered on a clean 150-DPI A4 page (portrait or landscape matching aspect)
        dpi = 150.0
        landscape = iw > ih * 1.15
        pw, ph = (int(11.69 * dpi), int(8.27 * dpi)) if landscape else (int(8.27 * dpi), int(11.69 * dpi))
        pad = 75
        scale = min((pw - 2 * pad) / max(1, iw), (ph - 2 * pad) / max(1, ih), 2.5)
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (pw, ph), (255, 255, 255))
        canvas.paste(resized, ((pw - nw) // 2, (ph - nh) // 2))
        canvas.save(str(out_path), "PDF", resolution=dpi)

    return f"Successfully converted image '{image_path}' to PDF: {out_path}"


def generate_pdf(
    content: str = "",
    title: str = "",
    output_path: str = "",
    source_file: str = "",
) -> str:
    """Generate a PDF locally from text/Markdown, a text/code file, or an image file."""
    try:
        src_clean = (source_file or "").strip().strip(" &'\"").strip()
        if src_clean.lower().startswith("file:///"):
            src_clean = src_clean[8:].replace("/", os.sep)

        if src_clean:
            src_path = Path(os.path.normpath(src_clean))
            if not src_path.exists():
                return f"Error: Source file not found at '{src_path}'."

            out_pdf = _resolve_output_pdf_path(output_path=output_path, title=title or src_path.stem, source_file=str(src_path))
            if src_path.suffix.lower() in IMAGE_EXTS:
                return _convert_image_to_pdf(src_path, out_pdf)

            text_body = src_path.read_text(encoding="utf-8", errors="replace")
            doc_title = title.strip() or src_path.name
            if _can_encode_winansi(doc_title + "\n" + text_body):
                _write_vector_text_pdf(text_body, doc_title, out_pdf)
            else:
                _write_unicode_pillow_pdf(text_body, doc_title, out_pdf)
            return f"Successfully converted '{src_path}' to PDF: {out_pdf}"

        body = (content or "").strip()
        if not body:
            return "Error: No text content or source_file provided to generate a PDF."

        doc_title = (title or "").strip()
        out_pdf = _resolve_output_pdf_path(output_path=output_path, title=doc_title or body[:32])
        if _can_encode_winansi(doc_title + "\n" + body):
            _write_vector_text_pdf(body, doc_title, out_pdf)
        else:
            _write_unicode_pillow_pdf(body, doc_title, out_pdf)

        return f"Successfully generated PDF: {out_pdf}"
    except Exception as e:
        return f"Error generating PDF: {e}"
