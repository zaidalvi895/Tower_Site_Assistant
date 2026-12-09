"""Image interpretation for field panel captures and reference diagrams.

Primary path: Tesseract OCR with three passes
  1. full image (layout, header, model label, measured value, footer)
  2. the line under the word "WARNING" located via ``image_to_data``, read with
     a character whitelist - the large spaced code font is otherwise misread
     (``A-17`` -> ``A-1/7``), which matters because A-17 and A-71 are distinct.
  3. a template crop of the warning line as a fallback/cross-check.
The amber advisory indicator is detected by colour, not by OCR.

Optional: Gemini vision (``VISION_BACKEND=auto|gemini``) as a fallback when OCR
cannot read the warning code, or as a cross-check. Disagreements are reported,
never silently resolved.
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

from . import config
from .ids import CODE_RE, norm_code, norm_model, norm_site

WHITELIST = "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
READING_RE = re.compile(r"\b(TEMP(?:ERATURE)?|HUMIDITY|SUPPLY(?:\s+STATUS)?|COOLING)\s*[:;]\s*([^\n|]+)",
                        re.IGNORECASE)


def _tess():
    import pytesseract
    return pytesseract


def _ocr_full(img: Image.Image) -> str:
    return _tess().image_to_string(img)


def _code_line_from_layout(img: Image.Image) -> tuple[str | None, float | None]:
    """Find the 'WARNING' word and OCR the band beneath it with a whitelist."""
    t = _tess()
    data = t.image_to_data(img, output_type=t.Output.DICT)
    for i, word in enumerate(data["text"]):
        if word.strip().upper().startswith("WARNING"):
            x, y, w, h = (data[k][i] for k in ("left", "top", "width", "height"))
            band = img.crop((max(0, x - 10), y + h, min(img.width, x + w * 6), min(img.height, y + h * 6)))
            band = ImageOps.grayscale(band)
            txt = t.image_to_string(band, config=f"--psm 7 {WHITELIST}").strip()
            conf = None
            try:
                d2 = t.image_to_data(band, config=f"--psm 7 {WHITELIST}", output_type=t.Output.DICT)
                confs = [float(c) for c, w2 in zip(d2["conf"], d2["text"]) if w2.strip() and float(c) > 0]
                conf = round(sum(confs) / len(confs), 1) if confs else None
            except Exception:
                pass
            return txt, conf
    return None, None


def _code_line_template(img: Image.Image) -> str:
    W, H = img.size
    crop = ImageOps.grayscale(img.crop((int(W * 0.2), int(H * 0.42), int(W * 0.6), int(H * 0.55))))
    return _tess().image_to_string(crop, config=f"--psm 7 {WHITELIST}").strip()


def _advisory_indicator(img: Image.Image) -> dict:
    """Count amber pixels (R high, G medium, B low)."""
    small = img.convert("RGB").resize((img.width // 4, img.height // 4))
    px = list(small.getdata())
    amber = sum(1 for r, g, b in px if r > 200 and 140 < g < 210 and b < 110)
    frac = amber / max(1, len(px))
    return {"amber_pixel_fraction": round(frac, 4), "amber_indicator_visible": frac > 0.0008}


def _gemini_read(path: Path) -> dict | None:
    key = config.google_api_key()
    if not key:
        return None
    try:
        from langchain_core.messages import HumanMessage
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0, google_api_key=key)
        b64 = base64.b64encode(path.read_bytes()).decode()
        prompt = ("Read ONLY what is visibly printed on this simulated equipment panel image. "
                  "Return compact JSON with keys: model_label, warning_code, measured_value, "
                  "advisory_indicator_visible (true/false), reported_site, unreadable_fields (list). "
                  "Do not infer anything that is not visible. Use null when unreadable.")
        msg = HumanMessage(content=[{"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"}])
        raw = llm.invoke([msg]).content
        if isinstance(raw, list):
            raw = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw)
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else None
    except Exception as e:  # pragma: no cover - network dependent
        return {"error": f"gemini vision unavailable: {e}"}


def analyze_panel(path: Path, artifact: dict) -> dict:
    img = Image.open(path).convert("RGB")
    full = _ocr_full(img)
    lines = [ln.strip() for ln in full.splitlines() if ln.strip()]

    layout_code_raw, layout_conf = _code_line_from_layout(img)
    template_raw = _code_line_template(img)
    candidates = []
    for raw in (layout_code_raw, template_raw):
        c = norm_code(raw or "")
        if c and CODE_RE.fullmatch(c.replace("-", "-")):
            candidates.append(c)
    code = candidates[0] if candidates else None
    code_agreement = len(set(candidates)) <= 1 and bool(candidates)

    model = norm_model(full)
    reading_m = READING_RE.search(full)
    reading = None
    if reading_m:
        reading = {"label": reading_m.group(1).upper(), "value": reading_m.group(2).strip()}
        if re.fullmatch(r"[-–—\s]*", reading["value"]):
            reading["value"] = "--"
            reading["note"] = "Field is blank/dashed - no value is displayed."
    header_id = re.search(r"\b(PANEL|DIAG)-\d{3}\b", full)
    site_m = re.search(r"Reported site:\s*([A-Z]{3}-[0-9O]{3})", full, re.I)
    advisory = _advisory_indicator(img)

    result = {
        "artifact_id": artifact["artifact_id"],
        "evidence_type": "field_observation (simulated capture at a point in time)",
        "file_path": artifact["file_path"] if artifact.get("source_type") != "user_upload" else "session upload",
        "visible": {
            "header_artifact_id": header_id.group(0) if header_id else None,
            "model_label": model,
            "warning_code": code,
            "measured_value": reading,
            "advisory_indicator": "amber ADVISORY indicator visible" if advisory["amber_indicator_visible"]
                                   else "no amber indicator detected",
            "reported_site_footer": norm_site(site_m.group(1)) if site_m else None,
        },
        "ocr": {
            "engine": "tesseract",
            "full_text_lines": lines,
            "warning_line_reads": {"layout_band": layout_code_raw, "template_crop": template_raw},
            "warning_line_confidence": layout_conf,
            "code_reads_agree": code_agreement,
        },
        "catalogue_metadata": {k: artifact.get(k) for k in ("equipment_model", "site_id", "description")},
        "limitations": [
            "Shows only what was visible when the image was captured; not live telemetry (EM-08, SOP-08).",
            "Does not establish internal conditions, causes or electrical state (SOP-02, EM-07).",
        ],
    }
    unreadable = [k for k, v in (("model_label", model), ("warning_code", code)) if not v]
    if not code_agreement and candidates:
        unreadable.append("warning_code (OCR passes disagree: " + ", ".join(candidates) + ")")
    if unreadable:
        result["unreadable_or_uncertain"] = unreadable
        result["recommendation"] = "Request a clearer image or the explicit code/model (TG-08, EM-08)."

    backend = config.VISION_BACKEND.lower()
    if backend == "gemini" or (backend == "auto" and unreadable):
        g = _gemini_read(path)
        if g:
            result["gemini_vision_crosscheck"] = g
    return result


def analyze_diagram(path: Path, artifact: dict) -> dict:
    img = Image.open(path).convert("RGB")
    text = _ocr_full(img)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    labels = [lbl for lbl in ("Model label", "Warning field", "Measured value", "Status indicator")
              if lbl.lower() in text.lower()]
    measured = re.search(r"\b(TEMPERATURE|HUMIDITY|SUPPLY STATUS)\b", text)
    return {
        "artifact_id": artifact["artifact_id"],
        "evidence_type": "reference_diagram (labelled layout; NOT a current site condition)",
        "file_path": artifact["file_path"],
        "equipment_model": artifact["equipment_model"],
        "labelled_fields": labels,
        "measured_value_field_label": measured.group(1) if measured else None,
        "layout_description": (
            "Model label at the top of the panel; warning field (e.g. 'WARNING: --') at the top of "
            "the display window; measured-value field below it inside the same display "
            f"({measured.group(1) if measured else 'measured value'}); amber ADVISORY status "
            "indicator below the display."),
        "ocr_lines": lines,
        "limitations": ["Reference diagram only - it does not depict any installed unit's "
                        "current condition (TG-07, EM-08)."],
    }


def image_bytes(path: Path) -> bytes:
    buf = io.BytesIO()
    Image.open(path).save(buf, format="PNG")
    return buf.getvalue()
