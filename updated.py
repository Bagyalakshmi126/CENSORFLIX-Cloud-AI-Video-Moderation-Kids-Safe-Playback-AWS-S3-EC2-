import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF

try:
    import boto3
except ImportError:
    boto3 = None

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_core.tools import tool
except ImportError:
    HumanMessage = None
    SystemMessage = None

    def tool(*_args, **_kwargs):
        def _decorator(func):
            return func
        return _decorator

try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None


DEFAULT_BUCKET = "auto-censor-movies-raw-bagya"
DEFAULT_REGION = "ap-south-1"

EXCLUDED_TITLE_SLUGS = {
    "movie1",
    "movie2",
    "movie_1",
    "movie_2",
    "movie 1",
    "movie 2",
    "movie one",
    "movie two",
    "test",
    "sample",
}

DEFAULT_WEIGHTS: dict[str, float] = {
    "nudity": 5.0,
    "gore": 5.0,
    "strong_abuse": 4.0,
    "violence": 3.0,
    "smoking_drugs": 2.0,
    "mild_language": 1.0,
}

CATEGORY_COLORS: dict[str, str] = {
    "nudity": "#ff4da6",
    "gore": "#ff5252",
    "strong_abuse": "#ff9800",
    "violence": "#c084fc",
    "smoking_drugs": "#34d399",
    "mild_language": "#38bdf8",
}

CATEGORY_REASONS: dict[str, str] = {
    "nudity": "Nudity, kissing, or romantic/intimate scene flagged by visual screening.",
    "gore": "Blood/gore detected — high-severity visual hazard for kids.",
    "strong_abuse": "Strong abusive/profane speech flagged by audio toxicity check.",
    "violence": "Physical violence/fight scene flagged by vision classifier.",
    "smoking_drugs": "Smoking, alcohol, or drug usage detected in scene.",
    "mild_language": "Mild offensive language or manual blur interval flagged.",
}

DEFAULT_BANDS: dict[str, float] = {
    "U_max_rate": 120.0,
    "UA_max_rate": 1500.0,
}


# ---------------------------------------------------------------------------
# LangChain Agent Tools + Optional LLM Context Verifier
# ---------------------------------------------------------------------------
@tool("audio_toxicity_agent")
def audio_toxicity_agent_tool(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract speech, profanity, and toxicity segments."""
    audio_cats = {"mild_language", "strong_abuse", "profanity", "toxicity"}
    return [
        s for s in segments
        if str(s.get("category", "")).lower().replace(" ", "_") in audio_cats
    ]


@tool("vision_scene_agent")
def vision_scene_agent_tool(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract visual moderation segments (nudity, gore, violence, smoking/drugs)."""
    vision_cats = {"violence", "gore", "nudity", "smoking_drugs", "weapons", "blood"}
    return [
        s for s in segments
        if str(s.get("category", "")).lower().replace(" ", "_") in vision_cats
    ]


@tool("context_verifier_agent")
def context_verifier_agent_tool(
    flagged_segments: list[dict[str, Any]],
    min_confidence: float = 0.70,
) -> dict[str, list[dict[str, Any]]]:
    """Re-verify flagged segments by confidence threshold."""
    upheld = [s for s in flagged_segments if float(s.get("confidence", 1.0)) >= min_confidence]
    review = [s for s in flagged_segments if float(s.get("confidence", 1.0)) < min_confidence]
    return {"upheld": upheld, "review": review}


def _invoke_tool(lc_tool: Any, payload: dict[str, Any]) -> Any:
    if hasattr(lc_tool, "invoke"):
        return lc_tool.invoke(payload)
    return lc_tool(**payload)


def _llm_verify_flagged_segments(
    flagged_segments: list[dict[str, Any]],
    model_name: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Review ONLY flagged segments with ChatOpenAI when OPENAI_API_KEY is present."""
    if not flagged_segments:
        return {"used_llm": False, "reason": "No flagged segments to verify.", "notes": []}

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or ChatOpenAI is None or HumanMessage is None or SystemMessage is None:
        return {
            "used_llm": False,
            "reason": "Deterministic fallback (no OPENAI_API_KEY or langchain-openai installed).",
            "notes": [],
        }

    llm = ChatOpenAI(model=model_name, temperature=0, api_key=api_key)
    compact_payload = json.dumps(flagged_segments[:25], ensure_ascii=True)
    messages = [
        SystemMessage(
            content=(
                "You are a compliance Context Verifier for OTT screening. "
                "Review ONLY the flagged segments and return concise JSON: "
                '{"upheld_indices": [...], "notes": ["..."]}. Do not alter scores.'
            )
        ),
        HumanMessage(content=f"Flagged segments: {compact_payload}"),
    ]

    try:
        response = llm.invoke(messages)
        text = str(getattr(response, "content", response))
        parsed = json.loads(text) if text.strip().startswith("{") else {}
        return {
            "used_llm": True,
            "model": model_name,
            "upheld_indices": parsed.get("upheld_indices", []),
            "notes": parsed.get("notes", [])[:5],
        }
    except Exception as exc:
        return {
            "used_llm": False,
            "reason": f"LLM fallback after error: {exc}",
            "notes": [],
        }


def run_multi_agent_pipeline(
    segments: list[dict[str, Any]],
    min_confidence: float = 0.70,
    enable_llm_verifier: bool = False,
    model_name: str = "gpt-4o-mini",
) -> dict[str, Any]:
    audio_hits = _invoke_tool(audio_toxicity_agent_tool, {"segments": segments})
    vision_hits = _invoke_tool(vision_scene_agent_tool, {"segments": segments})
    verified = _invoke_tool(
        context_verifier_agent_tool,
        {"flagged_segments": segments, "min_confidence": min_confidence},
    )
    upheld = verified.get("upheld", [])
    review = verified.get("review", [])

    llm_audit = (
        _llm_verify_flagged_segments(upheld + review, model_name=model_name)
        if enable_llm_verifier
        else {"used_llm": False, "reason": "LLM verifier off (deterministic mode).", "notes": []}
    )

    return {
        "audio_count": len(audio_hits),
        "vision_count": len(vision_hits),
        "upheld_count": len(upheld),
        "review_count": len(review),
        "llm_verifier": llm_audit,
    }


# ---------------------------------------------------------------------------
# Dynamic Real-Title Discovery & Category Normalization
# ---------------------------------------------------------------------------
def _is_placeholder_title(name: str) -> bool:
    cleaned = name.strip().lower().replace("_", " ")
    return (not cleaned) or (cleaned in EXCLUDED_TITLE_SLUGS) or cleaned.startswith("movie ")


def _discover_s3_titles(bucket: str, region: str) -> list[str]:
    if boto3 is None or not bucket.strip():
        return []
    found: list[str] = []
    try:
        s3 = boto3.client("s3", region_name=region)
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket):
            for obj in page.get("Contents", []):
                key = str(obj.get("Key", ""))
                parts = [p for p in key.split("/") if p]
                if not parts:
                    continue
                if parts[0] in {"runs", "raw", "certificates", "blurred", "manifests"} and len(parts) >= 2:
                    candidate = parts[1]
                else:
                    candidate = parts[0]
                if "." in candidate and len(parts) == 1:
                    candidate = Path(candidate).stem
                if not _is_placeholder_title(candidate) and candidate not in found:
                    found.append(candidate)
    except Exception:
        return []
    return found


def discover_real_titles(
    runs_dir: Path = Path("runs"),
    sync_s3: bool = False,
    bucket: str = DEFAULT_BUCKET,
    region: str = DEFAULT_REGION,
) -> list[str]:
    titles: list[str] = []
    if runs_dir.exists() and runs_dir.is_dir():
        for child in sorted(runs_dir.iterdir()):
            if child.is_dir() and not _is_placeholder_title(child.name):
                titles.append(child.name)

    if sync_s3:
        for s3_title in _discover_s3_titles(bucket, region):
            if s3_title not in titles:
                titles.append(s3_title)

    return titles


def _normalize_category(raw_cat: str) -> str:
    low = raw_cat.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "blood": "gore",
        "profanity": "strong_abuse",
        "abuse": "strong_abuse",
        "toxicity": "strong_abuse",
        "language": "mild_language",
        "mild_words": "mild_language",
        "smoking": "smoking_drugs",
        "drugs": "smoking_drugs",
        "weapon": "violence",
        "weapons": "violence",
        "fight": "violence",
        "nude": "nudity",
        "nudity": "nudity",
        "romantic": "nudity",
        "romance": "nudity",
        "kiss": "nudity",
        "kissing": "nudity",
        "intimate": "nudity",
        "intimacy": "nudity",
        "sexual": "nudity",
        "explicit": "nudity",
        "exposed": "nudity",
        "suggestive": "nudity",
        "nudenet": "nudity",
    }
    return aliases.get(low, low if low in DEFAULT_WEIGHTS else "nudity")


def load_real_title_data(
    title_id: str, runs_dir: Path = Path("runs")
) -> tuple[float, list[dict[str, Any]], Path | None, str]:
    runtime_sec = 0.0
    segments: list[dict[str, Any]] = []
    blurred_video: Path | None = None
    source_notes: list[str] = []

    title_dir = runs_dir / title_id
    if not title_dir.exists() or not title_dir.is_dir():
        return runtime_sec, segments, blurred_video, f"No local folder at runs/{title_id}"

    all_mp4s = sorted(title_dir.rglob("*.mp4"))
    for candidate in [
        title_dir / "kids_safe_blurred_h264.mp4",
        title_dir / "blurred.mp4",
        title_dir / "censored.mp4",
        title_dir / f"{title_id}_blurred.mp4",
    ]:
        if candidate.exists():
            blurred_video = candidate
            break

    if blurred_video is None and all_mp4s:
        for mp4 in all_mp4s:
            low = mp4.stem.lower()
            if any(k in low for k in ("blur", "censor", "kids")):
                blurred_video = mp4
                break
        if blurred_video is None:
            blurred_video = all_mp4s[0]

    preferred = [
        title_dir / "cues.json",
        title_dir / "segments.json",
        title_dir / "manifest.json",
        title_dir / "playback_manifest.json",
        title_dir / "audit.json",
    ]
    json_candidates = [p for p in preferred if p.exists()]
    for p in sorted(title_dir.glob("*.json")):
        if p not in json_candidates:
            json_candidates.append(p)

    for meta_file in json_candidates:
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for rkey in ("runtime_sec", "duration_sec", "duration", "runtime"):
                    if rkey in raw and raw[rkey]:
                        runtime_sec = float(raw[rkey])
                        break
                raw_items = (
                    raw.get("segments")
                    or raw.get("cues")
                    or raw.get("intervals")
                    or raw.get("cuts")
                    or raw.get("detections")
                    or raw.get("events")
                    or raw.get("rules")
                    or []
                )
            elif isinstance(raw, list):
                raw_items = raw
            else:
                raw_items = []

            parsed: list[dict[str, Any]] = []
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                start = float(item.get("start", item.get("start_sec", item.get("start_time", 0.0))))
                end = float(item.get("end", item.get("end_sec", item.get("end_time", start))))
                raw_cat = str(
                    item.get("category", item.get("label", item.get("type", item.get("class", "nudity"))))
                )
                cat = _normalize_category(raw_cat)
                conf = float(item.get("confidence", item.get("score", 1.0)))
                default_reason = (
                    f"{raw_cat.replace('_', ' ').title()} cue flagged for kids-safe blur."
                    if raw_cat.lower() not in {"", "none", "null"}
                    else CATEGORY_REASONS.get(cat, "Flagged during screening.")
                )
                reason = str(item.get("reason", item.get("text", item.get("word", default_reason))))
                parsed.append({
                    "start": start,
                    "end": end,
                    "category": cat,
                    "confidence": conf,
                    "reason": reason,
                })
            if parsed:
                segments = parsed
                source_notes.append(f"Loaded {len(parsed)} segments from {meta_file.name}")
                break
        except Exception as exc:
            source_notes.append(f"Skipped {meta_file.name}: {exc}")

    if runtime_sec <= 0.0 and segments:
        runtime_sec = max(float(s.get("end", 0.0)) for s in segments)

    if not source_notes:
        source_notes.append(f"Folder: runs/{title_id} ({len(all_mp4s)} mp4, {len(json_candidates)} json)")

    return runtime_sec, segments, blurred_video, " · ".join(source_notes)


def parse_manual_intervals(raw_text: str, default_category: str = "nudity") -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    if not raw_text.strip():
        return intervals
    cat = _normalize_category(default_category)
    for token in raw_text.split(","):
        part = token.strip()
        if "-" not in part:
            continue
        start_s, end_s = part.split("-", 1)
        try:
            s_val = float(start_s.strip())
            e_val = float(end_s.strip())
            if e_val > s_val:
                intervals.append({
                    "start": s_val,
                    "end": e_val,
                    "category": cat,
                    "confidence": 1.0,
                    "reason": f"Manual {cat.replace('_', ' ')} blur interval added by editor.",
                })
        except ValueError:
            continue
    return intervals


# ---------------------------------------------------------------------------
# Deterministic Scoring, SHA-256 Digest & Exports (PDF / JSON / TXT)
# ---------------------------------------------------------------------------
def compute_certificate(
    title: str,
    title_id: str,
    runtime_sec: float,
    segments: list[dict[str, Any]],
    weights: dict[str, float],
    bands: dict[str, float],
    target_band: str,
    kids_safe_blur: bool,
) -> dict[str, Any]:
    mode_label = (
        "Kids-Safe Full-Frame Gaussian Blur (ON)"
        if kids_safe_blur
        else "Editor Screening Mode (Kids-Safe Blur OFF)"
    )
    kids_mult = 1.5 if kids_safe_blur else 1.0

    categories: dict[str, dict[str, Any]] = {
        cat: {"score": 0.0, "segments": 0} for cat in weights
    }
    actioned: list[dict[str, Any]] = []
    cut_list: list[dict[str, Any]] = []

    for idx, seg in enumerate(segments, start=1):
        cat = _normalize_category(str(seg.get("category", "nudity")))
        start = round(float(seg.get("start", 0.0)), 2)
        end = round(float(seg.get("end", start)), 2)
        duration = round(max(0.0, end - start), 2)
        confidence = float(seg.get("confidence", 1.0))
        weight = float(weights.get(cat, 1.0))
        mult = (
            kids_mult
            if (kids_safe_blur and cat in {"gore", "violence", "nudity", "strong_abuse"})
            else 1.0
        )
        score = round(duration * confidence * weight * mult, 2)
        action = "BLUR" if kids_safe_blur else "FLAG_CUT"
        reason = str(seg.get("reason", CATEGORY_REASONS.get(cat, "Flagged during screening.")))

        if cat not in categories:
            categories[cat] = {"score": 0.0, "segments": 0}
        categories[cat]["score"] = round(categories[cat]["score"] + score, 2)
        categories[cat]["segments"] += 1

        actioned.append({
            "start": start,
            "end": end,
            "duration_sec": duration,
            "category": cat,
            "confidence": round(confidence, 4),
            "score": score,
            "action": action,
            "reason": reason,
        })
        cut_list.append({
            "cut_id": idx,
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "category": cat.replace("_", " "),
            "action": action,
            "severity_score": score,
            "reason_blurred": reason,
        })

    aggregate_severity = round(sum(v["score"] for v in categories.values()), 2)
    hours = max(float(runtime_sec) / 3600.0, 1e-6)
    rate_per_hour = round(aggregate_severity / hours, 1)

    has_high_conf_gore = any(
        s["category"] == "gore" and s["confidence"] >= 0.85 for s in actioned
    )
    if has_high_conf_gore:
        band = "A"
        hard_gate = "A confirmed independently: confident gore detection (>= 0.85)"
    elif rate_per_hour < bands["U_max_rate"]:
        band = "U"
        hard_gate = f"Passed: rate/hr ({rate_per_hour}) < U threshold ({bands['U_max_rate']})"
    elif rate_per_hour < bands["UA_max_rate"]:
        band = "UA"
        hard_gate = f"Passed: rate/hr ({rate_per_hour}) < UA threshold ({bands['UA_max_rate']})"
    else:
        band = "A"
        hard_gate = f"A threshold reached: rate/hr ({rate_per_hour}) >= UA threshold ({bands['UA_max_rate']})"

    canonical_payload = {
        "title_id": title_id,
        "runtime_sec": round(float(runtime_sec), 2),
        "kids_safe_blur": bool(kids_safe_blur),
        "redaction_mode": mode_label,
        "weights": {k: float(weights[k]) for k in sorted(weights)},
        "segments": sorted(
            actioned,
            key=lambda x: (x["start"], x["end"], x["category"], x["score"], x["action"]),
        ),
        "categories": {k: categories[k] for k in sorted(categories)},
        "aggregate_severity": aggregate_severity,
        "rate_per_hour": rate_per_hour,
        "band": band,
        "hard_gate": hard_gate,
    }
    digest = (
        hashlib.sha256(
            json.dumps(
                canonical_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
        .hexdigest()[:16]
        .upper()
    )

    verdict = (
        f"Kids-Safe Blur ACTIVE: flagged intervals blurred for viewer safety "
        f"(band '{band}', target '{target_band}', rate {rate_per_hour}/hr)."
        if kids_safe_blur
        else f"Editor Screening Mode: compliance & cut-list evaluation active "
        f"(band '{band}', target '{target_band}', rate {rate_per_hour}/hr)."
    )

    return {
        "title": title,
        "title_id": title_id,
        "kids_safe_blur": kids_safe_blur,
        "redaction_mode": mode_label,
        "band": band,
        "runtime_sec": round(float(runtime_sec), 1),
        "issued_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "segments_actioned": len(actioned),
        "aggregate_severity": aggregate_severity,
        "rate_per_hour": rate_per_hour,
        "hard_gate": hard_gate,
        "decision_digest": digest,
        "categories": categories,
        "segments": actioned,
        "cut_list": cut_list,
        "verdict": verdict,
    }


def build_exports(
    cert: dict[str, Any], agent_summary: dict[str, Any]
) -> tuple[bytes, str, str]:
    audit_payload = {**cert, "agent_audit": agent_summary}
    audit_json = json.dumps(audit_payload, indent=2)

    cat_lines = "\n".join(
        f"  {cat.replace('_', ' '):<15} {info['score']:>6.2f}  ({info['segments']} segments)"
        for cat, info in cert["categories"].items()
    )
    verdict_txt = (
        f"CERTIFICATE OF SCREENING\n"
        f"Title: {cert['title']}\n"
        f"Title ID: {cert['title_id']}\n"
        f"Mode: {cert['redaction_mode']}\n"
        f"Band: {cert['band']}\n"
        f"Runtime Screened: {cert['runtime_sec']} s\n"
        f"Issued: {cert['issued_at']}\n"
        f"Segments Actioned: {cert['segments_actioned']}\n"
        f"Aggregate Severity: {cert['aggregate_severity']} points ({cert['rate_per_hour']} per hour)\n"
        f"Hard Gate: {cert['hard_gate']}\n"
        f"Decision Digest: {cert['decision_digest']}\n\n"
        f"Severity by Category:\n{cat_lines}\n\n"
        f"Verdict: {cert['verdict']}\n"
    )

    pdf = FPDF()
    pdf.add_page()
    usable_w = max(float(pdf.epw), 40.0)

    pdf.set_font("Helvetica", "B", 16)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 10, "CERTIFICATE OF SCREENING", ln=True, align="C")

    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 6, "AI Auto-Censor Screening Board", ln=True, align="C")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 14)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 10, f"Band: {cert['band']}", ln=True, align="C")
    pdf.ln(3)

    pdf.set_font("Helvetica", "", 11)
    rows = [
        ("Title", str(cert["title"])),
        ("Title ID", str(cert["title_id"])),
        ("Screening mode", str(cert["redaction_mode"])),
        ("Runtime screened", f"{cert['runtime_sec']} s"),
        ("Issued", str(cert["issued_at"])),
        ("Segments actioned", str(cert["segments_actioned"])),
        ("Aggregate severity", f"{cert['aggregate_severity']} points ({cert['rate_per_hour']} per hour)"),
        ("Hard gate", str(cert["hard_gate"])),
        ("Decision digest", str(cert["decision_digest"])),
    ]
    for label, val in rows:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 7, f"{label}: {val}")

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 8, "Severity by category", ln=True)

    pdf.set_font("Helvetica", "", 10)
    for cat, info in cert["categories"].items():
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(usable_w, 6, f"{cat.replace('_', ' ')}: {info['score']} ({info['segments']} segments)")

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_x(pdf.l_margin)
    pdf.cell(usable_w, 8, "Verdict", ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(usable_w, 6, str(cert["verdict"]))

    pdf_bytes = bytes(pdf.output())
    return pdf_bytes, audit_json, verdict_txt


def maybe_sync_s3(
    enable_sync: bool,
    bucket: str,
    region: str,
    title_id: str,
    pdf_bytes: bytes,
    audit_json: str,
) -> str | None:
    if not enable_sync or boto3 is None:
        return None
    try:
        s3 = boto3.client("s3", region_name=region)
        prefix = f"certificates/{title_id}"
        s3.put_object(
            Bucket=bucket,
            Key=f"{prefix}/{title_id}_certificate.pdf",
            Body=pdf_bytes,
            ContentType="application/pdf",
        )
        s3.put_object(
            Bucket=bucket,
            Key=f"{prefix}/{title_id}_audit.json",
            Body=audit_json.encode("utf-8"),
            ContentType="application/json",
        )
        return f"Synced to s3://{bucket}/{prefix}/"
    except Exception as exc:
        return f"S3 sync skipped: {exc}"


# ---------------------------------------------------------------------------
# Bright High-Contrast OTT Styling, Visualizations & Certificate Controls
# ---------------------------------------------------------------------------
def apply_ott_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp, .stApp p, .stApp span, .stApp label, .stApp div,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stCaptionContainer"] {
            color: #f8fafc !important;
        }
        .stApp {
            background: radial-gradient(circle at top left, #281248 0%, #0b1020 48%, #070b14 100%) !important;
        }
        h1, h2, h3, .stSubheader {
            color: #fde047 !important;
            font-weight: 800 !important;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
            color: #7dd3fc !important;
            font-weight: 700 !important;
            font-size: 14px !important;
        }
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {
            color: #ffffff !important;
            font-weight: 800 !important;
        }
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {
            color: #fef08a !important;
            font-weight: 700 !important;
        }
        [data-testid="stExpander"] {
            background-color: #131c31 !important;
            border: 1px solid #38bdf8 !important;
            border-radius: 10px !important;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1b1236 0%, #10192e 55%, #0a1222 100%) !important;
            border-right: 2px solid #f472b6 !important;
        }
        section[data-testid="stSidebar"] *,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] .stMarkdown p {
            color: #f8fafc !important;
        }
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #fde047 !important;
            font-weight: 800 !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
        section[data-testid="stSidebar"] input {
            background-color: #1e2947 !important;
            border: 1px solid #38bdf8 !important;
            color: #ffffff !important;
        }
        section[data-testid="stSidebar"] button,
        .stButton > button {
            background: linear-gradient(90deg, #ff2e63 0%, #9333ea 55%, #06b6d4 100%) !important;
            color: #ffffff !important;
            border: none !important;
            font-weight: 800 !important;
            border-radius: 8px !important;
        }
        .stDownloadButton > button {
            background: linear-gradient(90deg, #0ea5e9 0%, #2563eb 100%) !important;
            color: #ffffff !important;
            border: none !important;
            font-weight: 800 !important;
            border-radius: 8px !important;
        }
        [data-testid="stAlert"],
        [data-testid="stAlert"] > div,
        [data-testid="stNotification"],
        div[role="alert"] {
            background-color: #1e1b4b !important;
            color: #ffffff !important;
            border: 1.5px solid #38bdf8 !important;
            border-radius: 10px !important;
        }
        [data-testid="stAlert"] *,
        [data-testid="stNotification"] *,
        div[role="alert"] * {
            color: #ffffff !important;
            opacity: 1 !important;
        }
        .video-panel {
            background-color: #111827 !important;
            border: 1.5px solid #38bdf8 !important;
            border-radius: 12px !important;
            padding: 16px 18px !important;
            margin-bottom: 14px !important;
        }
        .video-panel-title {
            color: #fde047 !important;
            font-size: 16px !important;
            font-weight: 800 !important;
            margin-bottom: 8px !important;
        }
        .ott-hero {
            background: linear-gradient(120deg, #e11d48 0%, #7c3aed 48%, #0284c7 100%);
            border-radius: 14px;
            padding: 20px 24px;
            margin-bottom: 16px;
            box-shadow: 0 12px 30px rgba(124, 58, 237, 0.35);
        }
        .ott-pill {
            display: inline-block;
            background: #090d16;
            color: #fde047 !important;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 0.9px;
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 8px;
        }
        .ott-hero h1 { margin: 0; font-size: 25px; font-weight: 800; color: #ffffff !important; }
        .ott-hero p { margin: 6px 0 0 0; font-size: 13px; color: #f8fafc !important; }
        .cert-card {
            background-color: #ffffff !important;
            color: #111827 !important;
            border: 2px solid #e2e8f0;
            border-radius: 10px;
            padding: 26px 32px;
            max-width: 720px;
            margin: 12px auto;
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.45);
        }
        .cert-card *, .cert-card td, .cert-card div, .cert-card span {
            color: #111827 !important;
        }
        .cert-heading { text-align: center; font-size: 20px; font-weight: 800; }
        .cert-sub { text-align: center; font-size: 12px; color: #4b5563 !important; margin-top: 2px; margin-bottom: 14px; }
        .cert-band {
            text-align: center; font-size: 30px; font-weight: 800; color: #ffffff !important;
            padding: 10px; border-radius: 6px; margin-bottom: 18px;
        }
        .cert-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 16px; }
        .cert-table td { padding: 5px 4px; vertical-align: top; }
        .cert-lbl { width: 38%; font-weight: 700; }
        .cert-sec { font-size: 14px; font-weight: 700; margin-top: 6px; margin-bottom: 8px; }
        .cert-cat-row {
            display: flex; justify-content: space-between; font-size: 13px;
            padding: 4px 12px;
        }
        .cert-verdict { margin-top: 14px; padding-top: 8px; font-size: 13px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_visualizations(cert: dict[str, Any]) -> None:
    col_tl, col_bar = st.columns([3, 2])

    with col_tl:
        st.markdown("**Redaction Timeline — Where & Why Scenes Were Blurred**")
        if cert["segments"]:
            fig_tl = go.Figure()
            for seg in cert["segments"]:
                cat = seg["category"]
                display_cat = cat.replace("_", " ")
                color = CATEGORY_COLORS.get(cat, "#ff4da6")
                hover = (
                    f"<b>{display_cat.title()}</b><br>"
                    f"Time: {seg['start']}s – {seg['end']}s ({seg['duration_sec']}s)<br>"
                    f"Action: {seg['action']}<br>"
                    f"Score: {seg['score']} | Conf: {seg['confidence']}<br>"
                    f"Reason: {seg['reason']}"
                )
                fig_tl.add_trace(
                    go.Bar(
                        x=[max(seg["duration_sec"], 0.4)],
                        y=[display_cat.title()],
                        base=[seg["start"]],
                        orientation="h",
                        marker=dict(color=color, line=dict(color="#ffffff", width=0.6)),
                        hovertemplate=hover + "<extra></extra>",
                        showlegend=False,
                    )
                )
            fig_tl.update_layout(
                barmode="overlay",
                height=300,
                margin=dict(l=10, r=10, t=10, b=30),
                paper_bgcolor="#111827",
                plot_bgcolor="#0f172a",
                font=dict(color="#ffffff", size=12),
                xaxis=dict(
                    title="Timeline (seconds)",
                    range=[0, max(cert["runtime_sec"], max(s["end"] for s in cert["segments"]) + 2)],
                    gridcolor="#1e293b",
                ),
                yaxis=dict(gridcolor="#1e293b"),
            )
            st.plotly_chart(fig_tl, use_container_width=True)
        else:
            st.info("No flagged segments loaded yet. Add a JSON cue file in `runs/<title>/` or enter Extra Manual Blur.")

    with col_bar:
        st.markdown("**Severity Score by Category**")
        rows = [
            {
                "Category": cat.replace("_", " ").title(),
                "Score": info["score"],
                "Segments": info["segments"],
                "Color": CATEGORY_COLORS.get(cat, "#38bdf8"),
            }
            for cat, info in cert["categories"].items()
        ]
        df_cat = pd.DataFrame(rows).sort_values("Score", ascending=True)
        fig_bar = px.bar(
            df_cat,
            x="Score",
            y="Category",
            orientation="h",
            text="Segments",
            color="Category",
            color_discrete_sequence=df_cat["Color"].tolist(),
        )
        fig_bar.update_traces(texttemplate="%{text} seg", textposition="outside")
        fig_bar.update_layout(
            showlegend=False,
            height=300,
            margin=dict(l=10, r=24, t=10, b=30),
            paper_bgcolor="#111827",
            plot_bgcolor="#0f172a",
            font=dict(color="#ffffff", size=12),
            xaxis=dict(title="Weighted Severity Score", gridcolor="#1e293b"),
            yaxis=dict(title="", gridcolor="#1e293b"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)


def render_certificate_and_exports(
    cert: dict[str, Any], pdf_bytes: bytes, audit_json: str, verdict_txt: str
) -> None:
    slug = cert["title_id"]
    if "show_cert_preview" not in st.session_state:
        st.session_state["show_cert_preview"] = True

    c_view, c_pdf, c_json, c_txt = st.columns(4)
    with c_view:
        if st.button("View Certificate", use_container_width=True):
            st.session_state["show_cert_preview"] = not st.session_state["show_cert_preview"]
    with c_pdf:
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name=f"{slug}_certificate.pdf",
            mime="application/pdf",
            use_container_width=True,
            type="primary",
        )
    with c_json:
        st.download_button(
            "Audit record (JSON)",
            data=audit_json,
            file_name=f"{slug}_audit.json",
            mime="application/json",
            use_container_width=True,
        )
    with c_txt:
        st.download_button(
            "Verdict (TXT)",
            data=verdict_txt,
            file_name=f"{slug}_verdict.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.caption(
        "Use View Certificate to toggle the preview card, or Download PDF to save the certificate immediately. "
        "The SHA-256 decision digest reproduces for identical edits and changes if any frame or segment changes."
    )

    if not st.session_state["show_cert_preview"]:
        return

    band_bg = {"U": "#16a34a", "UA": "#d97706", "A": "#ef4444"}.get(cert["band"], "#ef4444")
    cat_html = "".join(
        f"<div class='cert-cat-row'>"
        f"<span>{cat.replace('_', ' ')}</span>"
        f"<span><strong>{info['score']}</strong>&nbsp;&nbsp;({info['segments']} segments)</span>"
        f"</div>"
        for cat, info in cert["categories"].items()
    )

    st.markdown(
        f"""
        <div class="cert-card">
          <div class="cert-heading">CERTIFICATE OF SCREENING</div>
          <div class="cert-sub">AI Auto-Censor Screening Board</div>
          <div class="cert-band" style="background-color: {band_bg};">{cert['band']}</div>
          <table class="cert-table">
            <tr><td class="cert-lbl">Title</td><td class="cert-val">{cert['title']}</td></tr>
            <tr><td class="cert-lbl">Title ID</td><td class="cert-val">{cert['title_id']}</td></tr>
            <tr><td class="cert-lbl">Screening mode</td><td class="cert-val">{cert['redaction_mode']}</td></tr>
            <tr><td class="cert-lbl">Runtime screened</td><td class="cert-val">{cert['runtime_sec']} s</td></tr>
            <tr><td class="cert-lbl">Issued</td><td class="cert-val">{cert['issued_at']}</td></tr>
            <tr><td class="cert-lbl">Segments actioned</td><td class="cert-val">{cert['segments_actioned']}</td></tr>
            <tr><td class="cert-lbl">Aggregate severity</td><td class="cert-val">{cert['aggregate_severity']} points ({cert['rate_per_hour']} per hour)</td></tr>
            <tr><td class="cert-lbl">Hard gate</td><td class="cert-val">{cert['hard_gate']}</td></tr>
            <tr><td class="cert-lbl">Decision digest</td><td class="cert-val" style="font-family: monospace;">{cert['decision_digest']}</td></tr>
          </table>
          <div class="cert-sec">Severity by category</div>
          <div>{cat_html}</div>
          <div class="cert-verdict"><div class="cert-sec">Verdict</div>{cert['verdict']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Editor View (Blurred Video) · Page 2: Kids-Safe Viewer (Blurred Video)
# ---------------------------------------------------------------------------
def page_editor() -> None:
    st.markdown(
        """
        <div class="ott-hero">
          <div class="ott-pill">CENSORFLIX OTT · PAGE 1: EDITOR STUDIO</div>
          <h1>AUTO-CENSOR &amp; COMPLIANCE BOARD</h1>
          <p>Blurred Video Screening · Blur Timeline Visualizations · View Certificate &amp; Instant PDF Download</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Screening job")
        sync_s3 = st.checkbox(
            "Include S3 titles & sync",
            value=st.session_state.get("shared_s3", False),
            key="shared_s3",
        )
        bucket = st.text_input("S3 Bucket", value=DEFAULT_BUCKET)
        region = st.text_input("S3 Region", value=DEFAULT_REGION)

        titles = discover_real_titles(
            runs_dir=Path("runs"),
            sync_s3=sync_s3,
            bucket=bucket,
            region=region,
        )
        if not titles:
            st.warning("No real movie folders found in runs/ or S3 yet.")
            return

        default_idx = titles.index(st.session_state["shared_title"]) if st.session_state.get("shared_title") in titles else 0
        selected_title = st.selectbox("Title", titles, index=default_idx, key="editor_title_select")
        st.session_state["shared_title"] = selected_title

        target_band = st.select_slider(
            "Target certificate for cut list",
            options=["U", "UA", "A"],
            value=st.session_state.get("shared_target_band", "UA"),
            key="shared_target_band",
        )
        kids_safe_blur = st.toggle(
            "Kids-Safe Blur Active",
            value=st.session_state.get("shared_kids_safe", True),
            key="shared_kids_safe",
        )
        manual_cat = st.selectbox(
            "Manual Blur Category",
            options=["nudity", "gore", "strong_abuse", "violence", "smoking_drugs", "mild_language"],
            index=0,
        )
        enable_llm = st.checkbox("Use LLM Context Verifier (flagged only)", value=False)
        llm_model = st.selectbox("Verifier Model", options=["gpt-4o-mini", "gpt-4o"], index=0)
        demo_pace = st.slider("Demo pace (s per stage)", min_value=0.1, max_value=2.0, value=0.45, step=0.05)
        max_render_sec = st.number_input("Max Render Seconds (0 = Full)", min_value=0, value=0, step=5)
        manual_raw = st.text_input("Extra Manual Blur (start-end sec)", value="")
        run_clicked = st.button("Run screening", type="primary", use_container_width=True, disabled=False)

        st.divider()
        st.subheader("CATEGORY WEIGHTS")
        weights: dict[str, float] = {}
        for cat, default_w in DEFAULT_WEIGHTS.items():
            weights[cat] = float(
                st.number_input(
                    cat.replace("_", " "),
                    min_value=0.0,
                    max_value=20.0,
                    value=float(default_w),
                    step=0.5,
                    key=f"w_{cat}",
                )
            )

        st.divider()
        st.subheader("CERTIFICATE BANDS")
        st.caption("severity / hour")
        u_max = float(st.number_input("U (<)", min_value=0.0, value=DEFAULT_BANDS["U_max_rate"], step=10.0))
        ua_max = float(st.number_input("UA (<)", min_value=u_max, value=DEFAULT_BANDS["UA_max_rate"], step=50.0))
        st.caption(f"A: >= {ua_max}")

    titles = discover_real_titles(
        runs_dir=Path("runs"),
        sync_s3=st.session_state.get("shared_s3", False),
        bucket=bucket,
        region=region,
    )
    if not titles:
        st.info("Place your real movie folders under `runs/<title_name>/` or enable S3 title discovery.")
        return

    active_title = st.session_state.get("shared_title", titles[0])
    if active_title not in titles:
        active_title = titles[0]

    runtime_sec, base_segments, blurred_video, notes = load_real_title_data(active_title)
    effective_runtime = min(runtime_sec, float(max_render_sec)) if max_render_sec > 0 else runtime_sec
    combined_segments = base_segments + parse_manual_intervals(manual_raw, default_category=manual_cat)

    pending_signature = json.dumps(
        {
            "title": active_title,
            "kids_safe_blur": kids_safe_blur,
            "manual_raw": manual_raw.strip(),
            "manual_cat": manual_cat,
            "target_band": target_band,
            "max_render_sec": max_render_sec,
            "weights": weights,
            "u_max": u_max,
            "ua_max": ua_max,
            "enable_llm": enable_llm,
            "llm_model": llm_model,
        },
        sort_keys=True,
    )

    committed_key = f"committed_screening_{active_title}"
    if run_clicked or committed_key not in st.session_state:
        agent_summary_computed = run_multi_agent_pipeline(
            combined_segments,
            enable_llm_verifier=enable_llm,
            model_name=llm_model,
        )
        cert_computed = compute_certificate(
            title=active_title,
            title_id=active_title,
            runtime_sec=effective_runtime,
            segments=combined_segments,
            weights=weights,
            bands={"U_max_rate": u_max, "UA_max_rate": ua_max},
            target_band=target_band,
            kids_safe_blur=kids_safe_blur,
        )
        st.session_state[committed_key] = {
            "signature": pending_signature,
            "cert": cert_computed,
            "agent_summary": agent_summary_computed,
            "ran_at": datetime.now().strftime("%H:%M:%S"),
        }
        if run_clicked:
            st.toast(f"Screening updated for {active_title} (manual edits applied).")

    committed = st.session_state[committed_key]
    cert = committed["cert"]
    agent_summary = committed["agent_summary"]

    pdf_bytes, audit_json, verdict_txt = build_exports(cert, agent_summary)

    s3_status = maybe_sync_s3(
        st.session_state.get("shared_s3", False),
        bucket,
        region,
        cert["title_id"],
        pdf_bytes,
        audit_json,
    )
    if s3_status:
        st.info(s3_status)

    if committed["signature"] != pending_signature:
        st.warning(
            "Manual edits or weights changed — click **Run screening** in the sidebar to recalculate the cut list, timeline, and PDF digest."
        )
    else:
        st.caption(f"Last screened at {committed['ran_at']} · Data source: {notes} · Pace: {demo_pace}s")

    st.markdown("<div class='video-panel'><div class='video-panel-title'>Screened / Blurred Video</div>", unsafe_allow_html=True)
    if blurred_video and blurred_video.exists():
        st.video(str(blurred_video))
        st.caption(f"File: {blurred_video}")
    else:
        st.info(f"No blurred MP4 found in runs/{active_title}/.")
    st.markdown("</div>", unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Band", cert["band"])
    k2.metric("Segments Actioned", cert["segments_actioned"])
    k3.metric("Audio / Vision Hits", f"{agent_summary['audio_count']} / {agent_summary['vision_count']}")
    k4.metric("Rate / Hour", cert["rate_per_hour"])

    with st.expander("LangChain Agent & LLM Verifier Audit", expanded=False):
        st.json(agent_summary)

    render_visualizations(cert)

    if cert["cut_list"]:
        with st.expander("Timestamped Cut List & Blur Reasons", expanded=True):
            st.dataframe(cert["cut_list"], use_container_width=True)

    render_certificate_and_exports(cert, pdf_bytes, audit_json, verdict_txt)


def page_kids_viewer() -> None:
    st.markdown(
        """
        <div class="ott-hero">
          <div class="ott-pill">CENSORFLIX OTT · PAGE 2: KIDS-SAFE VIEWER</div>
          <h1>KIDS-SAFE STREAMING PLAYER</h1>
          <p>Blurred Video Playback · Interactive Redaction Timeline · Why Scenes Were Blurred</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    titles = discover_real_titles(
        runs_dir=Path("runs"),
        sync_s3=st.session_state.get("shared_s3", False),
        bucket=DEFAULT_BUCKET,
        region=DEFAULT_REGION,
    )
    if not titles:
        st.info("No real movie folders found in `runs/` yet.")
        return

    with st.sidebar:
        st.header("Kids Viewer Controls")
        default_idx = titles.index(st.session_state["shared_title"]) if st.session_state.get("shared_title") in titles else 0
        selected_title = st.selectbox("Select Title", titles, index=default_idx, key="viewer_title_select")
        st.session_state["shared_title"] = selected_title
        kids_safe_blur = st.toggle(
            "Kids-Safe Blur Active",
            value=st.session_state.get("shared_kids_safe", True),
            key="shared_kids_safe",
        )

    runtime_sec, base_segments, blurred_video, notes = load_real_title_data(selected_title)
    cert = compute_certificate(
        title=selected_title,
        title_id=selected_title,
        runtime_sec=runtime_sec,
        segments=base_segments,
        weights=DEFAULT_WEIGHTS,
        bands=DEFAULT_BANDS,
        target_band=st.session_state.get("shared_target_band", "UA"),
        kids_safe_blur=kids_safe_blur,
    )

    st.caption(f"Data source: {notes} · Mode: {cert['redaction_mode']} · Band: {cert['band']}")

    st.markdown("<div class='video-panel'><div class='video-panel-title'>Kids-Safe Blurred Video</div>", unsafe_allow_html=True)
    if blurred_video and blurred_video.exists():
        st.video(str(blurred_video))
        st.caption(f"File: {blurred_video}")
    else:
        st.warning(f"No blurred MP4 found in runs/{selected_title}/.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    render_visualizations(cert)

    st.subheader("Timestamps & Reasons Blurred")
    if cert["cut_list"]:
        st.dataframe(cert["cut_list"], use_container_width=True)
    else:
        st.write("No flagged intervals recorded for this title.")


def main() -> None:
    st.set_page_config(page_title="CENSORFLIX · OTT Auto-Censor & Kids Viewer", layout="wide")
    apply_ott_styles()

    nav = st.navigation(
        [
            st.Page(page_editor, title="Auto-Censor Editor", default=True),
            st.Page(page_kids_viewer, title="Kids-Safe Viewer"),
        ]
    )
    nav.run()


if __name__ == "__main__":
    main()