# ==============================================================================
# SUBTITLE: CENSORFLIX Complete Dashboard & Full-Length Kids-Safe Studio
# Purpose: Full standalone censor.py using imageio_ffmpeg.read_frames for full
#          video duration rendering, 16-pixel macro-block alignment, optional
#          manual start-end blur range, wider/stacked video layout, stereo AAC
#          audio muxing, and fast ultrafast H.264 encoding.
# ==============================================================================
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio
import imageio_ffmpeg
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

load_dotenv(override=True)

st.set_page_config(page_title="CENSORFLIX · Screening & Kids-Safe Studio", page_icon="🎬", layout="wide")

RUNS_DIR = Path("runs")
VIDEOS_DIR = Path("sample_videos")
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #1b1738 0%, #0b0f1d 48%, #070911 100%);
        color: #ffffff;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #131936 0%, #0b0f22 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.25);
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] div {
        color: #f8fafc;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #1d284d !important;
        border: 1.5px solid #38bdf8 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] span,
    [data-testid="stSidebar"] [data-baseweb="select"] div {
        color: #fde047 !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
        color: #f8fafc !important;
    }
    h1, h2, h3, label, .stMarkdown, p, span {
        color: #f8fafc;
    }
    .hero-banner {
        background: linear-gradient(120deg, rgba(239,68,68,0.28), rgba(56,189,248,0.25), rgba(16,185,129,0.24));
        border: 1px solid rgba(255,255,255,0.18);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .brand-title {
        font-size: 1.8rem;
        font-weight: 900;
        letter-spacing: 0.06em;
        background: linear-gradient(90deg, #ff595e, #ffca3a, #8ac926, #1982c4, #6a4c93);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .movie-card {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 8px;
    }
    .player-stage {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 14px;
    }
    .badge-u { background: #10b981; color: #052e16; font-weight: 800; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; }
    .badge-ua { background: #fbbf24; color: #291800; font-weight: 800; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; }
    .badge-a { background: #fb7185; color: #2a0410; font-weight: 800; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; }
    [data-testid="stMetricValue"] { color: #38bdf8 !important; font-weight: 800 !important; }
    [data-testid="stMetricLabel"] { color: #e2e8f0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def badge_html(rating: str) -> str:
    r = (rating or "U").upper()
    if r == "A":
        return '<span class="badge-a">A · ADULT</span>'
    if r == "UA":
        return '<span class="badge-ua">UA · PARENTAL</span>'
    return '<span class="badge-u">U · UNIVERSAL</span>'


def render_h264_blurred_video_fast(
    src_video: str,
    out_mp4: Path,
    intervals: list[tuple[float, float]],
    blur_strength: int = 45,
    max_width: int | None = 480,
    max_seconds: float = 0.0,
    force_rerender: bool = False,
) -> tuple[bool, str]:
    if out_mp4.exists() and out_mp4.stat().st_size > 0 and not force_rerender:
        return True, f"Loaded existing {out_mp4.name} (check 'Force Re-render' to rebuild)."

    if not Path(src_video).exists():
        return False, f"Source video not found: {src_video}"

    ksize = blur_strength if blur_strength % 2 == 1 else blur_strength + 1
    ksize = max(15, min(ksize, 55))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_video = Path(tempfile.gettempdir()) / f"tmp_blur_{out_mp4.name}"

    reader = imageio_ffmpeg.read_frames(src_video)
    meta = next(reader)
    fps = meta.get("fps") or 25.0
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 25.0

    max_frames = int(max_seconds * fps) if max_seconds and max_seconds > 0 else None
    written = 0

    try:
        with imageio.get_writer(
            str(tmp_video),
            fps=float(fps),
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=16,
            ffmpeg_params=["-preset", "ultrafast", "-crf", "26"],
        ) as writer:
            for frame_idx, raw_bytes in enumerate(reader):
                if max_frames is not None and frame_idx >= max_frames:
                    break

                src_w, src_h = meta["size"]
                frame = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((src_h, src_w, 3))

                # Align dimensions to multiples of 16 to match libx264 macro_block_size=16
                if max_width and frame.shape[1] > max_width:
                    scale = max_width / float(frame.shape[1])
                    new_w = max(16, (max_width // 16) * 16)
                    new_h = max(16, (int(round(frame.shape[0] * scale)) // 16) * 16)
                    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    h, w = frame.shape[:2]
                    aligned_w = max(16, (w // 16) * 16)
                    aligned_h = max(16, (h // 16) * 16)
                    if (aligned_w, aligned_h) != (w, h):
                        frame = cv2.resize(frame, (aligned_w, aligned_h), interpolation=cv2.INTER_AREA)

                t_now = frame_idx / fps
                is_flagged = any((s - 0.75) <= t_now <= (e + 0.75) for s, e in intervals)
                if is_flagged:
                    frame = cv2.GaussianBlur(frame, (ksize, ksize), 0)

                writer.append_data(frame)
                written += 1
    except Exception as exc:
        return False, str(exc)

    if written == 0 or not tmp_video.exists():
        return False, "No frames were written."

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mux_cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(tmp_video),
        "-i",
        src_video,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-b:a",
        "128k",
    ]
    if max_seconds and max_seconds > 0:
        mux_cmd.extend(["-t", str(max_seconds)])
    mux_cmd.append(str(out_mp4))

    res = subprocess.run(mux_cmd, capture_output=True, text=True)
    if tmp_video.exists():
        tmp_video.unlink(missing_ok=True)

    if res.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        return False, f"FFmpeg muxing failed: {res.stderr[-200:]}"

    return True, f"Saved {out_mp4.name} ({written} frames with stereo AAC audio)."


@st.cache_data(ttl=15)
def load_movies() -> list[dict]:
    items = []
    if not RUNS_DIR.exists():
        return items
    video_files = [
        p for p in VIDEOS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ] if VIDEOS_DIR.exists() else []

    for movie_dir in sorted(RUNS_DIR.iterdir()):
        if not movie_dir.is_dir():
            continue
        movie_id = movie_dir.name
        manifest_path = movie_dir / "playback_manifest.json"
        cert_path = movie_dir / f"{movie_id}_certificate.json"
        blurred_path = movie_dir / "kids_safe_blurred_h264.mp4"

        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        if isinstance(manifest, list):
            manifest = {"movie_id": movie_id, "cues": manifest}
        cert = json.loads(cert_path.read_text(encoding="utf-8")) if cert_path.exists() else {}

        cues = manifest.get("cues") if isinstance(manifest.get("cues"), list) else []
        cuts = manifest.get("cut_list") if isinstance(manifest.get("cut_list"), list) else []
        rating = manifest.get("rating") or cert.get("certificate") or "U"
        severity = float(manifest.get("severity_score", cert.get("severity_score", 0.0)) or 0.0)

        key = norm_key(movie_id)
        matched_video = next(
            (p for p in video_files if key in norm_key(p.stem) or norm_key(p.stem) in key),
            None,
        )

        rows = []
        intervals = []
        for idx, c in enumerate(cues):
            if not isinstance(c, dict):
                continue
            s = float(c.get("start", 0.0) or 0.0)
            e = float(c.get("end", s + 2.0) or (s + 2.0))
            if e <= s:
                e = s + 2.0
            intervals.append((s, e))
            cat = str(c.get("category") or c.get("label") or "other").lower()
            conf = float(c.get("confidence", 0.7) or 0.7)
            rows.append({
                "segment": f"{movie_id}_seg_{idx + 1:02d}",
                "start": round(s, 2),
                "end": round(e, 2),
                "dur (s)": round(max(0.1, e - s), 2),
                "category": cat,
                "severity": round(conf * 10.0, 2),
                "action": c.get("action", "blur"),
                "why": f"{c.get('source', 'pipeline')} ({c.get('label', cat)}, conf={conf:.2f})",
            })

        items.append({
            "movie_id": movie_id,
            "movie_dir": movie_dir,
            "rating": rating,
            "severity_score": severity,
            "cue_count": len(cues),
            "cut_count": len(cuts),
            "cues": cues,
            "cut_list": cuts,
            "intervals": intervals,
            "segments_df": pd.DataFrame(rows),
            "cert": cert,
            "video_path": str(matched_video) if matched_video else None,
            "blurred_video_path": str(blurred_path) if blurred_path.exists() else None,
        })
    return items


def load_rds_certs() -> pd.DataFrame:
    host = os.getenv("MYSQL_HOST")
    user = os.getenv("MYSQL_USER")
    password = os.getenv("MYSQL_PASSWORD")
    db = os.getenv("MYSQL_DB", "censor_pipeline")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    if not (host and user and password):
        return pd.DataFrame()
    try:
        import pymysql
        conn = pymysql.connect(
            host=host, port=port, user=user, password=password, database=db, connect_timeout=5
        )
        try:
            return pd.read_sql(
                "SELECT certificate_id, movie_id, rating, severity_score, s3_uri, status, recorded_at FROM certificates ORDER BY movie_id",
                conn,
            )
        finally:
            conn.close()
    except Exception:
        return pd.DataFrame()


movies = load_movies()
if not movies:
    st.warning("No movie folders found under `runs/`.")
    st.stop()

movie_names = [m["movie_id"] for m in movies]
if "active_movie" not in st.session_state:
    st.session_state["active_movie"] = "spiderman" if "spiderman" in movie_names else movie_names[0]

with st.sidebar:
    st.markdown("## 🎛️ Screening Controls")
    selected_id = st.selectbox(
        "Active Title",
        options=movie_names,
        index=movie_names.index(st.session_state["active_movie"]),
    )
    st.session_state["active_movie"] = selected_id
    target_band = st.select_slider("Target Certificate Band", options=["U", "UA", "A"], value="UA")
    kids_mode = st.toggle("🛡️ Kids-Safe Blur Active", value=True)
    safety_action = st.selectbox("Safety Action", ["BLUR", "MUTE", "SKIP"])
    st.markdown("---")
    st.markdown("### 📊 Rating Thresholds")
    st.markdown("🟢 **U**: `0.0` (Universal)")
    st.markdown("🟡 **UA**: `< 5.0` (Parental Guidance)")
    st.markdown("🔴 **A**: `>= 5.0` (Adults Only)")

current = next(m for m in movies if m["movie_id"] == st.session_state["active_movie"])
seg_df = current["segments_df"]

st.markdown(
    """
    <div class="hero-banner">
        <span class="brand-title">CENSORFLIX STUDIO</span>
        <div style="color:#f8fafc; margin-top:4px; font-size:1rem;">
            Multi-Modal Censor Analytics · Kids-Safe Blurred Video Screening · AWS S3 &amp; RDS Certificates
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### 🍿 Screened Catalogue (Click Any Title to Load)")
shelf_cols = st.columns(min(4, len(movies)))
for idx, m in enumerate(movies[:4]):
    with shelf_cols[idx]:
        st.markdown(
            f"""
            <div class="movie-card">
                <div style="font-weight:800; font-size:1rem; color:#fde047; margin-bottom:6px;">{m['movie_id']}</div>
                <div style="margin-bottom:8px;">{badge_html(m['rating'])}</div>
                <div style="color:#f1f5f9; font-size:0.85rem;">
                    Cues: <b>{m['cue_count']}</b> · Severity: <b>{m['severity_score']:.2f}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(f"▶ Load {m['movie_id']}", key=f"shelf_btn_{m['movie_id']}", use_container_width=True):
            st.session_state["active_movie"] = m["movie_id"]
            st.rerun()

current = next(m for m in movies if m["movie_id"] == st.session_state["active_movie"])
seg_df = current["segments_df"]

st.markdown("---")
mode_tab = st.radio(
    "Select Studio View",
    ["🛡️ Kids-Safe Video Player", "📊 Analytics & Cut Lists", "☁️ AWS Certificates"],
    horizontal=True,
)

if mode_tab == "🛡️ Kids-Safe Video Player":
    st.markdown(f"### 🎬 {current['movie_id']} · Rating `{current['rating']}` · Cues: `{current['cue_count']}`")
    vid_col, ctrl_col = st.columns([3.2, 1], gap="large")

    start_sec = 0.0
    chosen_row = None
    vpath = current["video_path"]
    blurred_out = current["movie_dir"] / "kids_safe_blurred_h264.mp4"

    with ctrl_col:
        st.markdown("#### 🛡️ Kids-Safe Blur Controls")
        player_layout = st.radio("Player Layout", ["Side-by-Side", "Stacked Large"], index=0)
        kids_local = st.toggle("Enforce Kids-Safe Blur", value=kids_mode, key="player_kids_toggle")
        action_local = st.selectbox("Action Mode", ["BLUR", "MUTE", "SKIP"], index=["BLUR", "MUTE", "SKIP"].index(safety_action))
        blur_power = st.slider("Blur Intensity", min_value=15, max_value=85, value=45, step=2)
        speed_preset = st.selectbox("Render Speed / Width", ["480p (Fastest)", "720p (Fast)", "Original"])
        preview_cap_sec = st.slider("Max Render Seconds (0 = Full)", min_value=0, max_value=180, value=0, step=15)
        manual_blur = st.text_input(
            "Extra Manual Blur (start-end sec)",
            value="",
            help="Optional: enter start-end in seconds (e.g. 12-16) to force blur on a specific scene.",
        )
        force_rebuild = st.checkbox("Force Re-render", value=False)

        width_map = {"480p (Fastest)": 480, "720p (Fast)": 720, "Original": None}

        if vpath and Path(vpath).exists():
            if st.button("🎬 Generate Blurred Kids-Safe Video", use_container_width=True):
                intervals_to_blur = list(current["intervals"])
                bad_manual_format = False
                if manual_blur.strip():
                    if "-" in manual_blur:
                        try:
                            ms_str, me_str = manual_blur.strip().split("-", 1)
                            ms_val, me_val = float(ms_str.strip()), float(me_str.strip())
                            if me_val > ms_val:
                                intervals_to_blur.append((ms_val, me_val))
                            else:
                                bad_manual_format = True
                        except ValueError:
                            bad_manual_format = True
                    else:
                        bad_manual_format = True

                if bad_manual_format:
                    st.warning("Enter Extra Manual Blur as `start-end` in seconds (for example `12-16`).")
                else:
                    with st.spinner("Encoding browser-playable H.264 blurred Kids-Safe video with audio..."):
                        ok_blur, msg = render_h264_blurred_video_fast(
                            vpath,
                            blurred_out,
                            intervals_to_blur,
                            blur_strength=blur_power,
                            max_width=width_map[speed_preset],
                            max_seconds=float(preview_cap_sec),
                            force_rerender=force_rebuild,
                        )
                    st.cache_data.clear()
                    if ok_blur:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

        if not seg_df.empty:
            cue_options = [
                f"{i + 1}. {r['start']}s -> {r['end']}s | {r['category']} (sev {r['severity']})"
                for i, (_, r) in enumerate(seg_df.iterrows())
            ]
            pick = st.selectbox("Jump to Flagged Cue", options=["Start (0.0s)"] + cue_options)
            if pick != "Start (0.0s)":
                idx = int(pick.split(".")[0]) - 1
                chosen_row = seg_df.iloc[idx]
                start_sec = float(chosen_row["end"]) if (kids_local and action_local == "SKIP") else float(chosen_row["start"])

        st.markdown("#### 📋 Enforcement Log")
        if not seg_df.empty and kids_local:
            for _, r in seg_df.head(8).iterrows():
                st.markdown(f"- `{r['start']}s` -> **{action_local}** `{r['category']}` (`{r['dur (s)']}s`)")
        else:
            st.caption("Kids-Safe Blur is OFF — standard playback.")

    with vid_col:
        if vpath and Path(vpath).exists():
            st.markdown('<div class="player-stage">', unsafe_allow_html=True)
            has_blurred = blurred_out.exists() and blurred_out.stat().st_size > 0

            def _render_original():
                st.markdown("#### 🎞️ Original Source Video")
                st.caption(f"`{Path(vpath).name}`")
                st.video(vpath, format="video/mp4", start_time=int(start_sec), muted=(kids_local and action_local == "MUTE"))

            def _render_blurred():
                st.markdown("#### 🛡️ Blurred Kids-Safe Video")
                if has_blurred:
                    st.caption(f"`{blurred_out.name}` (Kids-Safe blurred version)")
                    st.video(
                        str(blurred_out),
                        format="video/mp4",
                        start_time=int(start_sec),
                        muted=(kids_local and action_local == "MUTE"),
                    )
                else:
                    st.markdown(
                        """
                        <div style="background:#18223f; border:1px dashed #38bdf8; border-radius:10px; padding:24px; color:#f8fafc;">
                            Blurred video not generated yet — click <b>Generate Blurred Kids-Safe Video</b> on the right.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            if player_layout == "Stacked Large":
                _render_original()
                st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
                _render_blurred()
            else:
                p_left, p_right = st.columns(2, gap="large")
                with p_left:
                    _render_original()
                with p_right:
                    _render_blurred()

            st.markdown("</div>", unsafe_allow_html=True)

            preview_sec = float(chosen_row["start"]) if chosen_row is not None else float(start_sec)
            if kids_local and action_local == "BLUR" and (chosen_row is not None or st.button("🖼️ Show Blurred Frame Snapshot")):
                cap = cv2.VideoCapture(vpath)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(preview_sec * fps)))
                ok_snap, snap_frame = cap.read()
                cap.release()
                if ok_snap and snap_frame is not None:
                    k_snap = blur_power if blur_power % 2 == 1 else blur_power + 1
                    blurred_snap = cv2.GaussianBlur(snap_frame, (max(15, k_snap), max(15, k_snap)), 0)
                    st.image(
                        Image.fromarray(cv2.cvtColor(blurred_snap, cv2.COLOR_BGR2RGB)),
                        caption=f"Blurred Frame at {preview_sec:.1f}s",
                        use_container_width=True,
                    )
        else:
            st.info("No matching video file found in `sample_videos/` for this title.")

elif mode_tab == "📊 Analytics & Cut Lists":
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RATING BAND", current["rating"])
    k2.metric("SEVERITY SCORE", f"{current['severity_score']:.2f} / 10")
    k3.metric("DETECTED CUES", current["cue_count"])
    k4.metric("CUT SEGMENTS", current["cut_count"])

    all_summary = pd.DataFrame([
        {
            "movie_id": m["movie_id"],
            "rating": m["rating"],
            "severity_score": m["severity_score"],
            "cue_count": m["cue_count"],
        }
        for m in movies
    ])

    c_left, c_right = st.columns(2)
    with c_left:
        fig_bar = px.bar(
            all_summary,
            x="movie_id",
            y="severity_score",
            color="rating",
            text="severity_score",
            title="Severity Score Across Screened Titles",
            color_discrete_map={"U": "#10b981", "UA": "#fbbf24", "A": "#fb7185"},
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(
            paper_bgcolor="#11162a",
            plot_bgcolor="#171e38",
            font=dict(color="#ffffff"),
            title=dict(font=dict(color="#ffffff")),
            xaxis=dict(color="#e2e8f0"),
            yaxis=dict(color="#e2e8f0"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        if not seg_df.empty:
            cat_counts = seg_df["category"].value_counts().reset_index()
            cat_counts.columns = ["category", "count"]
            fig_pie = px.pie(
                cat_counts,
                names="category",
                values="count",
                hole=0.45,
                title=f"Cue Category Mix — {current['movie_id']}",
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            fig_pie.update_layout(
                paper_bgcolor="#11162a",
                plot_bgcolor="#171e38",
                font=dict(color="#ffffff"),
                title=dict(font=dict(color="#ffffff")),
                legend=dict(font=dict(color="#ffffff")),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No flagged cue categories for this title.")

    if not seg_df.empty:
        tl_df = seg_df.assign(
            start_dt=pd.to_datetime(seg_df["start"], unit="s"),
            end_dt=pd.to_datetime(seg_df["end"], unit="s"),
        )
        fig_tl = px.timeline(
            tl_df,
            x_start="start_dt",
            x_end="end_dt",
            y="category",
            color="category",
            title=f"Flagged Scene Timeline — {current['movie_id']}",
            color_discrete_sequence=px.colors.qualitative.Vivid,
        )
        fig_tl.update_layout(
            paper_bgcolor="#11162a",
            plot_bgcolor="#171e38",
            font=dict(color="#ffffff"),
            title=dict(font=dict(color="#ffffff")),
            xaxis=dict(title="Elapsed Time (MM:SS)", tickformat="%M:%S", color="#e2e8f0"),
            yaxis=dict(title="Category", color="#e2e8f0"),
            legend=dict(font=dict(color="#ffffff")),
        )
        st.plotly_chart(fig_tl, use_container_width=True)

        st.markdown("### ✂️ Actionable Cut List")
        sorted_cuts = seg_df.sort_values("severity", ascending=False)
        st.dataframe(sorted_cuts, use_container_width=True)
        st.download_button(
            "⬇️ Download Cut List (CSV)",
            data=sorted_cuts.to_csv(index=False).encode("utf-8"),
            file_name=f"{current['movie_id']}_{target_band}_cut_list.csv",
            mime="text/csv",
        )
    else:
        st.success("Universal (`U`) — no flagged cut intervals needed.")

elif mode_tab == "☁️ AWS Certificates":
    st.markdown("### ☁️ AWS RDS Certificates (`censor_pipeline.certificates`)")
    rds_df = load_rds_certs()
    if not rds_df.empty:
        st.success("Connected to AWS RDS MySQL.")
        st.dataframe(rds_df, use_container_width=True)
    else:
        st.info("Displaying local certificate JSON records.")
        cert_rows = [m["cert"] for m in movies if m["cert"]]
        if cert_rows:
            st.dataframe(pd.DataFrame(cert_rows), use_container_width=True)


        