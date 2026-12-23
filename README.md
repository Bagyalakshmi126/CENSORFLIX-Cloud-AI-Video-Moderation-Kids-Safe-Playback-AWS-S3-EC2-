# CENSORFLIX — Cloud-Deployed Multimodal AI Auto-Censor Screening & Kids-Safe Playback Pipeline (AWS S3 & EC2)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b)
![AWS EC2](https://img.shields.io/badge/AWS-EC2-ff9900)
![AWS S3](https://img.shields.io/badge/AWS-S3-569a31)
![AWS RDS](https://img.shields.io/badge/AWS-RDS-527fff)
![Whisper](https://img.shields.io/badge/Audio-Whisper-0f766e)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%7C%20CLIP%20%7C%20NudeNet-334155)
![FFmpeg](https://img.shields.io/badge/Video-FFmpeg-007808)

An end-to-end multimodal video screening and child-safe streaming application built with **Python**, **PyTorch**, **Streamlit**, and **AWS**. CENSORFLIX analyzes films across audio and visual modalities to flag sensitive segments, generate structured moderation manifests, play blurred/muted Kids-Safe streams, and export certification summaries.

<img width="1366" height="572" alt="kidsafe" src="https://github.com/user-attachments/assets/4dbd576c-032f-44d0-a19c-53ea4543ed24" />

<img width="1342" height="612" alt="certificate" src="https://github.com/user-attachments/assets/5afbd764-d888-4aa0-8148-d006d195272b" />

<img width="1360" height="583" alt="score" src="https://github.com/user-attachments/assets/db650359-178e-4c50-a93c-fffbd2c62bfb" />




## Pre-Trained & AI Models Used

Rather than training a single model from scratch, CENSORFLIX combines specialized pre-trained models across speech, vision, and semantic understanding:

| Model / Component | Type | Role in CENSORFLIX | How It Helps |
| :--- | :--- | :--- | :--- |
| **OpenAI Whisper** | Pre-trained ASR | Word-level / timestamped transcription of 16 kHz mono WAV audio | Converts dialogue into text so profanity/toxicity checks can map exact mute windows |
| **Toxicity / Profanity NLP Layer** | Text policy scoring | Evaluates Whisper transcripts for offensive or age-restricted speech | Produces audio severity flags and mute intervals for `cut_list.json` |
| **CLIP** | Vision-language model | Zero-shot image-to-text similarity scoring on sampled frames | Flags semantic/scene risks (action, weapons, suggestive context) without custom retraining |
| **NudeNet** | Explicit/NSFW detector | Detects explicit/NSFW regions and confidence scores in frames | Reduces false positives from broad text prompts and guides blur/cut decisions |
| **YOLOv8 (`yolov8n.pt`)** | Object detector | Object/entity detection in vision runs and experiments | Adds object/context signals alongside scene and explicit-content checks |

---

## Architecture & Core Pipeline

1. **Ingest & Register (`boto3`, `pymysql`):** Upload/reference raw video files in AWS S3 (`ap-south-1`) and upsert movie metadata (`movie_id`, title, language, duration, S3 bucket/key, status) in MySQL / AWS RDS.
2. **Preprocess (`ffmpeg`, `cv2`, `PySceneDetect`):**
   - Extract a **16 kHz mono WAV** (`pcm_s16le`) audio track for Whisper via FFmpeg.
   - Detect shot/scene boundaries using PySceneDetect (`ContentDetector` / `SceneManager`).
   - Sample JPEG frames at 1.0–2.0 FPS using OpenCV (`cv2`).
3. **Detect & Score (`PyTorch`):** Run Whisper + toxicity scoring on audio and CLIP, NudeNet, and YOLOv8 on sampled frames, then fuse signals into severity scores.
4. **Manifest & Render:** Export `cut_list.json` and playback manifests (e.g., `playback_manifest.json`) to decouple AI detection from editing, then render `kids_safe_blurred_h264.mp4` with muted, blurred, or skipped segments.
5. **Interactive Review (`Streamlit`):**
   - **Auto-Censor Editor:** Inspect flagged timestamps and mute/blur/skip rules.
   - **Kids-Safe Viewer:** Play softened, child-appropriate video directly in the browser.
   - **Certificate View:** Review the audit trail and rating verdict summary.

---
---

## Engineering Boundaries (Stage 1 vs. Stage 2)

- **Stage 1 (Active / Demo-Verified):** Local multimodal artifacts, editor inspection, Kids-Safe playback, and certification summaries across three validated titles (`spiderman`, `war_man`, `ex_girlfriend`) on EC2.
- **Stage 2 (Planned / Post-Demo):** Live AWS S3 listing/sync, RDS reads, and LangChain launch triggers—held back during evaluation until credentials are rotated onto an IAM role and AWS Secrets Manager.

  ## LangChain & Orchestration Layer

In **CENSORFLIX**, **LangChain** provides the integration and orchestration boundary for multi-step moderation workflows—separating model/tool wiring from deterministic media rendering:

- **Integration Role:** Standardizes prompt schemas, structured output parsing, and tool interfaces so speech signals (**Whisper** + toxicity scoring) and vision signals (**CLIP**, **NudeNet**, **YOLOv8**) can be reasoned about consistently.
- **Orchestration Role:** Coordinates sequencing, shared state (`movie_id`, S3 keys, scene lists, flagged timestamps, and review status), retries, and cut-list revalidation before regenerating `kids_safe_blurred_h264.mp4` or certification summaries.
- **Scope Boundary:** In the verified **Stage 1** demo, reviews run from precomputed artifacts and manifests (`spiderman`, `war_man`, `ex_girlfriend`). Live **Stage 2** LangChain/LangGraph triggers—paired with S3 sync and RDS reads—remain gated behind IAM roles and AWS Secrets Manager.

### LangGraph State Checkpoints (Stage 2)

In **Stage 2**, **LangGraph** state checkpoints persist intermediate workflow snapshots across nodes (`ingest` → `preprocess` → `audio/vision screening` → `manifest/revalidation` → `render`):

- **Crash & Timeout Recovery:** Resumes multi-step screening from the last completed node instead of re-running heavy Whisper or vision passes.
- **Reviewer Revalidation:** Preserves prior manifest snapshots when editors modify mute, blur, or skip rules in Streamlit before re-checking affected windows.
- **Cloud Gating:** Remains planned/post-demo until live S3/RDS orchestration runs under IAM roles and AWS Secrets Manager (Stage 1 continues to use precomputed artifacts).

## Repository Safety & Local Artifacts

- Keep `.env`, `.env.*`, `*.pem`, `runs/`, `sample_videos/`, raw `.mp4` masters, and model weights out of Git using `.gitignore`.
- Use `.env.example` for environment variable names only.
- Rotate AWS IAM and RDS credentials after demonstrations and restrict security group ingress rules (such as port `8501`) as needed
