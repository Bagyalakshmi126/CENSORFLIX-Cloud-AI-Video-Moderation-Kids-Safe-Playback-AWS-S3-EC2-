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

## Architecture & Pipeline

- **Audio & Speech Moderation:** Whisper-based transcription and toxicity/profanity checks.
- **Frame & Scene Processing:** FFmpeg and OpenCV (plus scene/frame extraction) to isolate candidate windows.
- **Visual Detection & Scoring:** CLIP and NudeNet signals combined into severity scores.
- **Structured Outputs:** `cut_list.json`, `playback_manifest.json`, and `kids_safe_blurred_h264.mp4` artifacts per title.
- **Streamlit Interface:**
  - **Auto-Censor Editor:** Review flagged windows and mute/blur/skip rules.
  - **Kids-Safe Viewer:** Browser playback of softened, child-appropriate video.
  - **Certificate View:** Audit trail and rating verdict summary.

## Engineering Boundaries (Stage 1 vs. Stage 2)

- **Stage 1 (Active / Demo-Verified):** Local multimodal artifacts, editor inspection, Kids-Safe playback, and certification summaries across three validated titles (`spiderman`, `war_man`, `ex_girlfriend`) on EC2.
- **Stage 2 (Planned / Post-Demo):** Live AWS S3 listing/sync, RDS reads, and LangChain launch triggers—held back during evaluation until credentials are rotated onto an IAM role and AWS Secrets Manager.

## Repository Safety & Local Artifacts

- Keep `.env`, `.env.*`, `*.pem`, `runs/`, `sample_videos/`, raw `.mp4` masters, and model weights out of Git using `.gitignore`.
- Use `.env.example` for environment variable names only.
- Rotate AWS IAM and RDS credentials after demonstrations and restrict security group ingress rules (such as port `8501`) as needed
