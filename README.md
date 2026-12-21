# CENSORFLIX — Cloud-Deployed Multimodal AI Auto-Censor Screening & Kids-Safe Playback Pipeline (AWS S3 & EC2)

An end-to-end multimodal video screening and child-safe streaming application built with **Python**, **PyTorch**, **Streamlit**, and **AWS**. CENSORFLIX analyzes films across audio and visual modalities to flag sensitive segments, generate structured moderation manifests, play blurred/muted Kids-Safe streams, and export certification summaries.
<img width="1366" height="572" alt="kidsafe" src="https://github.com/user-attachments/assets/4dbd576c-032f-44d0-a19c-53ea4543ed24" />

<img width="1342" height="612" alt="certificate" src="https://github.com/user-attachments/assets/5afbd764-d888-4aa0-8148-d006d195272b" />

<img width="1360" height="583" alt="score" src="https://github.com/user-attachments/assets/db650359-178e-4c50-a93c-fffbd2c62bfb" />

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
- Rotate AWS IAM and RDS credentials after demonstrations and restrict security group ingress rules (such as port `8501`) as needed.<img width="1366" height="572" alt="kidsafe" src="https://github.com/user-attachments/assets/63e58eb9-5408-4f3f-b956-3ddee8c7e6c5" />
<img width="1366" height="572" alt="kidsafe" src="https://github.com/user-attachments/assets/1624e1b5-e868-4ca8-a017-4ebe4fb4067a" />
