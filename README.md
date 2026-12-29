# FireGuard AI 🔥
### AI-Powered Fire and Smoke Detection in Images and Videos

FireGuard AI is a computer vision research and demonstration project that uses a custom-trained **YOLOv8** model to detect **fire** and **smoke** in uploaded images and videos. The application is built with Python and Gradio and provides an interactive dashboard, annotated detection results, basic analysis reports, and a local detection history.

> **Safety notice:** FireGuard AI is a research/demo prototype. It is not a certified fire alarm, emergency notification service, or life-safety system. Do not use it as a substitute for certified detection equipment or professional safety procedures.

---

## Features

- **Image Detection:** Upload an image and view the model's fire/smoke detections, confidence scores, and an annotated result.
- **Video Detection:** Upload a video and receive an annotated output video with a summary report.
- **Dashboard:** View detection statistics calculated from the local detection history.
- **Detection History:** Review recent image and video analysis records.
- **System Information:** View key runtime and model information.
- **Local Processing:** The application runs locally and does not enable Gradio public sharing by default.

## Screenshots

### Dashboard
![FireGuard AI Dashboard](screenshots/01-dashboard.webp)

![Dashboard refreshed](screenshots/02-dashboard-refresh.webp)

### Image Detection
![Image detection upload](screenshots/03-image-detection-upload.webp)

![Image detection result](screenshots/04-image-detection-result.webp)

![Image detection report](screenshots/05-image-report.webp)

### Video Detection
![Video detection interface](screenshots/06-video-detection.webp)

![Video analysis progress](screenshots/07-video-progress.webp)

![Annotated video result](screenshots/08-video-result.webp)

### System Information
![System information](screenshots/09-system-information.webp)

## Model

- **Architecture:** YOLOv8 (Ultralytics)
- **Model variant:** YOLOv8n
- **Classes:** `fire`, `smoke`
- **Weights file:** `models/best.pt`

The trained weights are expected at `models/best.pt`. The application checks for this file at startup and reports an error if it is missing.

## Technology Stack

- Python
- Ultralytics YOLOv8
- PyTorch (installed as an Ultralytics dependency)
- OpenCV
- NumPy
- Pillow
- Gradio

## Requirements

- Windows, Linux, or macOS
- Python 3.11 recommended
- A compatible CPU or NVIDIA GPU environment
- The trained model file `models/best.pt`

Video inference can be computationally intensive. Processing speed depends on video length, resolution, and available hardware.

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR_GITHUB_USERNAME/FireGuard-AI.git
   cd FireGuard-AI
   ```

2. Create and activate a virtual environment (Windows CMD):

   ```cmd
   py -3.11 -m venv venv
   venv\Scripts\activate
   ```

   On Linux/macOS:

   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Confirm that the model file exists:

   ```text
   models/best.pt
   ```

## Run the Application

From the project directory, run:

```bash
python app.py
```

Open the local address in your browser:

```text
http://127.0.0.1:7860
```

The application is configured with `share=False`, so it is not intentionally exposed through a public Gradio link.

## Video Processing Notes

The current video pipeline analyzes **one frame out of every two** to reduce processing time. The output video retains the original frame sequence, while detection annotations are drawn on the frames that are analyzed. The report's fire/smoke frame counts represent analyzed-frame detection events, not a count of unique fires or smoke incidents. Short events may be missed between sampled frames.

## Detection History and Generated Files

- `detection_history.json` is created locally when analyses are performed.
- Processed videos are saved as `fireguard_output_*.mp4` in the project directory.
- These runtime files are excluded from Git by `.gitignore` and are not required to clone the source project.

## Project Structure

```text
FireGuard-AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── best.pt
└── screenshots/
    ├── 01-dashboard.webp
    ├── 02-dashboard-refresh.webp
    ├── 03-image-detection-upload.webp
    ├── 04-image-detection-result.webp
    ├── 05-image-report.webp
    ├── 06-video-detection.webp
    ├── 07-video-progress.webp
    ├── 08-video-result.webp
    └── 09-system-information.webp
```

## Limitations

- Model predictions may contain false positives or false negatives.
- Performance varies with image quality, lighting, camera angle, smoke appearance, and hardware.
- Video analysis samples every second frame in the current implementation.
- The project has not been presented as a certified or independently validated life-safety product.

## License

Choose and add a license before publishing if you want others to reuse, modify, or distribute this project. Until a license file is added, do not assume the repository grants reuse permissions.

---

**Developed as an AI / Computer Vision project.**
