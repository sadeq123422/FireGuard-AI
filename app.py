
import time
import json
import platform
from datetime import datetime
from pathlib import Path

import gradio as gr
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.pt"
HISTORY_PATH = BASE_DIR / "detection_history.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))


# ==========================================
# 2. HISTORY AND DASHBOARD FUNCTIONS
# ==========================================

def load_history():
    if not HISTORY_PATH.exists():
        return []

    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_history(record):
    history = load_history()
    history.insert(0, record)

    # Keep the latest 500 records.
    history = history[:500]

    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)


def create_record(source, fire_count, smoke_count, duration):
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "fire_count": int(fire_count),
        "smoke_count": int(smoke_count),
        "total": int(fire_count + smoke_count),
        "duration": round(float(duration), 2),
    }


def dashboard_stats():
    history = load_history()

    total = sum(item.get("total", 0) for item in history)
    fire_alerts = sum(
        1 for item in history if item.get("fire_count", 0) > 0
    )
    smoke_alerts = sum(
        1 for item in history if item.get("smoke_count", 0) > 0
    )
    videos = sum(
        1 for item in history if item.get("source") == "Video"
    )

    return f"""
## System Overview

| Metric | Value |
|---|---:|
| Total Detections | **{total}** |
| Fire Alerts | **{fire_alerts}** |
| Smoke Alerts | **{smoke_alerts}** |
| Videos Analyzed | **{videos}** |
"""


def history_report():
    history = load_history()

    if not history:
        return "## Detection History\n\nNo detection records yet."

    lines = [
        "## Detection History",
        "",
        "| Date & Time | Type | Fire | Smoke | Total | Duration |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for item in history[:30]:
        lines.append(
            f"| {item.get('timestamp', '-')} "
            f"| {item.get('source', '-')} "
            f"| {item.get('fire_count', 0)} "
            f"| {item.get('smoke_count', 0)} "
            f"| {item.get('total', 0)} "
            f"| {item.get('duration', 0)} s |"
        )

    return "\n".join(lines)


def system_information():
    return f"""
## System Information

| Component | Information |
|---|---|
| Application | FireGuard AI |
| Detection Model | YOLOv8 |
| Model File | `models/best.pt` |
| Python Version | {platform.python_version()} |
| Operating System | {platform.system()} {platform.release()} |
| Gradio Version | {gr.__version__} |
| OpenCV Version | {cv2.__version__} |
| Model Classes | {model.names} |
| History Storage | `detection_history.json` |

**Project Status:** Ready for testing

**Notice:** This is a research and demonstration prototype.
It is not a certified fire alarm or life-safety system.
"""


# ==========================================
# 3. IMAGE DETECTION
# ==========================================

def detect_fire(image):
    if image is None:
        return None, "Please upload an image first.", dashboard_stats(), history_report()

    started = time.perf_counter()

    try:
        result = model.predict(
            source=image,
            conf=0.25,
            verbose=False
        )[0]

        annotated = Image.fromarray(result.plot()[:, :, ::-1])

        detections = []

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0]) * 100
            label = str(model.names[class_id]).lower()

            detections.append((label, confidence))

        fire_count = sum(
            label == "fire" for label, _ in detections
        )

        smoke_count = sum(
            label == "smoke" for label, _ in detections
        )

        if fire_count:
            status = "🚨 FIRE DETECTED"
        elif smoke_count:
            status = "⚠️ SMOKE DETECTED"
        else:
            status = "✅ No fire or smoke detected"

        elapsed = time.perf_counter() - started

        lines = [
            "# Image Detection Report",
            f"**Status:** {status}",
            f"- Fire detections: {fire_count}",
            f"- Smoke detections: {smoke_count}",
            f"- Total detections: {len(detections)}",
            f"- Inference time: {elapsed:.3f} seconds",
            "",
            "### Detection Details",
        ]

        if detections:
            for index, (label, confidence) in enumerate(detections, start=1):
                lines.append(
                    f"{index}. **{label.upper()}** — {confidence:.2f}%"
                )
        else:
            lines.append("No objects detected.")

        save_history(
            create_record("Image", fire_count, smoke_count, elapsed)
        )

        return (
            annotated,
            "\n".join(lines),
            dashboard_stats(),
            history_report()
        )

    except Exception as exc:
        return (
            None,
            f"Detection failed: {type(exc).__name__}: {exc}",
            dashboard_stats(),
            history_report()
        )


# ==========================================
# 4. VIDEO DETECTION
# ==========================================

def detect_video(video_path, progress=gr.Progress()):
    if not video_path:
        return None, "Please upload a video first.", dashboard_stats(), history_report()

    if isinstance(video_path, dict):
        video_path = video_path.get("path") or video_path.get("name")

    if not video_path:
        return None, "Invalid video input.", dashboard_stats(), history_report()

    started = time.perf_counter()
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None, "Could not open the uploaded video.", dashboard_stats(), history_report()

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        cap.release()
        return None, "Invalid video dimensions.", dashboard_stats(), history_report()

    output_path = BASE_DIR / f"fireguard_output_{int(time.time() * 1000)}.mp4"

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        return None, "Could not create the output video.", dashboard_stats(), history_report()

    fire_frames = 0
    smoke_frames = 0
    processed_frames = 0
    frame_index = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            # Analyze one frame out of every two.
            if frame_index % 2 == 0:
                result = model.predict(
                    source=frame,
                    conf=0.25,
                    verbose=False
                )[0]

                labels = [
                    str(model.names[int(box.cls[0])]).lower()
                    for box in result.boxes
                ]

                if "fire" in labels:
                    fire_frames += 1

                if "smoke" in labels:
                    smoke_frames += 1

                frame = result.plot()

            writer.write(frame)

            processed_frames += 1
            frame_index += 1

            if total_frames > 0 and processed_frames % 10 == 0:
                progress(
                    min(processed_frames / total_frames, 1.0),
                    desc=f"Analyzing video: {processed_frames}/{total_frames} frames"
                )

        progress(1.0, desc="Video analysis completed")

    except Exception as exc:
        if output_path.exists():
            output_path.unlink()

        return (
            None,
            f"Video processing failed: {type(exc).__name__}: {exc}",
            dashboard_stats(),
            history_report()
        )

    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - started

    report = f"""
# Video Detection Report

### Analysis Results

- Processed frames: {processed_frames}
- Frames with fire detected: {fire_frames}
- Frames with smoke detected: {smoke_frames}
- Processing time: {elapsed:.2f} seconds
- Original video FPS: {fps:.2f}

### Detection Status

{"🚨 FIRE DETECTED" if fire_frames else "✅ No fire detected"}

{"⚠️ SMOKE DETECTED" if smoke_frames else "✅ No smoke detected"}

**Note:** One out of every two frames was analyzed.
Frame counts represent detection events, not unique fires.
"""

    save_history(
        create_record("Video", fire_frames, smoke_frames, elapsed)
    )

    return (
        str(output_path),
        report,
        dashboard_stats(),
        history_report()
    )


# ==========================================
# 5. USER INTERFACE DESIGN
# ==========================================

CUSTOM_CSS = """
.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
}

.main-title {
    text-align: center;
    padding: 25px 10px;
    border-radius: 15px;
    background: linear-gradient(120deg, #171d2d, #292039);
    border: 1px solid #41445a;
    margin-bottom: 20px;
}

.main-title h1 {
    color: #ff554f;
    font-size: 36px;
    margin-bottom: 8px;
}

.main-title p {
    color: #c4c9d8;
    font-size: 15px;
}

.section-title {
    color: #ff665c;
}

button.primary {
    background: #d93636 !important;
    border: none !important;
}

footer {
    visibility: hidden;
}
"""


with gr.Blocks(
    title="FireGuard AI Dashboard",
    theme=gr.themes.Soft(
        primary_hue="red",
        secondary_hue="slate",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS
) as demo:

    gr.HTML("""
    <div class="main-title">
        <h1>🔥 FireGuard AI</h1>
        <p>Intelligent Fire & Smoke Detection System</p>
        <p>Powered by YOLOv8 Deep Learning</p>
    </div>
    """)

    with gr.Tabs():

        # ----------------------------------
        # DASHBOARD
        # ----------------------------------

        with gr.Tab("📊 Dashboard"):

            gr.Markdown("## Welcome to FireGuard AI")
            gr.Markdown(
                "Monitor detection activity and system statistics."
            )

            stats_display = gr.Markdown(
                value=dashboard_stats()
            )

            gr.Markdown(
                "### Recent Activity"
            )

            recent_display = gr.Markdown(
                value=history_report()
            )

            refresh_button = gr.Button(
                "🔄 Refresh Dashboard"
            )

            refresh_button.click(
                lambda: (dashboard_stats(), history_report()),
                outputs=[stats_display, recent_display]
            )

        # ----------------------------------
        # IMAGE DETECTION
        # ----------------------------------

        with gr.Tab("🖼️ Image Detection"):

            gr.Markdown("## Image Analysis")
            gr.Markdown(
                "Upload an image to detect fire and smoke."
            )

            with gr.Row():

                input_image = gr.Image(
                    type="pil",
                    label="Upload Image",
                    height=350
                )

                output_image = gr.Image(
                    label="Detection Result",
                    height=350
                )

            image_button = gr.Button(
                "🔥 Detect Fire & Smoke",
                variant="primary"
            )

            image_report = gr.Markdown()

            image_button.click(
                detect_fire,
                inputs=input_image,
                outputs=[
                    output_image,
                    image_report,
                    stats_display,
                    recent_display
                ]
            )

        # ----------------------------------
        # VIDEO DETECTION
        # ----------------------------------

        with gr.Tab("🎬 Video Detection"):

            gr.Markdown("## Video Analysis")
            gr.Markdown(
                "Upload a video to analyze fire and smoke frame by frame."
            )

            input_video = gr.Video(
                label="Upload Video"
            )

            video_button = gr.Button(
                "🎬 Analyze Video",
                variant="primary"
            )

            output_video = gr.Video(
                label="Processed Video"
            )

            video_report = gr.Markdown()

            video_button.click(
                detect_video,
                inputs=input_video,
                outputs=[
                    output_video,
                    video_report,
                    stats_display,
                    recent_display
                ]
            )

        # ----------------------------------
        # DETECTION HISTORY
        # ----------------------------------

        with gr.Tab("📋 Detection History"):

            gr.Markdown("## Detection History")
            gr.Markdown(
                "Review the latest saved image and video analyses."
            )

            history_display = gr.Markdown(
                value=history_report()
            )

            history_refresh = gr.Button(
                "🔄 Refresh History"
            )

            history_refresh.click(
                history_report,
                outputs=history_display
            )

        # ----------------------------------
        # SYSTEM INFORMATION
        # ----------------------------------

        with gr.Tab("⚙️ System Information"):

            gr.Markdown(
                value=system_information()
            )

    gr.Markdown("""
    ---

    <center>
        <b>FireGuard AI</b> — Intelligent Fire & Smoke Detection

        <br>

        Research and demonstration prototype.
        Not a certified fire alarm or life-safety system.
    </center>
    """)


# ==========================================
# 6. LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
