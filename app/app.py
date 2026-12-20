
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import cv2

from PIL import Image
from ultralytics import YOLO


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Smart Street Vision",
    page_icon="🚦",
    layout="wide"
)


# ==========================================
# 2. Custom CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #0b1120;
    color: #f1f5f9;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #38bdf8;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
    margin-bottom: 25px;
}

.metric-card {
    background: linear-gradient(135deg, #17263d, #101a2c);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #263d59;
    text-align: center;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    color: #38bdf8;
}

.metric-label {
    color: #94a3b8;
    font-size: 14px;
}

.stButton button {
    background: linear-gradient(90deg, #0284c7, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
    padding: 12px;
    width: 100%;
}

.stButton button:hover {
    background: #0369a1;
    color: white;
}

[data-testid="stFileUploader"] {
    background: #111c30;
    border-radius: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. Detection Settings
# ==========================================

CONFIDENCE = 0.20
IOU_THRESHOLD = 0.45

IMAGE_SIZE = 640

MAX_DETECTIONS = 300
DEVICE = "cpu"


# ==========================================
# 4. Model Path
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "street_yolo_best.pt"


# ==========================================
# 5. Load YOLO Model
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


try:

    model = load_model()

except Exception as error:

    st.error(f"Unable to load model: {error}")
    st.stop()


# ==========================================
# 6. Helper Functions
# ==========================================

def get_detection_data(result):

    boxes = result.boxes

    if boxes is None or len(boxes) == 0:
        return [], Counter(), 0.0

    class_ids = boxes.cls.cpu().numpy().astype(int)
    scores = boxes.conf.cpu().numpy()

    class_names = [
        model.names[int(class_id)]
        for class_id in class_ids
    ]

    counts = Counter(class_names)

    detection_data = []

    for index, (name, score) in enumerate(
        zip(class_names, scores), start=1
    ):

        detection_data.append({

            "ID": index,
            "Object": name,
            "Confidence": f"{score:.2%}"

        })

    avg_confidence = float(np.mean(scores))

    return detection_data, counts, avg_confidence


def display_metrics(total, classes, confidence):

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total}</div>
            <div class="metric-label">Detected Objects</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{classes}</div>
            <div class="metric-label">Detected Classes</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{confidence:.1%}</div>
            <div class="metric-label">Average Confidence</div>
        </div>
        """, unsafe_allow_html=True)


def display_distribution(counts, column_name="Count"):

    if not counts:

        st.warning("No objects detected.")
        return

    distribution_df = pd.DataFrame(
        counts.items(),
        columns=["Object", column_name]
    )

    st.dataframe(
        distribution_df,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        distribution_df.set_index("Object")
    )


# ==========================================
# 7. Main Header
# ==========================================

st.markdown(
    '<div class="main-title">🚦 Smart Street Vision</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Street Object Detection & Tracking'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 8. Supported Model Classes
# ==========================================

with st.expander("View Supported Detection Classes"):

    for class_id, class_name in model.names.items():

        st.write(f"{class_id} - {class_name}")


# ==========================================
# 9. Input Selection
# ==========================================

input_type = st.radio(
    "Select Input Type",
    [
        "Image Detection",
        "Video Detection"
    ],
    horizontal=True
)


# ==========================================
# 10. Image Detection
# ==========================================

if input_type == "Image Detection":

    uploaded_image = st.file_uploader(
        "Upload Street Image",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )

    if uploaded_image is not None:

        try:

            image = Image.open(
                uploaded_image
            ).convert("RGB")

        except Exception:

            st.error("Unable to read this image.")
            st.stop()

        st.markdown("### Original Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button("🚀 Detect Street Objects"):

            with st.spinner("Analyzing Image..."):

                try:

                    result = model.predict(
                        source=image,
                        conf=CONFIDENCE,
                        iou=IOU_THRESHOLD,
                        imgsz=IMAGE_SIZE,
                        max_det=MAX_DETECTIONS,
                        device=DEVICE,
                        verbose=False
                    )[0]

                except Exception as error:

                    st.error(f"Detection failed: {error}")
                    st.stop()

            detection_data, counts, avg_confidence = (
                get_detection_data(result)
            )

            total_objects = len(detection_data)

            st.markdown("## 📊 Detection Dashboard")

            display_metrics(
                total_objects,
                len(counts),
                avg_confidence
            )

            st.markdown("## 🎯 Detection Results")

            annotated_image = result.plot()[:, :, ::-1]

            st.image(
                annotated_image,
                caption="YOLO Detection Output",
                use_container_width=True
            )

            st.markdown("## 📋 Detection Details")

            if total_objects > 0:

                detection_df = pd.DataFrame(
                    detection_data
                )

                st.dataframe(
                    detection_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("### Object Distribution")

                display_distribution(counts)

            else:

                st.warning("No objects detected.")

            image_buffer = BytesIO()

            Image.fromarray(annotated_image).save(
                image_buffer,
                format="PNG"
            )

            st.download_button(
                "⬇️ Download Detection Image",
                data=image_buffer.getvalue(),
                file_name="street_detection_result.png",
                mime="image/png"
            )


# ==========================================
# 11. Video Detection & Tracking
# ==========================================

elif input_type == "Video Detection":

    uploaded_video = st.file_uploader(
        "Upload Street Video",
        type=["mp4", "avi", "mov", "m4v", "mpeg", "mpg"],
        key="video_uploader"
    )

    if uploaded_video is not None:

        video_extension = Path(
            uploaded_video.name
        ).suffix.lower()

        st.markdown("### Original Video")

        st.video(uploaded_video.getvalue())

        if st.button("🚀 Detect & Track Video Objects"):

            video_bytes = None

            processed_frames = 0
            frame_detection_count = 0

            tracked_objects = set()

            with st.spinner(
                "Processing Video... Please wait."
            ):

                try:

                    with TemporaryDirectory() as temp_dir:

                        temp_dir = Path(temp_dir)

                        input_path = (
                            temp_dir / f"input{video_extension}"
                        )

                        output_path = (
                            temp_dir / "detected_video.mp4"
                        )

                        input_path.write_bytes(
                            uploaded_video.getvalue()
                        )

                        cap = cv2.VideoCapture(
                            str(input_path)
                        )

                        if not cap.isOpened():

                            raise ValueError(
                                "Unable to open the uploaded video."
                            )

                        fps = cap.get(
                            cv2.CAP_PROP_FPS
                        )

                        cap.release()

                        if not fps or fps <= 0:
                            fps = 25.0

                        writer = None

                        try:

                            results = model.track(
                                source=str(input_path),
                                stream=True,
                                persist=True,
                                tracker="bytetrack.yaml",
                                conf=CONFIDENCE,
                                iou=IOU_THRESHOLD,
                                imgsz=IMAGE_SIZE,
                                max_det=MAX_DETECTIONS,
                                device=DEVICE,
                                verbose=False
                            )

                            for result in results:

                                frame = result.plot()

                                if writer is None:

                                    height, width = frame.shape[:2]

                                    fourcc = cv2.VideoWriter_fourcc(
                                        *"mp4v"
                                    )

                                    writer = cv2.VideoWriter(
                                        str(output_path),
                                        fourcc,
                                        fps,
                                        (width, height)
                                    )

                                    if not writer.isOpened():

                                        raise RuntimeError(
                                            "Unable to create output video."
                                        )

                                writer.write(frame)

                                processed_frames += 1

                                boxes = result.boxes

                                if boxes is None or len(boxes) == 0:
                                    continue

                                frame_detection_count += len(boxes)

                                if boxes.id is not None:

                                    class_ids = (
                                        boxes.cls.cpu()
                                        .numpy()
                                        .astype(int)
                                    )

                                    track_ids = (
                                        boxes.id.cpu()
                                        .numpy()
                                        .astype(int)
                                    )

                                    for class_id, track_id in zip(
                                        class_ids,
                                        track_ids
                                    ):

                                        class_name = model.names[
                                            int(class_id)
                                        ]

                                        tracked_objects.add(
                                            (
                                                class_name,
                                                int(track_id)
                                            )
                                        )

                        finally:

                            if writer is not None:
                                writer.release()

                        if (
                            processed_frames == 0
                            or not output_path.exists()
                            or output_path.stat().st_size == 0
                        ):

                            raise RuntimeError(
                                "No processed video was generated."
                            )

                        video_bytes = output_path.read_bytes()

                except Exception as error:

                    st.error(
                        f"Video processing failed: {error}"
                    )

            if video_bytes is not None:

                st.success("Video Processing Completed!")

                st.markdown("## 🎯 Processed Video")

                st.video(
                    video_bytes,
                    format="video/mp4"
                )

                object_counts = Counter(
                    class_name
                    for class_name, track_id in tracked_objects
                )

                total_tracked = len(tracked_objects)

                st.markdown("## 📊 Video Analytics")

                v1, v2, v3 = st.columns(3)

                with v1:

                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{total_tracked}</div>
                        <div class="metric-label">Unique Tracked Objects</div>
                    </div>
                    """, unsafe_allow_html=True)

                with v2:

                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{len(object_counts)}</div>
                        <div class="metric-label">Detected Classes</div>
                    </div>
                    """, unsafe_allow_html=True)

                with v3:

                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{processed_frames}</div>
                        <div class="metric-label">Processed Frames</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.caption(
                    f"Total frame detections: {frame_detection_count}"
                )

                st.markdown("## 📋 Tracked Object Details")

                if object_counts:

                    display_distribution(
                        object_counts,
                        column_name="Unique Tracked Objects"
                    )

                else:

                    st.warning(
                        "No tracked objects were found."
                    )

                st.download_button(
                    "⬇️ Download Processed Video",
                    data=video_bytes,
                    file_name="street_detection_video.mp4",
                    mime="video/mp4"
                )


# ==========================================
# 12. Footer
# ==========================================

st.divider()

st.markdown(
    "<center style='color:#64748b;'>"
    "Smart Street Vision"
    "<br>Developed by Eng. Amr Mahmoud"
    "</center>",
    unsafe_allow_html=True
)
