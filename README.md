# 🚦 Smart Street Vision System
### AI-Powered Street Object Detection & Tracking

An intelligent Computer Vision application designed to detect, classify, and track street objects using **YOLO, OpenCV, and Streamlit**.

The system supports image analysis, video processing, camera capture, and real-time live camera detection through an interactive web interface.

---

## 📌 Project Overview

Smart Street Vision is an AI-powered Computer Vision system that analyzes street scenes and identifies objects using a custom-trained YOLO model.

The application provides object detection and tracking capabilities, allowing users to analyze uploaded images and videos or use a live camera stream to detect objects in real time.

It also provides visual analytics, object counts, confidence scores, and downloadable detection results.

## ✨ Features

### 🖼️ 1. Image Detection
- Upload street images.
- Detect multiple objects in the same image.
- Draw Bounding Boxes around detected objects.
- Display object classes and confidence scores.
- Generate object distribution charts.
- Download annotated images.

### 🎥 2. Video Detection & Tracking
- Upload street videos.
- Process video frames using YOLO.
- Track detected objects using ByteTrack.
- Assign tracking IDs to detected objects.
- Calculate total frame detections.
- Estimate unique tracked objects.
- Display video analytics.
- Download processed videos.

### 📸 3. Camera Capture
- Capture images directly using the device camera.
- Apply YOLO object detection.
- Display annotated images and detection statistics.

### 🔴 4. Live Camera Detection
- Real-time camera streaming using WebRTC.
- Frame-by-frame object detection.
- Object tracking using ByteTrack.
- Display Bounding Boxes, class labels, and tracking IDs.
- Live camera processing through the Streamlit interface.

### 📊 5. Analytics Dashboard
- Total detected objects.
- Number of detected classes.
- Average confidence score.
- Object distribution tables.
- Interactive charts.
- Tracking statistics.

### 🎨 6. User Interface
- Modern dark-themed interface.
- Interactive Streamlit dashboard.
- Multiple input modes.
- Organized detection results.

---

## 🧠 AI Model

The project uses a custom-trained **YOLO11 Nano** model.

The model was initialized using pretrained YOLO11 Nano weights and fine-tuned on the ROD street object detection dataset.

**Model file:**
`street_yolo_best.pt`

**Model capabilities:**
- Object Detection
- Multi-object Detection
- Bounding Box Localization
- Object Tracking with ByteTrack

The model can only detect the classes included in its training dataset.

---

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Main Programming Language |
| YOLO11 | Object Detection |
| Ultralytics | YOLO Model Training & Inference |
| OpenCV | Image and Video Processing |
| Streamlit | Web Application |
| Streamlit-WebRTC | Live Camera Streaming |
| ByteTrack | Multi-Object Tracking |
| NumPy | Numerical Operations |
| Pandas | Data Processing & Analytics |
| Pillow | Image Handling |
| PyAV | Video Frame Processing |

---




## 🚀 How to Use

1. Launch the Streamlit application.
2. Select an input mode:
   - Image Detection
   - Video Detection
   - Camera Capture
   - Live Camera Detection
3. Upload an image or video, capture a photo, or activate the live camera.
4. Let the YOLO model process the input.
5. View the detected objects and tracking results.
6. Explore the analytics dashboard.
7. Download the generated results when available.

---

## 📊 Object Detection & Tracking

The system uses YOLO for object detection and ByteTrack for object tracking.

**Object Detection:**
- Identifies object classes.
- Predicts bounding box coordinates.
- Calculates confidence scores.

**Object Tracking:**
- Assigns tracking IDs to detected objects.
- Attempts to maintain object identities across consecutive frames.
- Tracks multiple objects simultaneously.

Tracking IDs may change when objects disappear, become occluded, or are re-identified.

---

## ⚡ Performance Notes

- The current application is configured to run on CPU.
- Live camera processing uses a smaller image size to reduce computational load.
- Processing speed depends on hardware performance, input resolution, and the number of detected objects.
- WebRTC camera access requires browser permission.
- Hosted deployments require HTTPS and suitable WebRTC network connectivity.

---



## 👨‍💻 Developer

**Eng. Amr Mahmoud**  
Mechatronics Engineer | AI & Machine Learning Engineer

**Project:** Smart Street Vision System



⭐ If you find this project interesting, feel free to explore the repository and its implementation.