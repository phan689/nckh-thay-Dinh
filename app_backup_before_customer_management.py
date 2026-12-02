
from pathlib import Path
import threading
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

BASE_DIR = Path(__file__).resolve().parent
YOLO_PATH = BASE_DIR / "models" / "best.pt"
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
EMBEDDING_PATH = BASE_DIR / "data" / "customer_embeddings_v2.npz"

YUNET_THRESHOLD = 0.60
MATCH_THRESHOLD = 0.50
YOLO_CONFIDENCE = 0.35

st.set_page_config(page_title="NCKH Camera AI", page_icon="📷", layout="wide")
st.title("📷 Hệ thống Camera AI")
st.caption("Phát hiện người và nhận diện khách hàng")

missing = [str(p) for p in [YOLO_PATH, YUNET_PATH, EMBEDDING_PATH] if not p.exists()]
if missing:
    st.error("Không tìm thấy tệp:")
    st.write(missing)
    st.stop()


@st.cache_resource
def load_models():
    yolo = YOLO(str(YOLO_PATH))
    yunet = cv2.FaceDetectorYN.create(
        str(YUNET_PATH), "", (320, 320),
        YUNET_THRESHOLD, 0.30, 5000
    )
    face_app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"]
    )
    face_app.prepare(ctx_id=-1, det_size=(320, 320), det_thresh=0.30)
    return yolo, yunet, face_app


@st.cache_data
def load_embeddings():
    with np.load(EMBEDDING_PATH) as data:
        return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}


try:
    with st.spinner("Đang nạp mô hình AI..."):
        yolo, yunet, face_app = load_models()
        embeddings = load_embeddings()
except Exception as exc:
    st.error(f"Không thể nạp mô hình: {exc}")
    st.stop()

model_lock = threading.Lock()


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return -1.0
    return float(np.dot(a, b) / denom)


def process_frame(frame):
    # Copy để không sửa ảnh đầu vào ở nơi khác.
    frame = frame.copy()

    with model_lock:
        # 1. YOLO phát hiện người
        result = yolo.predict(
            source=frame,
            conf=YOLO_CONFIDENCE,
            imgsz=640,
            device="cpu",
            verbose=False
        )[0]

        person_count = 0
        if result.boxes is not None:
            for box in result.boxes:
                if int(box.cls[0].item()) != 0:
                    continue

                person_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(
                    frame, "person", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2
                )

        # 2. YuNet phát hiện khuôn mặt trên toàn khung hình
        height, width = frame.shape[:2]
        yunet.setInputSize((width, height))
        _, yunet_faces = yunet.detect(frame)
        yunet_count = 0 if yunet_faces is None else len(yunet_faces)

        # 3. InsightFace trích xuất embedding và so khớp
        faces = face_app.get(frame)
        recognized_count = 0
        identities = []

        for face in faces:
            if face.embedding is None:
                continue

            vector = np.asarray(face.embedding, dtype=np.float32)
            best_id = "UNKNOWN"
            best_score = -1.0

            for customer_id, known_vector in embeddings.items():
                score = cosine_similarity(vector, known_vector)
                if score > best_score:
                    best_id, best_score = customer_id, score

            if best_score < MATCH_THRESHOLD:
                best_id = "UNKNOWN"

            x1, y1, x2, y2 = np.asarray(face.bbox, dtype=int).tolist()
            color = (0, 220, 0) if best_id != "UNKNOWN" else (0, 165, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, f"{best_id} ({best_score:.2f})",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
            )

            recognized_count += 1
            identities.append({"id": best_id, "score": best_score})

    return frame, {
        "person_count": person_count,
        "yunet_count": yunet_count,
        "face_count": recognized_count,
        "identities": identities,
    }


def video_frame_callback(video_frame):
    frame = video_frame.to_ndarray(format="bgr24")
    try:
        output, _ = process_frame(frame)
    except Exception:
        output = frame
    return type(video_frame).from_ndarray(output, format="bgr24")


def show_metrics(stats):
    a, b, c = st.columns(3)
    a.metric("Người YOLO phát hiện", stats["person_count"])
    b.metric("Khuôn mặt YuNet phát hiện", stats["yunet_count"])
    c.metric("Khuôn mặt InsightFace xử lý", stats["face_count"])

    if stats["identities"]:
        st.write("Kết quả so khớp:")
        for item in stats["identities"]:
            st.write(f"- **{item['id']}** — điểm tương đồng: {item['score']:.3f}")


st.sidebar.header("Cấu hình hiện tại")
st.sidebar.write(f"YOLO confidence: {YOLO_CONFIDENCE:.2f}")
st.sidebar.write(f"YuNet threshold: {YUNET_THRESHOLD:.2f}")
st.sidebar.write(f"Ngưỡng so khớp: {MATCH_THRESHOLD:.2f}")
st.sidebar.write("Thiết bị: CPU")

page = st.sidebar.radio(
    "Chức năng",
    ["Tải ảnh/video để kiểm thử", "Webcam thời gian thực", "Khách hàng đã đăng ký"]
)

if page == "Khách hàng đã đăng ký":
    st.subheader("Embedding khách hàng đã có")
    for customer_id in embeddings:
        st.write(f"👤 {customer_id}")
    st.info("Chức năng thêm, sửa, xóa khách và lưu lịch sử sẽ bổ sung ở bước tiếp theo.")

elif page == "Webcam thời gian thực":
    st.subheader("Webcam laptop")
    st.write("Nhấn START để bật camera và cho phép trình duyệt truy cập webcam.")

    webrtc_streamer(
        key="camera-ai-live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTCConfiguration(
            {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
        ),
        video_frame_callback=video_frame_callback,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

else:
    st.subheader("Tải ảnh hoặc video để kiểm thử")
    upload = st.file_uploader(
        "Chọn một ảnh hoặc video",
        type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"]
    )

    if upload is not None:
        suffix = Path(upload.name).suffix.lower()

        if suffix in [".jpg", ".jpeg", ".png", ".bmp"]:
            file_bytes = np.frombuffer(upload.getvalue(), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame is None:
                st.error("Không đọc được ảnh này.")
            else:
                with st.spinner("Đang phân tích ảnh..."):
                    output, stats = process_frame(frame)

                st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
                         caption="Ảnh đã xử lý", use_container_width=True)
                show_metrics(stats)

        else:
            st.info("Video sẽ được xử lý lần lượt từng khung hình. Thời gian phụ thuộc độ dài video và tốc độ CPU.")
            if st.button("Bắt đầu xử lý video"):
                temp_input = None
                temp_output = None

                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                        f.write(upload.getvalue())
                        temp_input = f.name

                    cap = cv2.VideoCapture(temp_input)
                    if not cap.isOpened():
                        st.error("Không mở được video.")
                    else:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        if not np.isfinite(fps) or fps <= 0 or fps > 120:
                            fps = 25.0

                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                        if width <= 0 or height <= 0:
                            st.error("Kích thước video không hợp lệ.")
                            cap.release()
                            st.stop()

                        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
                            temp_output = f.name

                        writer = cv2.VideoWriter(
                            temp_output,
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (width, height)
                        )

                        progress = st.progress(0)
                        status = st.empty()
                        preview = st.empty()
                        processed = 0
                        latest_stats = None
                        start_time = time.time()

                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                break

                            output, latest_stats = process_frame(frame)
                            writer.write(output)
                            processed += 1

                            # Cập nhật xem trước theo khoảng 10 khung hình
                            if processed == 1 or processed % 10 == 0:
                                preview.image(
                                    cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
                                    caption=f"Khung hình {processed}",
                                    use_container_width=True
                                )

                            if total > 0:
                                progress.progress(min(processed / total, 1.0))
                            status.write(
                                f"Đang xử lý: {processed}/{total if total > 0 else '?'} khung hình"
                            )

                        cap.release()
                        writer.release()

                        st.success(
                            f"Hoàn tất {processed} khung hình trong "
                            f"{time.time() - start_time:.1f} giây."
                        )

                        if latest_stats:
                            st.subheader("Thống kê khung hình cuối")
                            show_metrics(latest_stats)

                        with open(temp_output, "rb") as f:
                            st.download_button(
                                "Tải video đã xử lý",
                                data=f.read(),
                                file_name="camera_ai_output.mp4",
                                mime="video/mp4"
                            )

                except Exception as exc:
                    st.error(f"Lỗi khi xử lý video: {exc}")
                finally:
                    # Tệp tạm được giữ lại để nút tải video còn hoạt động
                    # trong phiên Streamlit hiện tại.
                    pass
