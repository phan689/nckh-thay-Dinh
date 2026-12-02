
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
from insightface.app import FaceAnalysis

# =========================
# 1. DUONG DAN DU LIEU
# =========================
BASE_DIR = Path(__file__).resolve().parent
YOLO_PATH = BASE_DIR / "models" / "best.pt"
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
EMBEDDING_PATH = BASE_DIR / "data" / "customer_embeddings_v2.npz"

# =========================
# 2. CAU HINH
# =========================
YUNET_THRESHOLD = 0.60
MATCH_THRESHOLD = 0.50
YOLO_CONFIDENCE = 0.25

st.set_page_config(
    page_title="NCKH Camera AI",
    page_icon="📷",
    layout="wide"
)

st.title("📷 Hệ thống Camera AI")
st.caption("Phát hiện người và nhận diện khách hàng trên CPU")

# =========================
# 3. KIEM TRA DU LIEU
# =========================
missing_files = [
    str(path)
    for path in [YOLO_PATH, YUNET_PATH, EMBEDDING_PATH]
    if not path.exists()
]

if missing_files:
    st.error("Không tìm thấy các tệp sau:")
    for file in missing_files:
        st.write(file)
    st.stop()


# =========================
# 4. NAP MO HINH
# =========================
@st.cache_resource
def load_models():
    yolo = YOLO(str(YOLO_PATH))

    yunet = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        YUNET_THRESHOLD,
        0.30,
        5000
    )

    face_app = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"]
    )
    face_app.prepare(
        ctx_id=-1,
        det_size=(320, 320),
        det_thresh=0.10
    )

    return yolo, yunet, face_app


@st.cache_data
def load_embeddings():
    data = np.load(EMBEDDING_PATH)
    return {
        key: np.asarray(data[key], dtype=np.float32)
        for key in data.files
    }


try:
    with st.spinner("Đang nạp các mô hình AI..."):
        yolo, yunet, face_app = load_models()
        embeddings = load_embeddings()
except Exception as exc:
    st.error(f"Không thể nạp mô hình: {exc}")
    st.stop()


# =========================
# 5. HAM HO TRO
# =========================
def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator < 1e-12:
        return -1.0

    return float(np.dot(a, b) / denominator)


def recognize_faces(frame):
    """
    InsightFace phat hien va can chinh khuon mat de tao embedding.
    YuNet duoc chay doc lap tren toan khung hinh.
    """
    results = face_app.get(frame)
    recognized = []

    for face in results:
        if face.embedding is None:
            continue

        vector = np.asarray(face.embedding, dtype=np.float32)
        best_id = "UNKNOWN"
        best_score = -1.0

        for customer_id, known_vector in embeddings.items():
            score = cosine_similarity(vector, known_vector)

            if score > best_score:
                best_score = score
                best_id = customer_id

        if best_score < MATCH_THRESHOLD:
            best_id = "UNKNOWN"

        bbox = np.asarray(face.bbox, dtype=int)
        x1, y1, x2, y2 = bbox.tolist()

        recognized.append({
            "bbox": (x1, y1, x2, y2),
            "customer_id": best_id,
            "score": best_score
        })

    return recognized


def process_frame(frame):
    # YOLO: phat hien nguoi
    yolo_result = yolo.predict(
        source=frame,
        conf=YOLO_CONFIDENCE,
        imgsz=640,
        device="cpu",
        verbose=False
    )[0]

    person_count = 0

    if yolo_result.boxes is not None:
        for box in yolo_result.boxes:
            class_id = int(box.cls[0].item())

            # Dataset chi co mot lop: person
            if class_id != 0:
                continue

            person_count += 1
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].cpu().numpy()
            )

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 200, 0), 2
            )
            cv2.putText(
                frame, "person",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 200, 0), 2
            )

    # YuNet: phat hien khuon mat tren toan frame
    height, width = frame.shape[:2]
    yunet.setInputSize((width, height))
    _, faces_yunet = yunet.detect(frame)

    yunet_count = 0
    if faces_yunet is not None:
        yunet_count = len(faces_yunet)

    # InsightFace: trich xuat embedding va nhan dien
    faces = recognize_faces(frame)

    for face in faces:
        x1, y1, x2, y2 = face["bbox"]
        customer_id = face["customer_id"]
        score = face["score"]

        color = (
            (0, 220, 0)
            if customer_id != "UNKNOWN"
            else (0, 165, 255)
        )

        cv2.rectangle(
            frame, (x1, y1), (x2, y2), color, 2
        )

        label = f"{customer_id} ({score:.2f})"
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return frame, person_count, yunet_count, len(faces)


# =========================
# 6. GIAO DIEN
# =========================
st.sidebar.header("Cấu hình")
st.sidebar.write(f"Ngưỡng YuNet: {YUNET_THRESHOLD:.2f}")
st.sidebar.write(f"Ngưỡng nhận diện: {MATCH_THRESHOLD:.2f}")
st.sidebar.write(f"Ngưỡng YOLO: {YOLO_CONFIDENCE:.2f}")
st.sidebar.write("Thiết bị: CPU")

page = st.sidebar.radio(
    "Chức năng",
    ["Nhận diện webcam", "Khách hàng đã đăng ký"]
)

if page == "Khách hàng đã đăng ký":
    st.subheader("Danh sách embedding hiện có")

    for customer_id in embeddings:
        st.write(f"👤 {customer_id}")

    st.info(
        "Các mã khách hàng được nạp từ tệp embedding. "
        "Chức năng đăng ký khách mới sẽ được bổ sung sau."
    )

else:
    st.subheader("Nhận diện bằng webcam laptop")
    st.write(
        "Cho phép trình duyệt truy cập camera khi được yêu cầu."
    )

    camera_image = st.camera_input(
        "Chụp ảnh để kiểm tra nhận diện"
    )

    if camera_image is not None:
        file_bytes = np.asarray(
            bytearray(camera_image.getvalue()),
            dtype=np.uint8
        )
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            st.error("Không đọc được ảnh từ webcam.")
        else:
            with st.spinner("Đang xử lý ảnh..."):
                output, person_count, yunet_count, face_count = (
                    process_frame(frame)
                )

            output_rgb = cv2.cvtColor(
                output, cv2.COLOR_BGR2RGB
            )
            st.image(
                output_rgb,
                caption="Kết quả Camera AI",
                use_container_width=True
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Người YOLO phát hiện", person_count)
            col2.metric("Khuôn mặt YuNet phát hiện", yunet_count)
            col3.metric("Khuôn mặt InsightFace xử lý", face_count)
