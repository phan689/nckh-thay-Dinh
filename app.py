from pathlib import Path
from datetime import datetime
import json
import tempfile
import threading
import time
import os

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
from insightface.app import FaceAnalysis
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode

# -------------------- PATHS / SETTINGS --------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

YOLO_PATH = MODELS_DIR / "best.pt"
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
ORIGINAL_EMBEDDINGS_PATH = DATA_DIR / "customer_embeddings_v2.npz"
EMBEDDINGS_STORE_PATH = DATA_DIR / "customer_embeddings_store.npz"
CUSTOMERS_PATH = DATA_DIR / "customers.json"
HISTORY_PATH = DATA_DIR / "recognition_history.jsonl"

YOLO_CONFIDENCE = 0.25
MATCH_THRESHOLD = 0.50
YUNET_THRESHOLD = 0.60
RETURN_GREETING_SECONDS = 60  # chào lại nếu khách quay lại sau ít nhất 60 giây
FACE_APP_NAME = "buffalo_l"

st.set_page_config(page_title="Camera AI - Quản lý khách hàng", page_icon="☕", layout="wide")


# -------------------- PERSISTENT DATA --------------------
def load_customers():
    if not CUSTOMERS_PATH.exists():
        # Existing IDs are retained; names are not guessed.
        seed = {}
        if ORIGINAL_EMBEDDINGS_PATH.exists():
            with np.load(ORIGINAL_EMBEDDINGS_PATH, allow_pickle=False) as data:
                for customer_id in data.files:
                    seed[customer_id] = {
                        "customer_id": customer_id,
                        "name": "",
                        "phone": "",
                        "note": "Khách đã có embedding từ dữ liệu ban đầu",
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                    }
        CUSTOMERS_PATH.write_text(json.dumps(seed, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        value = json.loads(CUSTOMERS_PATH.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def save_customers(customers):
    CUSTOMERS_PATH.write_text(json.dumps(customers, ensure_ascii=False, indent=2), encoding="utf-8")


def load_embedding_store():
    if EMBEDDINGS_STORE_PATH.exists():
        source = EMBEDDINGS_STORE_PATH
    else:
        source = ORIGINAL_EMBEDDINGS_PATH
    embeddings = {}
    if source.exists():
        with np.load(source, allow_pickle=False) as data:
            for customer_id in data.files:
                embeddings[customer_id] = np.asarray(data[customer_id], dtype=np.float32).reshape(-1)
    return embeddings


def save_embedding_store(embeddings):
    # Write to a temporary file and replace, reducing risk of a partial write.
    tmp_path = EMBEDDINGS_STORE_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, **{k: np.asarray(v, dtype=np.float32) for k, v in embeddings.items()})
    os.replace(tmp_path, EMBEDDINGS_STORE_PATH)


def append_history(event, customer_id="", name="", score=None, detail=""):
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "event": event,
        "customer_id": customer_id,
        "name": name,
        "score": float(score) if score is not None else None,
        "detail": detail,
    }
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -------------------- LOAD MODELS --------------------
@st.cache_resource
def load_models():
    missing = [str(p) for p in (YOLO_PATH, YUNET_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError("Không tìm thấy tệp mô hình:\n" + "\n".join(missing))
    yolo = YOLO(str(YOLO_PATH))
    yunet = cv2.FaceDetectorYN.create(
        str(YUNET_PATH), "", (320, 320), YUNET_THRESHOLD, 0.3, 5000
    )
    face_app = FaceAnalysis(name=FACE_APP_NAME, providers=["CPUExecutionProvider"])
    face_app.prepare(ctx_id=-1, det_size=(320, 320), det_thresh=0.10)
    return yolo, yunet, face_app


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def match_embedding(face_embedding, embeddings):
    if not embeddings:
        return "UNKNOWN", 0.0
    query = normalize(face_embedding)
    best_id, best_score = "UNKNOWN", -1.0
    for customer_id, saved in embeddings.items():
        saved = normalize(saved)
        if saved.shape != query.shape:
            continue
        score = float(np.dot(query, saved))
        if score > best_score:
            best_id, best_score = customer_id, score
    if best_score >= MATCH_THRESHOLD:
        return best_id, best_score
    return "UNKNOWN", max(best_score, 0.0)


# -------------------- TTS (WINDOWS OFFLINE FIRST) --------------------
_TTS_ENGINE = None
_TTS_LOCK = threading.Lock()


def get_tts_engine():
    global _TTS_ENGINE
    if _TTS_ENGINE is not None:
        return _TTS_ENGINE
    try:
        import pyttsx3
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        # Prefer an installed Vietnamese voice, otherwise use the default Windows voice.
        for voice in voices:
            text = f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')}".lower()
            if "vietnam" in text or "vietnamese" in text or "vi-vn" in text or "viet" in text:
                engine.setProperty("voice", voice.id)
                break
        engine.setProperty("rate", 165)
        _TTS_ENGINE = engine
        return _TTS_ENGINE
    except Exception:
        return None


def speak_greeting(name):
    # Called from the main Streamlit session, not from the WebRTC video callback.
    engine = get_tts_engine()
    if engine is None:
        st.warning("Chưa khởi tạo được TTS. Hãy cài pyttsx3 và kiểm tra giọng đọc Windows.")
        return False
    safe_name = (name or "").strip()
    greeting = f"Xin chào {safe_name}, rất vui được gặp lại bạn." if safe_name else "Xin chào quý khách, rất vui được gặp lại bạn."
    def worker():
        with _TTS_LOCK:
            try:
                engine.say(greeting)
                engine.runAndWait()
            except Exception:
                pass
    threading.Thread(target=worker, daemon=True).start()
    return True


# -------------------- FRAME PROCESSING --------------------
def process_frame(frame, yolo, yunet, face_app, embeddings, customers):
    output = frame.copy()
    h, w = output.shape[:2]

    # Person detection (keep existing YOLO model/settings).
    results = yolo.predict(source=output, conf=YOLO_CONFIDENCE, verbose=False)
    person_count = 0
    for result in results:
        if result.boxes is None:
            continue
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            if label.lower() != "person":
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cv2.rectangle(output, (x1, y1), (x2, y2), (40, 210, 40), 2)
            cv2.putText(output, "person", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 210, 40), 2)
            person_count += 1

    # Keep YuNet loaded and run it as an auxiliary detector; InsightFace embeddings are used
    # for matching to preserve compatibility with existing 512-d embeddings.
    try:
        yunet.setInputSize((w, h))
        _, yunet_faces = yunet.detect(frame)
        yunet_count = 0 if yunet_faces is None else len(yunet_faces)
    except Exception:
        yunet_count = 0

    detections = []
    faces = face_app.get(frame)
    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox.astype(int).tolist())
        customer_id, score = match_embedding(face.embedding, embeddings)
        customer = customers.get(customer_id, {}) if customer_id != "UNKNOWN" else {}
        name = customer.get("name", "").strip()
        label = f"{name or customer_id} ({score:.2f})" if customer_id != "UNKNOWN" else "UNKNOWN"
        color = (0, 180, 255) if customer_id == "UNKNOWN" else (255, 120, 0)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        detections.append({
            "customer_id": customer_id,
            "name": name,
            "score": score,
            "bbox": [x1, y1, x2, y2],
        })

    return output, {
        "person_count": person_count,
        "yunet_count": yunet_count,
        "faces": detections,
    }


def get_face_embedding_from_image(image_bgr, face_app):
    faces = face_app.get(image_bgr)
    if not faces:
        return None, "Không tìm thấy khuôn mặt. Hãy dùng ảnh rõ mặt, đủ sáng và nhìn gần về phía camera."
    # For a registration photo, choose the largest detected face to avoid selecting a tiny background face.
    face = max(faces, key=lambda f: max(0, f.bbox[2] - f.bbox[0]) * max(0, f.bbox[3] - f.bbox[1]))
    return normalize(face.embedding), None


# -------------------- SESSION STATE / GREETING COOLDOWN --------------------
if "last_greeted" not in st.session_state:
    st.session_state.last_greeted = {}
if "greet_events" not in st.session_state:
    st.session_state.greet_events = []

def maybe_greet(face_results, customers):
    now = time.time()
    seen_known = set()
    for face in face_results:
        cid = face["customer_id"]
        if cid == "UNKNOWN":
            continue
        seen_known.add(cid)
        customer = customers.get(cid, {})
        name = customer.get("name", "").strip() or cid
        last = st.session_state.last_greeted.get(cid, 0)
        if now - last >= RETURN_GREETING_SECONDS:
            st.session_state.last_greeted[cid] = now
            append_history("greeting", cid, name, face.get("score"))
            speak_greeting(name)
            st.session_state.greet_events.append(f"{datetime.now().strftime('%H:%M:%S')} — Đã chào {name} ({cid})")
    # No immediate reset when absent: the time cooldown ensures a returning customer is greeted
    # only after the configured interval has elapsed.


# -------------------- APP UI --------------------
st.title("☕ Camera AI — Nhận diện và quản lý khách hàng")
st.caption("Bản chức năng cốt lõi: nhận diện khách quen, chào bằng giọng nói và đăng ký UNKNOWN có xác nhận của nhân viên.")

try:
    yolo_model, yunet_model, face_app = load_models()
except Exception as exc:
    st.error(f"Không tải được mô hình: {exc}")
    st.info("Kiểm tra các tệp trong thư mục models/ và chạy ứng dụng từ thư mục dự án.")
    st.stop()

customers = load_customers()
embeddings = load_embedding_store()

with st.sidebar:
    st.header("Cấu hình")
    st.write(f"Ngưỡng khớp embedding: **{MATCH_THRESHOLD:.2f}**")
    st.write(f"Thời gian chờ chào lại: **{RETURN_GREETING_SECONDS} giây**")
    st.write("TTS: Windows ngoại tuyến (pyttsx3)")
    page = st.radio("Chọn chức năng", [
        "Camera / Tải ảnh-video",
        "Đăng ký khách UNKNOWN",
        "Quản lý khách hàng",
        "Lịch sử nhận diện",
        "Kiểm tra giọng đọc",
    ])

if page == "Camera / Tải ảnh-video":
    st.subheader("Kiểm thử bằng ảnh hoặc video")
    upload = st.file_uploader("Chọn ảnh hoặc video", type=["jpg", "jpeg", "png", "bmp", "mp4", "avi", "mov", "mkv"])
    if upload:
        suffix = Path(upload.name).suffix.lower()
        if suffix in [".jpg", ".jpeg", ".png", ".bmp"]:
            file_bytes = np.frombuffer(upload.getvalue(), np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Không đọc được ảnh.")
            else:
                processed, stats = process_frame(image, yolo_model, yunet_model, face_app, embeddings, customers)
                st.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), caption="Kết quả nhận diện", use_container_width=True)
                c1, c2, c3 = st.columns(3)
                c1.metric("Người (YOLO)", stats["person_count"])
                c2.metric("Mặt (InsightFace)", len(stats["faces"]))
                c3.metric("Mặt (YuNet)", stats["yunet_count"])
                maybe_greet(stats["faces"], customers)
                if any(f["customer_id"] == "UNKNOWN" for f in stats["faces"]):
                    st.warning("Có khuôn mặt UNKNOWN. Chuyển sang mục 'Đăng ký khách UNKNOWN' để nhân viên đăng ký thủ công.")
                if stats["faces"]:
                    st.dataframe([{
                        "Mã khách": f["customer_id"],
                        "Tên": f["name"] or ("Chưa đăng ký" if f["customer_id"] == "UNKNOWN" else f["customer_id"]),
                        "Độ tương đồng": round(f["score"], 3),
                    } for f in stats["faces"]], use_container_width=True)
        else:
            temp_in = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            temp_in.write(upload.getvalue())
            temp_in.close()
            cap = cv2.VideoCapture(temp_in.name)
            if not cap.isOpened():
                st.error("Không mở được video.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 0 or fps > 120:
                    fps = 20.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                output_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                progress = st.progress(0)
                status = st.empty()
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                frame_index = 0
                known_seen = {}
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    processed, stats = process_frame(frame, yolo_model, yunet_model, face_app, embeddings, customers)
                    writer.write(processed)
                    for face in stats["faces"]:
                        if face["customer_id"] != "UNKNOWN":
                            known_seen[face["customer_id"]] = face["name"]
                    frame_index += 1
                    if frame_index % 5 == 0:
                        progress.progress(min(frame_index / total, 1.0))
                        status.write(f"Đang xử lý khung hình {frame_index}/{total}…")
                cap.release()
                writer.release()
                progress.progress(1.0)
                status.success(f"Hoàn tất. Đã xử lý {frame_index} khung hình.")
                st.video(output_path)
                with open(output_path, "rb") as f:
                    st.download_button("Tải video kết quả", f, file_name="camera_ai_output.mp4", mime="video/mp4")
                if known_seen:
                    st.write("Khách quen phát hiện được trong video:")
                    st.write(", ".join([f"{name or cid} ({cid})" for cid, name in known_seen.items()]))
                st.caption("Video tải lên được xử lý để hiển thị khung nhận diện. Để tránh phát lời chào lặp liên tục theo từng khung hình, lời chào tự động chỉ chạy trong chế độ ảnh và webcam trực tiếp.")
            cap.release()
            try:
                os.unlink(temp_in.name)
            except OSError:
                pass

elif page == "Đăng ký khách UNKNOWN":
    st.subheader("Đăng ký khách mới")
    st.info("UNKNOWN không được tự động lưu. Nhân viên cần xác nhận và cung cấp ảnh khuôn mặt rõ ràng.")
    with st.form("register_customer_form"):
        customer_id = st.text_input("Mã khách hàng", placeholder="Ví dụ: KH004")
        name = st.text_input("Họ và tên")
        phone = st.text_input("Số điện thoại (không bắt buộc)")
        note = st.text_area("Ghi chú (không bắt buộc)")
        photo = st.file_uploader("Ảnh khuôn mặt khách", type=["jpg", "jpeg", "png"], key="register_face_photo")
        submitted = st.form_submit_button("Đăng ký khách hàng")
    if submitted:
        customer_id = customer_id.strip().upper()
        name = name.strip()
        phone = phone.strip()
        if not customer_id or not name:
            st.error("Vui lòng nhập mã khách hàng và họ tên.")
        elif customer_id == "UNKNOWN":
            st.error("UNKNOWN là nhãn nhận diện, không được dùng làm mã khách hàng.")
        elif customer_id in customers or customer_id in embeddings:
            st.error("Mã khách hàng đã tồn tại. Hãy nhập mã khác.")
        elif photo is None:
            st.error("Vui lòng tải ảnh khuôn mặt để tạo embedding.")
        else:
            data = np.frombuffer(photo.getvalue(), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if image is None:
                st.error("Không đọc được ảnh đã tải lên.")
            else:
                embedding, error = get_face_embedding_from_image(image, face_app)
                if error:
                    st.error(error)
                else:
                    embeddings[customer_id] = embedding
                    save_embedding_store(embeddings)
                    customers[customer_id] = {
                        "customer_id": customer_id,
                        "name": name,
                        "phone": phone,
                        "note": note.strip(),
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    save_customers(customers)
                    append_history("customer_registered", customer_id, name, detail="Đăng ký thủ công qua ảnh")
                    st.success(f"Đã đăng ký {name} ({customer_id}). Embedding được lưu cục bộ.")
                    st.rerun()

elif page == "Quản lý khách hàng":
    st.subheader("Danh sách khách hàng")
    if not customers:
        st.info("Chưa có khách hàng. Hãy vào mục 'Đăng ký khách UNKNOWN'.")
    else:
        rows = []
        for cid, info in customers.items():
            rows.append({
                "Mã khách": cid,
                "Họ tên": info.get("name", "") or "Chưa cập nhật",
                "Số điện thoại": info.get("phone", ""),
                "Ngày tạo": info.get("created_at", ""),
                "Ghi chú": info.get("note", ""),
                "Có embedding": "Có" if cid in embeddings else "Không",
            })
        st.dataframe(rows, use_container_width=True)
        st.divider()
        st.markdown("#### Cập nhật thông tin khách hàng")
        selected_id = st.selectbox("Chọn khách hàng", list(customers.keys()))
        current = customers[selected_id]
        with st.form("edit_customer_form"):
            edit_name = st.text_input("Họ tên", value=current.get("name", ""))
            edit_phone = st.text_input("Số điện thoại", value=current.get("phone", ""))
            edit_note = st.text_area("Ghi chú", value=current.get("note", ""))
            save_edit = st.form_submit_button("Lưu thay đổi")
        if save_edit:
            customers[selected_id]["name"] = edit_name.strip()
            customers[selected_id]["phone"] = edit_phone.strip()
            customers[selected_id]["note"] = edit_note.strip()
            save_customers(customers)
            append_history("customer_updated", selected_id, edit_name.strip())
            st.success("Đã cập nhật thông tin khách hàng.")
            st.rerun()
        st.divider()
        st.markdown("#### Xóa khách hàng")
        st.warning("Xóa sẽ loại khách khỏi danh sách nhận diện hiện tại. Tệp embedding gốc customer_embeddings_v2.npz không bị sửa.")
        confirm_delete = st.checkbox(f"Tôi xác nhận xóa {selected_id}")
        if st.button("Xóa khách hàng đã chọn", disabled=not confirm_delete):
            customers.pop(selected_id, None)
            embeddings.pop(selected_id, None)
            save_customers(customers)
            save_embedding_store(embeddings)
            append_history("customer_deleted", selected_id, current.get("name", ""))
            st.success("Đã xóa khách hàng.")
            st.rerun()

elif page == "Lịch sử nhận diện":
    st.subheader("Lịch sử hoạt động")
    records = []
    if HISTORY_PATH.exists():
        for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines()[-500:]:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if records:
        st.dataframe(list(reversed(records)), use_container_width=True)
    else:
        st.info("Chưa có lịch sử. Lời chào, đăng ký, cập nhật và xóa khách hàng sẽ được ghi tại đây.")

elif page == "Kiểm tra giọng đọc":
    st.subheader("Kiểm tra TTS Windows")
    st.write("Ứng dụng dùng pyttsx3/SAPI của Windows, không cần gọi dịch vụ đám mây.")
    if st.button("Phát thử lời chào tiếng Việt"):
        if speak_greeting("quý khách"):
            st.success("Đã gửi câu chào tới bộ đọc Windows. Âm thanh phát trên máy đang chạy ứng dụng.")
    if st.button("Liệt kê giọng đọc Windows"):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            voices = engine.getProperty("voices") or []
            if not voices:
                st.warning("Windows không trả về giọng đọc nào.")
            else:
                st.write([{"Tên": v.name, "ID": v.id} for v in voices])
        except Exception as exc:
            st.error(f"Không đọc được danh sách giọng: {exc}")

st.divider()
st.caption("Lưu ý: nhận diện khuôn mặt có thể nhầm trong ảnh mờ, góc nghiêng hoặc bị che khuất. Nhân viên cần xác nhận trước khi lưu khách mới.")
