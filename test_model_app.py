"""
Uji Model YOLO11n - Deteksi Kematangan Buah Sawit (TFLite)
============================================================
Cara pakai:
    1. Install dependency (sekali saja):
        pip install streamlit tensorflow opencv-python-headless pillow numpy

    2. Taruh file .tflite (mis. best_model.tflite) di folder yang sama
       dengan script ini (atau upload lewat UI nanti).

    3. Jalankan:
        streamlit run test_model_app.py

    4. Browser akan otomatis terbuka -- upload gambar buah, lihat hasil deteksi.
"""

import os
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# Interpreter TFLite: pakai ai-edge-litert (ringan, khusus inferensi) kalau ada;
# fallback ke tensorflow.lite kalau tidak (mis. saat dev lokal sudah install TF).
try:
    from ai_edge_litert.interpreter import Interpreter as TFLiteInterpreter
    _TFLITE_BACKEND = "ai_edge_litert"
except ImportError:
    from tensorflow.lite import Interpreter as TFLiteInterpreter
    _TFLITE_BACKEND = "tensorflow"

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ['Abnormal', 'Jangkos', 'masak', 'mengkal', 'mentah', 'overipe']

# Warna khas per kelas (RGB) -- konsisten tiap kali dijalankan
CLASS_COLORS = {
    'Abnormal': (220, 20, 60),    # merah
    'Jangkos':  (255, 140, 0),    # oranye tua
    'masak':    (34, 139, 34),    # hijau
    'mengkal':  (255, 215, 0),    # kuning
    'mentah':   (139, 90, 43),    # coklat
    'overipe':  (148, 0, 211),    # ungu
}

DEFAULT_MODEL_PATH = 'best_model.tflite'   # dicari otomatis di folder yang sama dgn script ini


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING / POSTPROCESSING (mengikuti konvensi export Ultralytics YOLO11)
# ─────────────────────────────────────────────────────────────────────────────
def letterbox(image, new_size, color=(114, 114, 114)):
    """Resize + pad gambar supaya jadi persegi new_size x new_size tanpa
    mengubah rasio aspek (sama seperti preprocessing YOLO saat training)."""
    h, w = image.shape[:2]
    r = min(new_size / h, new_size / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = new_size - new_unpad[0], new_size - new_unpad[1]
    dw, dh = dw / 2, dh / 2

    resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top)


def compute_iou_batch(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_box = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter
    return inter / (union + 1e-9)


def nms(boxes_xyxy, scores, iou_thres):
    """Non-Max Suppression sederhana, greedy, per daftar box+score satu kelas."""
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = compute_iou_batch(boxes_xyxy[i], boxes_xyxy[rest])
        order = rest[ious <= iou_thres]
    return keep


def run_inference(interpreter, image_bgr, conf_thres, iou_thres):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    imgsz = input_details[0]['shape'][2]   # (1, 3, H, W) -> ambil H

    img_lb, ratio, (dw, dh) = letterbox(image_bgr, imgsz)
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    img_chw = np.transpose(img_norm, (2, 0, 1))
    input_tensor = np.expand_dims(img_chw, axis=0)

    t0 = time.time()
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    infer_ms = (time.time() - t0) * 1000

    out = output[0].T                     # (num_boxes, 4+nc)
    boxes_xywh    = out[:, :4]
    class_scores  = out[:, 4:]
    class_ids     = np.argmax(class_scores, axis=1)
    confidences   = np.max(class_scores, axis=1)

    mask = confidences >= conf_thres
    boxes_xywh, class_ids, confidences = boxes_xywh[mask], class_ids[mask], confidences[mask]

    if len(boxes_xywh) == 0:
        return [], infer_ms

    x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

    # un-letterbox -> koordinat gambar ASLI
    x1 = (x1 - dw) / ratio
    y1 = (y1 - dh) / ratio
    x2 = (x2 - dw) / ratio
    y2 = (y2 - dh) / ratio

    H, W = image_bgr.shape[:2]
    x1 = np.clip(x1, 0, W); x2 = np.clip(x2, 0, W)
    y1 = np.clip(y1, 0, H); y2 = np.clip(y2, 0, H)
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    detections = []
    for c in np.unique(class_ids):
        idx = np.where(class_ids == c)[0]
        b, s = boxes_xyxy[idx], confidences[idx]
        keep = nms(b, s, iou_thres)
        for k in keep:
            detections.append({
                'box': tuple(b[k]),
                'class_id': int(c),
                'class_name': CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c),
                'confidence': float(s[k]),
            })

    detections.sort(key=lambda d: -d['confidence'])
    return detections, infer_ms


def draw_detections(image_rgb_pil, detections, line_width=4):
    img = image_rgb_pil.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=max(16, img.width // 60))
    except Exception:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det['box']
        color = CLASS_COLORS.get(det['class_name'], (255, 255, 255))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        label = f"{det['class_name']} {det['confidence']:.2f}"
        text_bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
        draw.rectangle([x1, max(0, y1 - th - 8), x1 + tw + 8, y1], fill=color)
        draw.text((x1 + 4, y1 - th - 6), label, fill=(255, 255, 255), font=font)

    return img


# ─────────────────────────────────────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Uji Model YOLO11n - Kematangan Sawit", layout="wide")
st.title("🌴 Uji Model YOLO11n — Deteksi Kematangan Buah Sawit")
st.caption("Upload model .tflite dan gambar buah untuk melihat hasil deteksi.")

with st.sidebar:
    st.header("⚙️ Pengaturan")

    uploaded_model = st.file_uploader("Model TFLite (.tflite)", type=["tflite"])
    model_bytes = None
    model_source_label = ""

    if uploaded_model is not None:
        model_bytes = uploaded_model.getvalue()
        model_source_label = f"Upload: {uploaded_model.name}"
    elif os.path.exists(DEFAULT_MODEL_PATH):
        with open(DEFAULT_MODEL_PATH, 'rb') as f:
            model_bytes = f.read()
        model_source_label = f"Otomatis: {DEFAULT_MODEL_PATH} (di folder script)"

    if model_source_label:
        st.success(f"Model aktif: {model_source_label}")
    else:
        st.warning("Belum ada model. Upload file .tflite di atas, atau taruh "
                    f"'{DEFAULT_MODEL_PATH}' di folder yang sama dengan script ini.")

    conf_thres = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou_thres  = st.slider("IoU threshold (NMS)", 0.05, 0.95, 0.45, 0.05)

    st.divider()
    st.caption("Kelas yang dikenali model:")
    for name, color in CLASS_COLORS.items():
        st.markdown(
            f"<span style='display:inline-block;width:12px;height:12px;"
            f"background-color:rgb{color};margin-right:6px;border-radius:2px;'></span>{name}",
            unsafe_allow_html=True,
        )


@st.cache_resource(show_spinner="Memuat model...")
def load_interpreter(model_bytes_cache_key):
    interpreter = TFLiteInterpreter(model_content=model_bytes_cache_key)
    interpreter.allocate_tensors()
    return interpreter


if model_bytes is None:
    st.info("⬅️ Upload model .tflite dulu di sidebar untuk mulai.")
    st.stop()

interpreter = load_interpreter(model_bytes)
input_shape = interpreter.get_input_details()[0]['shape']
st.sidebar.caption(f"Input model: {input_shape[2]}x{input_shape[3]} px  •  backend: {_TFLITE_BACKEND}")

uploaded_images = st.file_uploader(
    "Upload gambar buah (bisa lebih dari satu)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if not uploaded_images:
    st.info("Upload satu atau beberapa gambar buah untuk diuji.")
    st.stop()

for uploaded_img in uploaded_images:
    st.subheader(f"📷 {uploaded_img.name}")

    pil_img = Image.open(uploaded_img).convert("RGB")
    image_rgb = np.array(pil_img)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    detections, infer_ms = run_inference(interpreter, image_bgr, conf_thres, iou_thres)
    annotated = draw_detections(pil_img, detections)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(annotated, use_container_width=True)

    with col2:
        st.metric("Waktu inferensi", f"{infer_ms:.1f} ms")
        st.metric("Jumlah objek terdeteksi", len(detections))

        if detections:
            st.markdown("**Ringkasan per kelas:**")
            counts = {}
            for d in detections:
                counts[d['class_name']] = counts.get(d['class_name'], 0) + 1
            for name, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                st.write(f"- {name}: {cnt}")

            st.markdown("**Detail deteksi:**")
            st.dataframe(
                [{
                    'Kelas': d['class_name'],
                    'Confidence': f"{d['confidence']:.3f}",
                    'Box (x1,y1,x2,y2)': f"({d['box'][0]:.0f}, {d['box'][1]:.0f}, "
                                          f"{d['box'][2]:.0f}, {d['box'][3]:.0f})",
                } for d in detections],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("Tidak ada objek terdeteksi pada confidence threshold ini. "
                       "Coba turunkan confidence threshold di sidebar.")

    st.divider()
