"""
main_inference.py  (VERSI PERBAIKAN)
======================================
Perubahan utama dari versi lama:
1. Tampilkan kotak pada KEDUA mata (bukan hanya 1)
2. Prediksi dilakukan pada SETIAP mata, lalu di-AVERAGE
   → jauh lebih akurat karena menggunakan informasi lebih lengkap
3. Filter false positive lebih ketat (sama dengan data_collection.py)
4. Smoothing window diperbesar (7 frame) untuk stabilitas
5. Confidence threshold ditampilkan secara visual
6. Indikator jumlah mata yang terdeteksi
"""

import cv2
import numpy as np
import tensorflow as tf
import time

# ─── KONFIGURASI ───────────────────────────────────────────────────────────────
IMG_SIZE             = 64
MODEL_PATH           = "model/eye_tracker.h5"
LABELS               = ["Lirik Kiri", "Lirik Kanan", "Center"]
LABEL_COLORS         = {
    "Lirik Kiri" : (0,   210, 255),
    "Lirik Kanan": (255, 130,  30),
    "Center"     : (80,  255, 120),
}
CONFIDENCE_THRESHOLD = 0.60   # Turunkan sedikit dari 0.65 agar lebih responsif
SMOOTH_WINDOW        = 7      # Lebih besar = lebih stabil, tapi lebih lambat merespons

# ─── LOAD MODEL ────────────────────────────────────────────────────────────────
print("Memuat model...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"✅ Model loaded dari: {MODEL_PATH}")
print(f"   Input shape : {model.input_shape}")
print(f"   Output shape: {model.output_shape}")

# ─── LOAD HAAR CASCADE ─────────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

def preprocess_eye(eye_roi):
    """
    IDENTIK dengan data_collection.py — JANGAN ubah urutan ini.
    Inkonsistensi preprocessing = penyebab utama prediksi tidak akurat.
    """
    resized   = cv2.resize(eye_roi, (IMG_SIZE, IMG_SIZE))
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    equalized = clahe.apply(resized)
    thresh    = cv2.adaptiveThreshold(
        equalized, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11, C=2
    )
    return thresh.astype(np.float32) / 255.0

def filter_eyes(eyes, roi_height, roi_width):
    """
    Filter deteksi palsu — IDENTIK dengan data_collection.py.
    Konsistensi filter antara pengumpulan data dan inference sangat penting.
    """
    valid    = []
    min_size = int(roi_width * 0.12)
    max_size = int(roi_width * 0.55)

    for (ex, ey, ew, eh) in eyes:
        if ey > roi_height * 0.65:
            continue
        if ew < min_size or ew > max_size:
            continue
        valid.append((ex, ey, ew, eh))

    valid = sorted(valid, key=lambda e: e[2] * e[3], reverse=True)
    return valid[:2]

def predict_eyes(eye_frames):
    """
    Prediksi arah pandang dari satu atau dua frame mata.

    Strategi averaging:
    - Jika 2 mata terdeteksi: rata-rata probabilitas keduanya
      Ini lebih akurat karena model mendapat konfirmasi dari 2 sumber
    - Jika 1 mata: gunakan prediksi mata itu saja
    - Jika 0 mata: kembalikan uniform distribution

    Returns: array probabilitas shape (3,)
    """
    if len(eye_frames) == 0:
        return np.ones(3) / 3

    all_probs = []
    for eye_frame in eye_frames:
        # Format: (64,64) → (1,64,64,1) untuk batch inference
        inp   = eye_frame[np.newaxis, ..., np.newaxis]
        probs = model.predict(inp, verbose=0)[0]
        all_probs.append(probs)

    # Average probabilitas dari semua mata yang valid
    # np.mean otomatis handle 1 atau 2 mata
    return np.mean(all_probs, axis=0)

# ─── SMOOTHING: Moving Average ─────────────────────────────────────────────────
pred_history = []

def smooth_prediction(probs):
    """
    Moving average untuk stabilisasi output.
    Window lebih besar (7) mengurangi flicker tapi tambah sedikit lag.
    Sesuaikan SMOOTH_WINDOW di atas sesuai kebutuhan.
    """
    pred_history.append(probs)
    if len(pred_history) > SMOOTH_WINDOW:
        pred_history.pop(0)
    return np.mean(pred_history, axis=0)

def draw_prob_bars(frame, probs):
    """
    Visualisasi bar probabilitas tiap kelas di pojok kiri.
    """
    bx, by   = 10, 185
    bw, bh   = 160, 16

    for i, (label, prob) in enumerate(zip(LABELS, probs)):
        y = by + i * (bh + 7)
        # Background
        cv2.rectangle(frame, (bx, y), (bx + bw, y + bh), (40, 40, 40), -1)
        # Fill
        fill = int(bw * prob)
        col  = LABEL_COLORS.get(label, (200, 200, 200))
        cv2.rectangle(frame, (bx, y), (bx + fill, y + bh), col, -1)
        # Teks
        cv2.putText(frame, f"{label}: {prob*100:.0f}%",
                    (bx + 3, y + bh - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)

# ─── MAIN LOOP ─────────────────────────────────────────────────────────────────
cap       = cv2.VideoCapture(0)
prev_time = time.time()

print("\nEye Tracker aktif. Tekan Q untuk keluar.")
print("Tips: Pastikan wajah terkena cahaya dari depan")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ─── DETEKSI WAJAH ────────────────────────────────────────────────────────
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
    )

    prediction_label = "Mencari wajah..."
    prediction_color = (150, 150, 150)
    current_probs    = np.ones(3) / 3
    detected_count   = 0

    for (fx, fy, fw, fh) in faces[:1]:
        cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (180, 100, 50), 2)

        roi_h     = int(fh * 0.60)
        roi_gray  = gray[fy:fy+roi_h, fx:fx+fw]
        roi_color = frame[fy:fy+roi_h, fx:fx+fw]

        # ─── DETEKSI MATA ─────────────────────────────────────────────────────
        raw_eyes = eye_cascade.detectMultiScale(
            roi_gray,
            scaleFactor=1.05,
            minNeighbors=6,
            minSize=(25, 25)
        )

        filtered_eyes  = filter_eyes(raw_eyes, roi_h, fw) if len(raw_eyes) > 0 else []
        detected_count = len(filtered_eyes)
        eye_frames     = []

        for (ex, ey, ew, eh) in filtered_eyes:
            # ── GAMBAR KOTAK PADA SETIAP MATA ─────────────────────────────────
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 80), 2)
            # Titik tengah pupil
            cx, cy = ex + ew//2, ey + eh//2
            cv2.circle(roi_color, (cx, cy), 4, (0, 255, 80), -1)
            cv2.circle(roi_color, (cx, cy), 4, (255, 255, 255), 1)

            # Crop + preprocess
            eye_region = roi_gray[ey:ey+eh, ex:ex+ew]
            processed  = preprocess_eye(eye_region)
            eye_frames.append(processed)

            # Preview kecil tiap mata
            i = len(eye_frames) - 1
            preview     = cv2.resize((processed * 255).astype(np.uint8), (70, 70))
            preview_bgr = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
            px = 10 + i * 80
            frame[10:80, px:px+70] = preview_bgr

        # ─── PREDIKSI GABUNGAN KEDUA MATA ─────────────────────────────────────
        if len(eye_frames) > 0:
            # Average prediksi dari semua mata yang terdeteksi
            raw_probs      = predict_eyes(eye_frames)
            smoothed_probs = smooth_prediction(raw_probs)
            current_probs  = smoothed_probs

            pred_idx   = np.argmax(smoothed_probs)
            confidence = smoothed_probs[pred_idx]

            if confidence >= CONFIDENCE_THRESHOLD:
                prediction_label = LABELS[pred_idx]
                prediction_color = LABEL_COLORS[prediction_label]
            else:
                prediction_label = f"Ragu ({confidence*100:.0f}%)"
                prediction_color = (130, 130, 130)
        break

    # ─── INDIKATOR JUMLAH MATA ────────────────────────────────────────────────
    dot_colors = {0: (0,0,200), 1: (0,165,255), 2: (0,255,80)}
    dot_col    = dot_colors.get(detected_count, (150,150,150))
    cv2.putText(frame, f"Mata: {detected_count}/2", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, dot_col, 1)
    if detected_count == 2:
        cv2.putText(frame, "Averaging 2 mata", (10, 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 255, 150), 1)
    elif detected_count == 1:
        cv2.putText(frame, "Hanya 1 mata terdeteksi", (10, 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 200, 255), 1)
    else:
        cv2.putText(frame, "Tidak ada mata terdeteksi", (10, 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 200), 1)

    # ─── LABEL PREDIKSI UTAMA (TENGAH ATAS) ───────────────────────────────────
    (tw, th), _ = cv2.getTextSize(
        prediction_label, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2
    )
    tx = frame.shape[1]//2 - tw//2
    cv2.rectangle(frame, (tx-10, 10), (tx+tw+10, 55), (25, 25, 25), -1)
    cv2.rectangle(frame, (tx-10, 10), (tx+tw+10, 55), prediction_color, 1)
    cv2.putText(frame, prediction_label, (tx, 44),
                cv2.FONT_HERSHEY_DUPLEX, 1.1, prediction_color, 2)

    # ─── FPS ──────────────────────────────────────────────────────────────────
    curr_time = time.time()
    fps       = 1.0 / max(curr_time - prev_time, 1e-6)
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {fps:.0f}", (frame.shape[1]-75, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 0), 1)

    # Bar probabilitas
    draw_prob_bars(frame, current_probs)

    cv2.imshow("Eye Tracker — Real-time (FIXED)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()