import cv2
import os
import numpy as np
import insightface
from insightface.app import FaceAnalysis
from numpy.linalg import norm
from datetime import timedelta

# --- Konfiguracja ---
REFERENCE_DIR = "images"
THRESHOLD = 1.23
OUTPUT_VIDEO_DIR = "output_camera"
INPUT_VIDEO_PATH = "input_video_short/29 04 17_11_01-s.mp4"

os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

def l2_normalize(x):
    return x / norm(x)

# Inicjalizacja modelu
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)

# Wczytanie referencyjnych embeddingów
reference_embeddings = []
for filename in os.listdir(REFERENCE_DIR):
    path = os.path.join(REFERENCE_DIR, filename)
    img = cv2.imread(path)
    name = os.path.splitext(filename)[0].capitalize()
    faces = app.get(img)
    if faces:
        emb = l2_normalize(faces[0].embedding)
        reference_embeddings.append((name, emb))
        print(f"[INFO] Dodano embedding: {name}")
    else:
        print(f"[WARNING] Nie wykryto twarzy w {filename}")

# Funkcja rozpoznawania
def recognize_person(emb, ref_list, threshold=THRESHOLD):
    best_match = None
    best_dist = float('inf')
    for name, ref_emb in ref_list:
        dist = norm(emb - ref_emb)
        if dist < threshold and dist < best_dist:
            best_match = name
            best_dist = dist
    return best_match, best_dist if best_match else None

# Logowanie do CSV
def log_recognition(log_file, person_name, timestamp, distance):
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"{timestamp},{person_name},{distance:.4f}\n")

# --- Obsługa filmu ---
cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Nie udało się otworzyć pliku {INPUT_VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Nazwa pliku wynikowego na podstawie wejściowego
base_name = os.path.splitext(os.path.basename(INPUT_VIDEO_PATH))[0]
output_video_path = os.path.join(OUTPUT_VIDEO_DIR, base_name + ".mp4")
output_log_path = os.path.join(OUTPUT_VIDEO_DIR, base_name + ".csv")

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

print(f"[INFO] Start przetwarzania: {INPUT_VIDEO_PATH}")

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    scaled_frame = cv2.resize(frame, None, fx=3.0, fy=3.0)
    faces = app.get(scaled_frame)

    # czas w nagraniu = klatka / fps
    video_time = timedelta(seconds=frame_idx / fps)
    timestamp_str = str(video_time).split(".")[0]  # HH:MM:SS

    for face in faces:
        emb = l2_normalize(face.embedding)
        name, dist = recognize_person(emb, reference_embeddings)

        if name:
            box = (face.bbox / 3.0).astype(int)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
            label = f"{name} ({dist:.2f})"
            cv2.putText(frame, label, (box[0], box[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            log_recognition(output_log_path, name, timestamp_str, dist)

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print(f"[DONE] Zapisano wideo: {output_video_path}")
print(f"[DONE] Zapisano log: {output_log_path}")
