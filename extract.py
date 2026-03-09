import os
import cv2
import numpy as np
import mediapipe as mp

DATASET_DIR = "dataset"
X, y = [], []

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)

def extract_features_from_image(image_path, label):
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Could not read {image_path}")
        return
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            X.append(landmarks)
            y.append(label)

def extract_from_video(video_path, label):
    cap = cv2.VideoCapture(video_path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(frame_rgb)
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                X.append(landmarks)
                y.append(label)
    cap.release()

print("🔹 Extracting hand features...")
for folder in os.listdir(DATASET_DIR):
    folder_path = os.path.join(DATASET_DIR, folder)
    if not os.path.isdir(folder_path):
        continue
    label = folder.upper()
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        if file.lower().endswith(('.jpg', '.png', '.jpeg')):
            extract_features_from_image(file_path, label)
        elif file.lower().endswith(('.mp4', '.mov', '.avi')):
            extract_from_video(file_path, label)

np.save("X.npy", np.array(X))
np.save("y.npy", np.array(y))
print(f"✅ Saved {len(X)} samples across {len(set(y))} classes.")
