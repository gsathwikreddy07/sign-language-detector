import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# ------------------ Load model & classes ------------------
print("🔹 Loading model...")
model = load_model("sign_language_model.h5")

print("🔹 Loading classes...")
classes = np.load("classes.npy", allow_pickle=True)
print("✅ Classes loaded:", classes)

# ------------------ MediaPipe Setup ------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True,
                       max_num_hands=1,
                       min_detection_confidence=0.5)

# ------------------ Read Image ------------------
image_path = input("Enter image path: ")

image = cv2.imread(image_path)
if image is None:
    print("❌ Invalid image path.")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
result = hands.process(image_rgb)

# ------------------ Hand Check ------------------
if not result.multi_hand_landmarks:
    print("❌ No hands detected.")
    exit()

# ------------------ Extract Landmarks (63 values) ------------------
hand_landmarks = result.multi_hand_landmarks[0]
landmarks = []

for lm in hand_landmarks.landmark:
    landmarks.extend([lm.x, lm.y, lm.z])

landmarks = np.array([landmarks])  # shape (1, 63)

# ------------------ Prediction ------------------
prediction = model.predict(landmarks)[0]
index = np.argmax(prediction)

predicted_letter = classes[index]
accuracy = prediction[index] * 100

# ------------------ Final Output ------------------
print("\n===============================")
print(f"✅ Predicted Letter : {predicted_letter}")
print(f"🎯 Accuracy         : {accuracy:.2f}%")
print("===============================\n")

# STOP PROGRAM — no image, no window
exit()
