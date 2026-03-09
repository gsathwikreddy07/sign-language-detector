import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

# Load model
print("🔹 Loading trained model...")
model = tf.keras.models.load_model("sign_language_model.h5")

# Load label encoder
print("🔹 Loading label encoder...")
classes = np.load("classes.npy", allow_pickle=True)
print("✅ Labels loaded:", classes)

# Initialize Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

# Start webcam
cap = cv2.VideoCapture(0)
print("🎥 Press 'q' to quit")

pred_label_display = "Waiting..."
accuracy_display = ""

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # White box at bottom
    cv2.rectangle(frame, (0, h - 80), (w, h), (255, 255, 255), -1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        all_x, all_y = [], []
        landmarks = []

        for hand_landmarks in result.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                all_x.append(lm.x)
                all_y.append(lm.y)
                landmarks.append([lm.x, lm.y, lm.z])

        # Bounding box of both hands
        x_min, x_max = int(min(all_x) * w) - 20, int(max(all_x) * w) + 20
        y_min, y_max = int(min(all_y) * h) - 20, int(max(all_y) * h) + 20
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        # Normalize + flatten
        landmarks = np.array(landmarks).flatten()
        if landmarks.shape[0] < 63:
            landmarks = np.pad(landmarks, (0, 63 - landmarks.shape[0]))
        else:
            landmarks = landmarks[:63]

        landmarks = landmarks.reshape(1, -1)

        # Prediction
        prediction = model.predict(landmarks, verbose=0)
        pred_class = np.argmax(prediction)
        pred_label_display = classes[pred_class].upper()
        accuracy_display = f"{np.max(prediction) * 100:.1f}%"

    # ====== SHOW PREDICTION IN WHITE BOX ======
    cv2.putText(frame, f"Prediction: {pred_label_display}",
                (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 0), 2)

    cv2.putText(frame, f"Accuracy: {accuracy_display}",
                (20, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 0, 0), 2)

    cv2.imshow("Sign Language Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("🛑 Camera stopped.")
