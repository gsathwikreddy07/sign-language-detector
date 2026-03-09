import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

print("🔹 Loading feature files...")
if not (os.path.exists("X.npy") and os.path.exists("y.npy")):
    raise ValueError("❌ No data found! Please run feature_extraction.py first.")

X = np.load("X.npy", allow_pickle=True)
y = np.load("y.npy", allow_pickle=True)

if len(X) == 0:
    raise ValueError("❌ No samples found in X.npy. Please check dataset or extraction step.")

print(f"✅ Loaded {len(X)} samples.")

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

model = Sequential([
    Dense(128, activation='relu', input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(y_categorical.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("🔹 Training model...")
history = model.fit(X_train, y_train, epochs=30, batch_size=8, validation_data=(X_test, y_test))

loss, acc = model.evaluate(X_test, y_test)
print(f"✅ Model accuracy: {acc*100:.2f}%")

model.save("sign_language_model.h5")
np.save("classes.npy", label_encoder.classes_)
print("✅ Model and labels saved.")
