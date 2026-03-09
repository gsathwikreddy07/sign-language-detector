# 🤟 Sign Language Recognition using AI/ML

A real-time **Sign Language Recognition** system that detects hand gestures from images, videos, or a live webcam feed and translates them into letters (A–Z) and special characters. Built with **MediaPipe** for hand landmark extraction, **TensorFlow/Keras** for deep learning classification, and **OpenCV** for computer vision.

---

## ✨ Features

- 🖐️ **Hand Landmark Detection** — Extracts 21 3D hand landmarks using Google MediaPipe
- 🧠 **Deep Learning Model** — Fully connected neural network built with TensorFlow/Keras
- 📸 **Image Prediction** — Predict sign language letters from static images
- 🎥 **Real-time Recognition** — Live webcam-based gesture recognition with on-screen predictions
- 📊 **Multi-class Classification** — Supports A–Z letters plus special signs (space, delete, nothing)

---

## 📂 Project Structure

```
AIML/
├── extract.py           # Extract hand landmarks from dataset images/videos
├── train.py             # Train the neural network model
├── predict.py           # Predict sign language from a single image
├── realtime.py          # Real-time webcam-based sign language recognition
├── requirements.txt     # Python dependencies
├── run.txt              # Quick reference for running scripts
├── LICENSE              # MIT License
├── README.md            # Project documentation
├── dataset/             # Training dataset (A-Z, del, nothing, space) — not tracked
└── asl_dataset/         # ASL dataset (a-z, 0-9 variants) — not tracked
```

> **Note:** Dataset folders, trained model files (`.h5`), extracted features (`.npy`), and virtual environments are excluded from version control via `.gitignore`.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.9+** (tested with Python 3.11 & 3.13)
- A webcam (for real-time recognition)
- A sign language image dataset (see [Dataset Setup](#-dataset-setup))

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/gsathwikreddy07/AIML.git
   cd AIML
   ```

2. **Create a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate       # macOS/Linux
   # venv\Scripts\activate        # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📁 Dataset Setup

The project expects a `dataset/` directory in the project root, organized by class labels:

```
dataset/
├── A/
│   ├── img1.jpg
│   ├── img2.png
│   └── ...
├── B/
│   └── ...
├── ...
├── Z/
│   └── ...
├── del/
├── nothing/
└── space/
```

Each subfolder should contain images (`.jpg`, `.png`, `.jpeg`) or videos (`.mp4`, `.mov`, `.avi`) of the corresponding sign language gesture. You can use publicly available ASL datasets such as:

- [ASL Alphabet (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- [Sign Language MNIST (Kaggle)](https://www.kaggle.com/datasets/datamunge/sign-language-mnist)

---

## 🏃 Usage

Run the scripts **in order** for the full pipeline:

### Step 1 — Extract Features
Extracts 3D hand landmarks from all images/videos in the `dataset/` folder:
```bash
python extract.py
```
This generates `X.npy` (features) and `y.npy` (labels).

### Step 2 — Train Model
Trains a Dense neural network on the extracted features:
```bash
python train.py
```
This saves `sign_language_model.h5` (trained model) and `classes.npy` (label mapping).

### Step 3 — Predict from Image
Predict a sign language letter from a single image:
```bash
python predict.py
```
You will be prompted to enter the path to an image file.

### Step 4 — Real-time Recognition
Launch the webcam for live sign language recognition:
```bash
python realtime.py
```
Press **`q`** to quit the webcam feed.

---

## 🏛️ Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Dataset Images │────▶│  MediaPipe   │────▶│  21 × 3 = 63   │
│  / Webcam Feed  │     │  Hand Detect │     │  Landmark Feats │
└─────────────────┘     └──────────────┘     └────────┬────────┘
                                                      │
                                                      ▼
                                            ┌─────────────────┐
                                            │  Dense(128,ReLU)│
                                            │  Dropout(0.3)   │
                                            │  Dense(64, ReLU)│
                                            │  Dense(N,Softmax)│
                                            └────────┬────────┘
                                                      │
                                                      ▼
                                            ┌─────────────────┐
                                            │ Predicted Letter│
                                            │  + Confidence % │
                                            └─────────────────┘
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **Python** | Core language |
| **TensorFlow / Keras** | Neural network training & inference |
| **MediaPipe** | Hand landmark detection |
| **OpenCV** | Image/video processing & webcam capture |
| **NumPy** | Numerical computations |
| **scikit-learn** | Label encoding & train/test split |

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📬 Contact

**G Sathwik Reddy** — [GitHub](https://github.com/gsathwikreddy07)

---

<p align="center">
  Made with ❤️ for accessible communication
</p>
