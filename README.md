# Flask Deep Learning Web App

A multi-page Flask web application that deploys deep learning models for two tasks:

- **Image Classifier** — Upload an image and get an ImageNet prediction using MobileNetV2
- **Color Recognizer** — Upload an image and extract the top 10 dominant colors (RGB or Hex)

---

## Features

- Real-time image classification powered by TensorFlow/Keras (MobileNetV2)
- Dominant color extraction with visual color swatches
- Drag-and-drop image upload interface
- Support for RGB and Hex color output formats
- Plug-and-play support for custom `.h5` Keras models

---

## Tech Stack

| Layer      | Technology                          |
|------------|-------------------------------------|
| Backend    | Python 3, Flask, gevent WSGI server |
| ML         | TensorFlow, Keras, MobileNetV2      |
| Image      | Pillow (PIL), NumPy                 |
| Frontend   | HTML, CSS, Vanilla JavaScript       |

---

## Prerequisites

- Python 3.8 or higher
- pip

---

## Installation & Running

### 1. Create and activate a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow may take a few minutes to install. GPU support requires CUDA drivers — the app works fine on CPU.

### 4. Run the application

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

---

## Pages

| Route      | Description                              |
|------------|------------------------------------------|
| `/`        | Image Classifier — upload and classify   |
| `/about/`  | Color Recognizer — extract top 10 colors |

---

## Project Structure

```
Flask-Web-App/
├── app.py                  # Main Flask application & ML inference logic
├── util.py                 # Utility functions (base64 ↔ PIL conversion)
├── requirements.txt        # Python dependencies
├── models/
│   └── README.md           # Instructions for adding custom models
├── static/
│   ├── main.js             # Frontend JS (drag-drop, API calls, preview)
│   ├── main.css            # Image classifier page styles
│   └── app.css             # Layout and navigation styles
└── templates/
    ├── base.html           # Base HTML template
    ├── index.html          # Image classifier page
    └── about.html          # Color recognizer page
```

---

## Using a Custom Trained Model

1. Save your Keras model as an `.h5` file:
   ```python
   model.save('models/my_model.h5')
   ```

2. In `app.py`, comment out the MobileNetV2 line and uncomment the custom model lines:
   ```python
   # Comment this out:
   # model = MobileNetV2(weights='imagenet')

   # Uncomment and update the path:
   MODEL_PATH = 'models/my_model.h5'
   model = load_model(MODEL_PATH)
   ```

3. Make sure your model expects 224×224 RGB input (or adjust `model_predict()` accordingly).

See [Keras Applications](https://keras.io/applications/) for other available pre-trained models.

---

## Notes

- Model weights are downloaded automatically on first run (~14 MB for MobileNetV2)
- Large images are automatically scaled down before color extraction
- The app uses gevent for production-ready async serving
