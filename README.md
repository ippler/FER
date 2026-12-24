# FER / STUDIO — Web redesign

A responsive browser interface for the original [ippler/FER](https://github.com/ippler/FER) facial-expression CNN. Designed for iPhone Safari and desktop Safari/Chrome.

## Features
- Live camera preview; a still frame is sent only after the user presses **识别此刻**.
- JPG/PNG upload, seven-class score distribution, and a clear no-face state.
- Flask API and TensorFlow 1.x-compatible inference graph.
- Docker build downloads the original checkpoint and verifies exact Git blob hashes. It never substitutes random weights or fabricated scores.

## Model and limitations
Seven FER2013 labels: angry, disgusted, fearful, happy, sad, surprised, neutral. Preprocessing follows the source project's grayscale 48×48 bicubic resize and pixel scaling. The upstream README reports approximately 65% FER2013 test accuracy; this is not a reliable measurement of a person's actual emotional state. Do not use outputs for medical, psychological, employment, or other consequential decisions.

**Verification note:** checkpoint restoration and end-to-end inference must be verified in the deployment environment. A healthy web process alone does not prove model inference works.

## Run locally
Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_model.py
python app.py
```

Open http://localhost:5000. Camera access requires HTTPS in normal mobile browser contexts; localhost is generally treated as secure for development.

## Deploy on Render
Connect this repository and deploy branch `fer-web-redesign` as a Docker Web Service. Docker downloads and verifies the checkpoint. The `/health` endpoint reports `model_ready: true` only when TensorFlow can locate the checkpoint index file. Actual inference still requires a real-image test.

## API
`POST /api/predict` with multipart form field `image`. Returns the dominant label, confidence, seven scores and face bounding box. No face returns HTTP 422; model unavailable returns HTTP 503.

## Privacy
The browser sends a captured frame only after an explicit capture or image-upload action. The app does not persist uploaded image files. Hosting providers may retain operational logs under their own policies.

## License
This is a modified version of a GPL-3.0 project. See the upstream [GPL-3.0 license](https://github.com/ippler/FER/blob/master/LICENSE). Preserve the upstream copyright and license notices when redistributing.
