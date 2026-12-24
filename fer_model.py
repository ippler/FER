"""Inference adapter matching the original ippler/FER TensorFlow CNN."""
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

# Match the original TF1 graph and variable creation order for checkpoint restore.
tf.compat.v1.disable_eager_execution()
EMOTIONS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]
LABELS = {"angry": "愤怒", "disgusted": "厌恶", "fearful": "恐惧", "happy": "开心", "sad": "悲伤", "surprised": "惊讶", "neutral": "中性"}


def _weight(shape):
    return tf.Variable(tf.compat.v1.truncated_normal(shape, stddev=0.1))


def _bias(shape):
    return tf.Variable(tf.constant(0.1, shape=shape))


def _network(x):
    image = tf.reshape(x, [-1, 48, 48, 1])
    w1, b1 = _weight([5, 5, 1, 64]), _bias([64])
    conv1 = tf.nn.relu(tf.nn.conv2d(image, w1, strides=[1, 1, 1, 1], padding="SAME") + b1)
    pool1 = tf.nn.max_pool(conv1, ksize=[1, 3, 3, 1], strides=[1, 2, 2, 1], padding="SAME")
    norm1 = tf.nn.local_response_normalization(pool1, depth_radius=4, bias=1.0, alpha=0.001 / 9.0, beta=0.75)

    w2, b2 = _weight([3, 3, 64, 64]), _bias([64])
    conv2 = tf.nn.relu(tf.nn.conv2d(norm1, w2, strides=[1, 1, 1, 1], padding="SAME") + b2)
    norm2 = tf.nn.local_response_normalization(conv2, depth_radius=4, bias=1.0, alpha=0.001 / 9.0, beta=0.75)
    pool2 = tf.nn.max_pool(norm2, ksize=[1, 3, 3, 1], strides=[1, 2, 2, 1], padding="SAME")

    flat = tf.reshape(pool2, [-1, 12 * 12 * 64])
    w3, b3 = _weight([12 * 12 * 64, 384]), _bias([384])
    fc1 = tf.nn.relu(tf.matmul(flat, w3) + b3)
    w4, b4 = _weight([384, 192]), _bias([192])
    fc2 = tf.matmul(fc1, w4) + b4
    w5, b5 = _weight([192, 7]), _bias([7])
    return tf.matmul(fc2, w5) + b5


class FERModel:
    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.graph = tf.Graph()
        with self.graph.as_default():
            self.x = tf.compat.v1.placeholder(tf.float32, [None, 2304])
            self.probs = tf.nn.softmax(_network(self.x))
            self.saver = tf.compat.v1.train.Saver()
            checkpoint = tf.train.latest_checkpoint(str(self.checkpoint_dir))
            if not checkpoint:
                raise FileNotFoundError(f"No TensorFlow checkpoint in {self.checkpoint_dir}")
            self.session = tf.compat.v1.Session(graph=self.graph)
            self.saver.restore(self.session, checkpoint)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_detector = cv2.CascadeClassifier(cascade_path)
        if self.face_detector.empty():
            raise RuntimeError("OpenCV Haar face detector could not be loaded")

    def predict(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
        # Crop the detected face using standard (x, y, width, height) coordinates.
        face = gray[y:y + h, x:x + w]
        face48 = cv2.resize(face, (48, 48), interpolation=cv2.INTER_CUBIC)
        tensor = face48.astype(np.float32).reshape(1, 2304) / 255.0
        scores = self.session.run(self.probs, feed_dict={self.x: tensor})[0]
        ranked = sorted(
            [{"key": key, "label": LABELS[key], "score": round(float(scores[i]) * 100, 1)}
             for i, key in enumerate(EMOTIONS)],
            key=lambda item: item["score"], reverse=True,
        )
        return {
            "emotion": ranked[0]["key"], "label": ranked[0]["label"],
            "confidence": ranked[0]["score"], "emotions": ranked,
            "face": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
        }

    def close(self):
        self.session.close()
