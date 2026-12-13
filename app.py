from pathlib import Path
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from train import CLASSES, OUT

st.set_page_config(page_title='CNN Image Classifier', page_icon='🖼️')
st.title('CNN Image Classifier')
st.write('CIFAR-10 | Deep learning image recognition')

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(OUT / 'cnn.keras')

if not (OUT / 'cnn.keras').exists():
    st.warning('Train the model first using python train.py, then reload this page.')
    st.stop()
model = load_model()
file = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png'])
if file:
    try:
        img = Image.open(file).convert('RGB')
        st.image(img, width=300)
        pixels = np.asarray(img.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        scores = model.predict(pixels[None, ...], verbose=0)[0]
        idx = int(np.argmax(scores))
        st.success(f'Prediction: {CLASSES[idx]} ({scores[idx]:.1%} confidence)')
        st.bar_chart(dict(zip(CLASSES, map(float, scores))))
    except (OSError, ValueError) as exc:
        st.error(f'Unable to process image: {exc}')
st.caption('Predictions are limited to the ten CIFAR-10 classes.')
if (OUT / 'metrics.json').exists():
    metrics = json.loads((OUT / 'metrics.json').read_text())
    st.metric('Test accuracy', f"{metrics['test_accuracy']:.2%}")
for name in ['training_curves.png', 'confusion_matrix.png']:
    if (OUT / name).exists():
        st.image(str(OUT / name))
if (OUT / 'classification_report.txt').exists():
    st.code((OUT / 'classification_report.txt').read_text(), language=None)
