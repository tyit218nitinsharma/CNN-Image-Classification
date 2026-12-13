from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from model import build_model

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
OUT = Path(__file__).resolve().parent / 'outputs'


def main():
    tf.keras.utils.set_random_seed(42)
    OUT.mkdir(exist_ok=True)
    (x, y), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y, y_test = y.ravel(), y_test.ravel()
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.1, stratify=y, random_state=42)
    model = build_model()
    model.summary()
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, start_from_epoch=10, restore_best_weights=True),
                 tf.keras.callbacks.CSVLogger(str(OUT / 'training_log.csv'))]
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=25, batch_size=128, callbacks=callbacks)
    model.save(OUT / 'cnn.keras')
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    predicted = np.argmax(model.predict(x_test, batch_size=128), axis=1)
    report = classification_report(y_test, predicted, labels=list(range(10)), target_names=CLASSES, zero_division=0)
    print(report)
    print(f'Test accuracy: {accuracy:.2%}')
    (OUT / 'classification_report.txt').write_text(report, encoding='utf-8')
    (OUT / 'metrics.json').write_text(json.dumps({'test_loss': loss, 'test_accuracy': accuracy, 'epochs_completed': len(history.epoch)}, indent=2))
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, labels=list(range(10)), display_labels=CLASSES, xticks_rotation=45, ax=ax, cmap='Blues')
    fig.tight_layout(); fig.savefig(OUT / 'confusion_matrix.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ['accuracy', 'loss']):
        ax.plot(range(1, len(history.epoch)+1), history.history[metric], label='Training')
        ax.plot(range(1, len(history.epoch)+1), history.history['val_'+metric], label='Validation')
        ax.set(xlabel='Epoch', title=metric.title()); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'training_curves.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
