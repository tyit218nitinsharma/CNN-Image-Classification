import tensorflow as tf
from tensorflow.keras import layers, regularizers


def build_model():
    model = tf.keras.Sequential([
        layers.Input((32, 32, 3)),
        layers.RandomFlip('horizontal'),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
        layers.Rescaling(1 / 255),
    ])
    for filters in (32, 64, 128):
        model.add(layers.Conv2D(filters, 3, padding='same', kernel_regularizer=regularizers.l2(1e-4)))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation('relu'))
        model.add(layers.MaxPooling2D())
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(10, activation='softmax'))
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
