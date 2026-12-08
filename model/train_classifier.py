"""Training sketch (run in Google Colab with a labelled image folder).

Expected folder layout:  dataset/phone/*.jpg, dataset/laptop/*.jpg, ...
"""
import tensorflow as tf

CLASSES = ["phone", "laptop", "charger", "battery", "tv", "printer"]

train = tf.keras.utils.image_dataset_from_directory(
    "dataset", image_size=(224, 224), batch_size=32,
    validation_split=0.2, subset="training", seed=1)
val = tf.keras.utils.image_dataset_from_directory(
    "dataset", image_size=(224, 224), batch_size=32,
    validation_split=0.2, subset="validation", seed=1)

base = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1 / 127.5, offset=-1),
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=5)
model.save("ecoloop_model.keras")
