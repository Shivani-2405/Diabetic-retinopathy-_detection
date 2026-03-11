
import tensorflow as tf
import pandas as pd
import os

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------
# SETTINGS
# ----------------------------
IMG_SIZE = (224,224)
BATCH_SIZE = 16
EPOCHS = 10

IMAGE_FOLDER = "train_images/train_images"  # folder containing images

# ----------------------------
# LOAD CSV
# ----------------------------
df = pd.read_csv("train_1.csv")

# convert labels to string
df["diagnosis"] = df["diagnosis"].astype(str)

print("Dataset preview:")
print(df.head())

# convert id_code to image filename
df["filename"] = df["id_code"] + ".png"

# ----------------------------
# IMAGE GENERATOR
# ----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_dataframe(
    dataframe=df,
    directory=IMAGE_FOLDER,
    x_col="filename",
    y_col="diagnosis",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_data = datagen.flow_from_dataframe(
    dataframe=df,
    directory=IMAGE_FOLDER,
    x_col="filename",
    y_col="diagnosis",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# ----------------------------
# LOAD RESNET50
# ----------------------------
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

for layer in base_model.layers:
    layer.trainable = False

# ----------------------------
# CUSTOM HEAD
# ----------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

predictions = Dense(5, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=predictions)

# ----------------------------
# COMPILE
# ----------------------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------
# TRAIN
# ----------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

# ----------------------------
# SAVE MODEL
# ----------------------------
# Train the model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Save the trained model
model.save("retina_model.h5")

print("Training complete. Model saved as retina_model.h5")
