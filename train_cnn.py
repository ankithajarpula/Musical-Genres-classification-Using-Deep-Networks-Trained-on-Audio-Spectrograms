"""Train a simple CNN on the dataset provided in ../dataset/
This script expects folders like dataset/<genre>/*.wav
It saves model to backend/saved_model/model.h5 and labels.txt

Note: On small machines training TensorFlow may be slow. This code is for demo purposes.
"""
import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from model_utils import audio_to_melspectrogram, prepare_input_for_model

DATA_DIR = os.path.join('..', 'dataset')
N_MELS = 64
DURATION = 3

X = []
Y = []
labels = []
for i, genre in enumerate(sorted(os.listdir(DATA_DIR))):
    gpath = os.path.join(DATA_DIR, genre)
    if not os.path.isdir(gpath):
        continue
    labels.append(genre)
    for fname in os.listdir(gpath):
        if not fname.lower().endswith(('.wav', '.mp3', '.flac', '.ogg')):
            continue
        path = os.path.join(gpath, fname)
        try:
            S = audio_to_melspectrogram(path, sr=22050, n_mels=N_MELS, duration=DURATION)
            S = prepare_input_for_model(S)
            X.append(S)
            Y.append(i)
        except Exception as e:
            print('Error processing', path, e)

X = np.array(X)
Y = np.array(Y)
Y = to_categorical(Y, num_classes=len(labels))

if len(X) == 0:
    raise SystemExit('No training data found — check the dataset folder')

X_train, X_val, y_train, y_val = train_test_split(X, Y, test_size=0.2, random_state=42)

input_shape = X_train.shape[1:]
model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=input_shape),
    MaxPooling2D((2,2)),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(len(labels), activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=15, batch_size=8)

os.makedirs('saved_model', exist_ok=True)
model.save('saved_model/model.h5')
with open('saved_model/labels.txt', 'w') as f:
    f.write('\n'.join(labels))
print('Saved model and labels to saved_model/')
