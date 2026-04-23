import numpy as np
import librosa

def audio_to_melspectrogram(path, sr=22050, n_mels=128, duration=3):
    # Load with librosa (duration seconds)
    y, _ = librosa.load(path, sr=sr, mono=True, duration=duration)
    # pad if shorter
    if len(y) < sr * duration:
        y = np.pad(y, (0, max(0, sr*duration - len(y))))
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-9)
    return S_norm.astype(np.float32)

def prepare_input_for_model(S):
    S = np.expand_dims(S, -1)
    return S
