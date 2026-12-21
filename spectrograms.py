"""The script used to generate the spectrograms used in the presentation and paper"""

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

files = ["Edit this to the files you want"]
for file in files:
    y, sr = librosa.load(file)
    D = librosa.stft(y) # STFT of y
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    plt.figure()
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar()
    plt.show()