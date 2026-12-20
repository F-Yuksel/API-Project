"""The script used to generate the spectrograms used in the presentation"""

import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

files = [f'C:/Users/justi/Downloads/LA/aasist/Data/degraded_demo/LA_T_1726677_{x}.wav' for x in ['clean', 'mp3_16kbps_harshest', 'mp3_64kbps_mildest', 'noise_5dB_harshest', 'noise_20dB_mildest']]
for file in files:
    y, sr = librosa.load(file)
    D = librosa.stft(y) # STFT of y
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    plt.figure()
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='hz')
    plt.colorbar()
    plt.show()