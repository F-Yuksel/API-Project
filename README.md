# API-Project
The API Project of Justin Meurs (s3347931) and Faruk Yüksel (s3343766) about investigating deepfake detection under degraded conditions. The tests and training was done on a laptop with an RTX 3060(6GB VRAM), 16GB of RAM and an AMD 5900HX.

Make sure to run this command to install the CUDA version of Torch if applicable to your sytem: \
"pip3 install torch --index-url https://download.pytorch.org/whl/cu132" \
Once the CUDA version of Torch is installed, installed the other requirements via "pip install -r requirements.txt"
Check that the GPU is found by running: "python -c "import torch; print(torch.cuda.is_available())""

On windows, FFmpeg can be isntalled with "winget install ffmpeg"

Download "LA.zip" from "https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45" and unzip. Set the correct folder in the "preprocessing.py" file

First run "python preprocessing.py". This copies the files from the LA folder to the Data/ folder and adds the degradations.

Then run "python finetune.py". This retrains the model on the different degradations.

Finally run "python Main.py". This scores each model on all the degredations.

spectrograms.py can be used to generate the spectrograms used in the paper. Make sure to edit the filepath.

It should also be noted that the following files from the original AASIST repository were used: \
["AASIST-L.pth", "AASIST.pth", "AASIST.py", "RawNet2Spoof.py", "RawNetGatSpoofST.py", "AASIST.conf", "data_utils.py", "evaluation.py"] \
These files are needed to run the AASIST model for our experiments. The original repository can be found here: "https://github.com/clovaai/aasist". \
The original paper proposing the model can be found here: "https://arxiv.org/abs/2110.01200"
