# Run this file in Google Colab after uploading this project folder and dataset to Google Drive.
from google.colab import drive
drive.mount("/content/drive")

from pathlib import Path
import subprocess, sys

# CHANGE THIS to the project folder path in your Google Drive.
PROJECT = Path("/content/drive/MyDrive/VehicleDamageProject")
# CHANGE THIS to the folder containing CarDD_COCO.
DATASET = PROJECT / "dataset" / "raw"

if not (PROJECT / "project.py").exists():
    raise FileNotFoundError("Upload the project folder, including project.py, to Google Drive.")
if not DATASET.exists():
    raise FileNotFoundError("Set DATASET to the folder containing CarDD_COCO.")

%pip install -q torch torchvision pandas numpy Pillow matplotlib scikit-learn

import os
os.chdir(PROJECT)

# Prepare crops and train with the Colab GPU.
subprocess.run([sys.executable, "project.py", "prepare", "--raw", str(DATASET)], check=True)
subprocess.run([sys.executable, "project.py", "train", "--epochs", "12", "--batch-size", "32"], check=True)
subprocess.run([sys.executable, "project.py", "evaluate"], check=True)

print("Training and evaluation complete. Model is in the project's models folder.")
