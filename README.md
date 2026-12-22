# Deep Learning-Based Vehicle Damage Detection for Automated Insurance Claim Assessment

## Project overview
This project uses the CarDD dataset and a ResNet18 transfer-learning model to classify vehicle damage categories from annotated damage-image crops.

The pipeline includes COCO annotation processing, image cropping, deep-learning training, test evaluation, confusion matrix, Grad-CAM visualization and a Streamlit interface.

**Important scope note:** This implementation is a damage-category image-classification prototype. It does not train a bounding-box object detector and does not calculate insurance repair costs.

## Dataset
Keep the original CarDD dataset inside the project folder. The preparation script searches for the `CarDD_COCO` directory and its `instances_*.json` annotation files.

## Setup in VS Code
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the pipeline
```powershell
python project.py prepare
python project.py train --epochs 8 --batch-size 16
python project.py evaluate
python project.py gradcam --image "path\to\vehicle_damage.jpg"
streamlit run app.py
```

## Outputs
- `dataset/processed_v2/` - generated annotated damage crops
- `models/vehicle_damage_resnet18.pth` - trained model
- `outputs/confusion_matrix.png` - confusion matrix
- `outputs/training_history.csv` - training history
- `outputs/gradcam_result.png` - Grad-CAM visualization
- `reports/classification_report.csv` - precision, recall and F1-score
- `reports/evaluation_summary.txt` - test evaluation summary

## Google Colab
Use `colab_train.py` after placing the extracted dataset in Google Drive. Change the dataset path in that file to the actual Drive folder.
## Trained Model

[Download Vehicle Damage ResNet18 Model](https://drive.google.com/file/d/1XviND5FNBvPTxYyaOk98l4QtjCdKjCS1/view?usp=sharing)
