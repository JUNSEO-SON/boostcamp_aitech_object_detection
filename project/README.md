# Trash Object Detection Project

This project contains the code and resources for the Naver Boostcamp Object Detection competition.
We achieved 1st place on the private leaderboard for trash detection.

## Project Structure

- **`baseline/mmdetection/`**: The modified MMDetection library used for the project. Includes custom configurations under `projects/CO-DETR`.
- **`scripts/`**: Main training and utility scripts.
  - `train_codetr.py`: Training script for Co-DETR.
  - `train_codetr_pseudo.py`: Pseudo-labeling training script.
- **`notebooks/`**: Jupyter notebooks for various experiments, inference, and ensemble methods.
- **`results/`**: Visualization results such as confusion matrices.
- **`dataset/`**: Dataset directory (excluded from version control).
- **`sample_submission/`**: Sample submission files.

## Usage

### Training
To train the Co-DETR model, run the script from the project root:

```bash
python scripts/train_codetr.py
```

### Notebooks
The `notebooks/` directory contains experiments for different models (ConvNeXt, Faster R-CNN) and ensemble strategies (`ensemble_wbf_final.ipynb`).

## Requirements
Please refer to `requirements.txt` (or `baseline/requirements.txt`) for dependencies.
