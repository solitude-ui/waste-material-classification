# Waste Material Classification

A smart-city web application that identifies the material type of an uploaded waste image and recommends a suitable bin. It is built with TensorFlow/Keras and Streamlit.

## Features

- Upload JPG, JPEG, or PNG images
- Predict cardboard, glass, metal, paper, plastic, or trash
- Display prediction confidence and category probabilities
- Provide basic recycling or general-waste guidance

## Project structure

```text
app.py                              # Streamlit application
class_names.json                    # Class labels used by the application
requirements.txt                    # Python dependencies
models/mobilenetv2_waste.keras      # MobileNetV2 model
models/waste_cnn_best.keras         # Custom CNN model from notebook experiments
Waste_Material_Classification.ipynb # Dataset preparation, training, and evaluation
```

## Prerequisites

- Python 3.10, 3.11, or 3.12
- `pip`
- A web browser
- Jupyter Notebook or JupyterLab for the optional training notebook

Python 3.11 is recommended for the broadest TensorFlow compatibility.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/solitude-ui/waste-material-classification.git
cd waste-material-classification
```

### 2. Create a virtual environment

**Linux/macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the application

From the repository root:

```bash
streamlit run app.py
```

Open the local URL displayed by Streamlit, usually `http://localhost:8501`.

Keep the terminal open while using the application.

## Using the app

1. Open **Predict** in the sidebar.
2. Upload a JPG, JPEG, or PNG waste image.
3. Review the predicted category, confidence, bin guidance, and probability chart.
4. Predictions below 60% confidence are marked as uncertain.

The result is a general recommendation. Local recycling rules may differ.

## Training notebook

`Waste_Material_Classification.ipynb` contains the project data preparation, baseline model, MobileNetV2 training, and evaluation workflow.

The notebook was originally prepared for Google Colab and contains Google Drive paths and uploaded-dataset references. Update those paths before running it locally.

To open it with Jupyter:

```bash
python -m pip install jupyter
jupyter notebook Waste_Material_Classification.ipynb
```

## Troubleshooting

### TensorFlow cannot be installed

Check your Python and `pip` versions:

```bash
python --version
python -m pip --version
```

If needed, recreate the virtual environment with Python 3.11.

### Port 8501 is already in use

```bash
streamlit run app.py --server.port 8502
```

### Model loading fails

Run the app from the repository root and confirm that `models/mobilenetv2_waste.keras` exists.
