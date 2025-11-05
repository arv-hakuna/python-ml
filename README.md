# Health Risk Prediction Model

This project contains a machine learning model that predicts health risk based on patient data.

## Prerequisites

Before running the script, you need to have Python and the following libraries installed:

- pandas
- scikit-learn

You can install the necessary libraries using pip:

```bash
pip install pandas scikit-learn
```

## Usage

To use the model, run the `health_risk_prediction.py` script from your terminal:

```bash
python health_risk_prediction.py
```

The script will load the `processed_health_data.csv` file, train the model, and print the model's accuracy.

## Model Details

The model is a `RandomForestClassifier` from the `scikit-learn` library. It's trained on a dataset of patient information to predict a `Health_Risk` score. The model achieved an accuracy of 94% on the test set.
