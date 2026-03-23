# TV Show, Movie Genre Prediction

## Overview

This project focuses on predicting the genres of TV shows and movies using a multi-label classification approach. Since a single show, movie can belong to multiple genres, the problem is handled using multi-output models.

The code is written in a modular way by separating preprocessing, encoding, training, evaluation, and explainability into different files.

## How to Run

1. Install the required libraries:

pip install -r requirements.txt

2. Run the main script:

jupyter notebook main.ipynb

Make sure the dataset file `tv-shows.csv` is present in the same directory.

## Approach

### Data Preprocessing

* Missing values in columns like director, cast, and country are filled with "Unknown"
* Rows with missing values in important columns are removed
* New features are created such as:

  * days since the content was added
  * age of the movie/show
  * duration-based features
  * title and description length

### Encoding and Splitting

* The `listed_in` column is converted into multiple labels using MultiLabelBinarizer
* Categorical features are converted using one-hot encoding
* Data is split into training and testing sets
* Numerical features are scaled

### Model Training

Two models are used:

* Logistic Regression
* Random Forest

Both are wrapped inside MultiOutputClassifier to support multi-label prediction.

### Evaluation

The models are evaluated using:

* Accuracy
* F1 score (micro)
* ROC-AUC score
* Classification report

### Explainability

* Feature importance is taken from Random Forest
* SHAP is used to understand the impact of features on predictions

## Project Structure

project/
├── main.ipynb
├── data_preprocessing.py
├── encoding_split.py
├── model_training.py
├── evaluation.py
├── explainability.py
├── requirements.txt
├── README.md
├── data/
│   └── tv-shows.csv
└── reports/
    └── Model_Evaluation_Explainability_Report.pptx

All the Python files should be in the same folder as `main.ipynb` so that imports work properly.

## Notes

* The pipeline runs end-to-end from preprocessing to evaluation using `main.ipynb`
* No manual steps are required once the dataset is in place

