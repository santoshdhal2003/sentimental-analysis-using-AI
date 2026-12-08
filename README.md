# Sentiment and Emotion Analysis Using AI

A machine-learning project that predicts **sentiment** and **emotion**
from text. The project uses two separate datasets and two TF-IDF +
Logistic Regression pipelines, with the trained model files saved as
`.pkl` files in a single folder.

## Project Overview

This project contains two text-classification tasks:

1.  **Sentiment analysis** -- classifies text into the sentiment
    categories represented in the sentiment dataset (for example,
    positive, negative, or neutral, if those are the labels in your
    dataset).
2.  **Emotion analysis** -- predicts the emotion category represented in
    the emotion dataset (for example, joy, sadness, anger, fear, love,
    or surprise, if those are the labels in your dataset).

The exact output labels depend on the CSV files used to train the
models.

## Datasets

The project uses two CSV datasets:

  -----------------------------------------------------------------------
  Dataset                 Purpose                 Expected contents
  ----------------------- ----------------------- -----------------------
  `sentiment.csv`         Training the sentiment  Text samples and a
                          classifier              sentiment/target label

  `emotion.csv`           Training the emotion    Text samples and an
                          classifier              emotion/target label
  -----------------------------------------------------------------------

Each dataset should contain: - A **text column** containing sentences,
messages, or other text samples. - A **target/label column** containing
the correct sentiment or emotion for each sample.

> **Note:** Replace the example filenames and column names above with
> the actual names used in your project. Before training, check the CSV
> files for missing values, duplicate records, incorrect labels, and
> class imbalance.

## Models and Implementation

Both classifiers use the following machine-learning workflow:

1.  **Load the dataset** -- read the relevant CSV file.
2.  **Preprocess the text** -- prepare the text for feature extraction.
    The exact cleaning steps depend on the training code.
3.  **TF-IDF vectorization** -- convert text into numerical features
    using Term Frequency--Inverse Document Frequency (TF-IDF).
4.  **Logistic Regression** -- train a classifier using the TF-IDF
    features and the dataset labels.
5.  **Save the trained artifacts** -- export the fitted vectorizer and
    classifier (or fitted pipeline, if used) as `.pkl` files.

### Sentiment analysis model

-   Dataset: sentiment CSV file.
-   Feature extraction: TF-IDF.
-   Classifier: Logistic Regression.
-   Output: one of the sentiment labels learned during training.

### Emotion analysis model

-   Dataset: emotion CSV file.
-   Feature extraction: TF-IDF.
-   Classifier: Logistic Regression.
-   Output: one of the emotion labels learned during training.

The sentiment and emotion models are trained separately because they
solve different classification tasks and may use different label sets.

## Saved Model Files

The trained `.pkl` files are stored together in one folder. Your actual
filenames may differ.

Example structure:

``` text
sentiment-emotion-analysis/
│
├── datasets/
│   ├── sentiment.csv
│   └── emotion.csv
│
├── models/
│   ├── sentiment_tfidf_vectorizer.pkl
│   ├── sentiment_logistic_regression.pkl
│   ├── emotion_tfidf_vectorizer.pkl
│   └── emotion_logistic_regression.pkl
│
├── notebooks/              # Optional: training and experiments
├── app.py                  # Optional: application entry point
├── requirements.txt
└── README.md
```

If you saved each complete TF-IDF + Logistic Regression pipeline as a
single pickle file, list those pipeline filenames in the `models/`
section instead.

## Installation

1.  Clone or download this repository.
2.  Open a terminal in the project directory.
3.  Create and activate a virtual environment (recommended).
4.  Install the dependencies:

``` bash
pip install -r requirements.txt
```

Typical packages for this project include:

``` bash
pip install pandas scikit-learn numpy joblib
```

Use the versions recorded in your own `requirements.txt` when available.

## Loading the Saved Models

The following is an example for the case where the vectorizers and
classifiers were saved as separate `.pkl` files using `joblib`:

``` python
import joblib

sentiment_vectorizer = joblib.load(
    "models/sentiment_tfidf_vectorizer.pkl"
)
sentiment_model = joblib.load(
    "models/sentiment_logistic_regression.pkl"
)

emotion_vectorizer = joblib.load(
    "models/emotion_tfidf_vectorizer.pkl"
)
emotion_model = joblib.load(
    "models/emotion_logistic_regression.pkl"
)
```

## Making Predictions

This example assumes the vectorizer and classifier were saved
separately:

``` python
def predict_sentiment(text):
    features = sentiment_vectorizer.transform([text])
    return sentiment_model.predict(features)[0]


def predict_emotion(text):
    features = emotion_vectorizer.transform([text])
    return emotion_model.predict(features)[0]


sample_text = "I am really happy with this result."

print("Sentiment:", predict_sentiment(sample_text))
print("Emotion:", predict_emotion(sample_text))
```

If your saved artifact is a complete scikit-learn pipeline, pass the raw
text directly to its `predict()` method instead of calling a separate
vectorizer.

## Evaluation

Evaluate each model on data that was not used for training. Useful
classification metrics include:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion matrix

For multi-class emotion classification, consider macro-averaged
precision, recall, and F1-score so that performance across less frequent
emotion classes is also visible. Add your actual test results here after
evaluation.

  Model       Vectorizer   Classifier            Test accuracy
  ----------- ------------ --------------------- -----------------
  Sentiment   TF-IDF       Logistic Regression   Add your result
  Emotion     TF-IDF       Logistic Regression   Add your result

## Important Notes

-   The model can only predict classes represented in its training
    labels.
-   Prediction quality depends on dataset quality, preprocessing, class
    balance, and evaluation methodology.
-   Use the same preprocessing steps at prediction time as were used
    during training.
-   Only load `.pkl` files from sources you trust. Pickle files can
    execute code when loaded.
-   Do not report performance metrics unless they have been measured on
    a held-out test set.

## Future Improvements

-   Experiment with n-grams and TF-IDF settings.
-   Compare Logistic Regression with Naive Bayes, Linear SVM, or other
    suitable classifiers.
-   Tune hyperparameters using cross-validation.
-   Add a user interface or API for live predictions.
-   Test the models on real-world text and monitor errors across
    classes.

## Author

**Your Name**

Add your GitHub profile or contact information here.
