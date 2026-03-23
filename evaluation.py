# Import numpy for numerical operations (used for reshaping probability arrays)
import numpy as np

# Import evaluation metrics to measure model performance
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_auc_score

# Import matplotlib for visualization
import matplotlib.pyplot as plt

def evaluate_models(lr_clf, rf_clf, X_test, y_test):

    # Dictionary to store evaluation results for both models
    results = {}

    # ---------------- LOGISTIC REGRESSION ----------------

    # Predict class labels for test data
    y_pred_lr = lr_clf.predict(X_test)

    # Predict probabilities for each label (returns list of arrays for each output)
    y_prob_lr = lr_clf.predict_proba(X_test)

    # Extract probability of class '1' for each label and reshape into proper format
    # Each element in y_prob_lr corresponds to one label
    y_prob_lr = np.array([prob[:, 1] for prob in y_prob_lr]).T

    # Store evaluation metrics for Logistic Regression
    results['lr'] = {
        "accuracy": accuracy_score(y_test, y_pred_lr),                 # Overall accuracy
        "f1": f1_score(y_test, y_pred_lr, average='micro'),            # Micro-averaged F1 score (best for multi-label)
        "roc_auc": roc_auc_score(y_test, y_prob_lr, average='micro'),  # ROC-AUC using probabilities
        "report": classification_report(y_test, y_pred_lr)             # Detailed precision, recall, F1 per label
    }

    # ---------------- RANDOM FOREST ----------------

    # Predict class labels for test data
    y_pred_rf = rf_clf.predict(X_test)

    # Predict probabilities for each label
    y_prob_rf = rf_clf.predict_proba(X_test)

    # Extract probability of class '1' for each label and reshape
    y_prob_rf = np.array([prob[:, 1] for prob in y_prob_rf]).T

    # Store evaluation metrics for Random Forest
    results['rf'] = {
        "accuracy": accuracy_score(y_test, y_pred_rf),
        "f1": f1_score(y_test, y_pred_rf, average='micro'),
        "roc_auc": roc_auc_score(y_test, y_prob_rf, average='micro'),
        "report": classification_report(y_test, y_pred_rf)
    }

# MODEL EVALUATION FUNCTION

def evaluate_models(lr_clf, rf_clf, X_test, y_test):
    """
    Evaluates Logistic Regression and Random Forest models
    using Accuracy, F1-score (micro), ROC-AUC and Classification Report.

    Returns:
        results (dict): Dictionary containing all evaluation metrics
    """

    # Dictionary to store results of both models
    results = {}

    # LOGISTIC REGRESSION

    # Predict labels (0/1 for each genre)
    y_pred_lr = lr_clf.predict(X_test)

    # Predict probabilities (needed for ROC-AUC)
    y_prob_lr = lr_clf.predict_proba(X_test)

    # Convert list of arrays → 2D array (take probability of class '1')
    # Each estimator gives probability for [class 0, class 1]
    y_prob_lr = np.array([prob[:, 1] for prob in y_prob_lr]).T

    # Store metrics in dictionary
    results['lr'] = {
        "accuracy": accuracy_score(y_test, y_pred_lr),                 # Overall correctness
        "f1": f1_score(y_test, y_pred_lr, average='micro'),            # Best for multi-label problems
        "roc_auc": roc_auc_score(y_test, y_prob_lr, average='micro'),  # Probability-based metric
        "report": classification_report(y_test, y_pred_lr)             # Detailed class-wise metrics
    }

    # RANDOM FOREST

    # Predict labels
    y_pred_rf = rf_clf.predict(X_test)

    # Predict probabilities
    y_prob_rf = rf_clf.predict_proba(X_test)

    # Convert to proper shape
    y_prob_rf = np.array([prob[:, 1] for prob in y_prob_rf]).T

    # Store metrics
    results['rf'] = {
        "accuracy": accuracy_score(y_test, y_pred_rf),
        "f1": f1_score(y_test, y_pred_rf, average='micro'),
        "roc_auc": roc_auc_score(y_test, y_prob_rf, average='micro'),
        "report": classification_report(y_test, y_pred_rf)
    }

    # Return all evaluation results
    return results

# VISUALIZATION FUNCTION (MODEL COMPARISON)

def plot_results(results):
    """
    Creates bar plots to compare model performance
    across Accuracy, F1 Score, and ROC-AUC.
    """

    # Model names
    models = ['Logistic Regression', 'Random Forest']

    # Extract metrics from results dictionary
    accuracy = [results['lr']["accuracy"], results['rf']["accuracy"]]
    f1_scores = [results['lr']["f1"], results['rf']["f1"]]
    roc_auc_scores = [results['lr']["roc_auc"], results['rf']["roc_auc"]]

    x = range(len(models))

    # ---------------- Accuracy Plot ----------------
    plt.figure()
    plt.bar(x, accuracy)
    plt.xticks(x, models)
    plt.title("Model Accuracy Comparison")
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.show()

    # ---------------- F1 Score Plot ----------------
    plt.figure()
    plt.bar(x, f1_scores)
    plt.xticks(x, models)
    plt.title("Model F1 Score Comparison")
    plt.xlabel("Models")
    plt.ylabel("F1 Score")
    plt.show()

    # ---------------- ROC-AUC Plot ----------------
    plt.figure()
    plt.bar(x, roc_auc_scores)
    plt.xticks(x, models)
    plt.title("Model ROC AUC Score Comparison")
    plt.xlabel("Models")
    plt.ylabel("ROC-AUC")
    plt.show()