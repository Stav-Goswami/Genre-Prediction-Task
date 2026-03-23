# Import MultiOutputClassifier to handle multi-label classification
# It allows us to train one classifier per target label (genre)
from sklearn.multioutput import MultiOutputClassifier

# Import Logistic Regression model
# A linear model used for classification, works well with scaled data
from sklearn.linear_model import LogisticRegression

# Import Random Forest model
# An ensemble model that builds multiple decision trees and combines their results
# Useful for handling non-linear relationships and feature importance
from sklearn.ensemble import RandomForestClassifier

# Helper function to train a model using MultiOutputClassifier
# MultiOutputClassifier allows us to handle multi-label classification
# by fitting one classifier per target label
def train_models(X_train, y_train):

    def train_model(model):
        # Wrap the base model inside MultiOutputClassifier
        clf = MultiOutputClassifier(model)
        # Fit the model on training data
        clf.fit(X_train, y_train)
        # Return the trained classifier
        return clf

    ## Model Initialization

    # Initialize Logistic Regression model
    # max_iter=1000 is set to ensure convergence for larger datasets
    lr_model = LogisticRegression(max_iter=1000)


    # Initialize Random Forest model
    # n_estimators=100 -> number of trees in the forest
    # random_state=42 -> ensures reproducibility
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

    # Train Logistic Regression model using helper function
    lr_clf = train_model(lr_model)

    # Train Random Forest model using helper function
    rf_clf = train_model(rf_model)

    ## Return Trained Models
    # Return both trained classifiers for further evaluation
    return lr_clf, rf_clf