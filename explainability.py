# Import pandas for creating and handling DataFrames
import pandas as pd

# Import matplotlib for plotting graphs
import matplotlib.pyplot as plt

# Import SHAP library for model explainability
import shap


def feature_importance(rf_clf, X):
    # Extract feature importance from the first estimator (since MultiOutputClassifier stores one model per label)
    importances = rf_clf.estimators_[0].feature_importances_

    # Create a DataFrame mapping feature names to their importance scores
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)  # Sort features by importance in descending order

    # Print top 10 most important features
    print(importance_df.head(10))

    # Plot top 10 feature importance as a horizontal bar chart
    plt.figure()
    plt.barh(importance_df['Feature'][:10], importance_df['Importance'][:10])

    # Invert y-axis so most important feature appears at the top
    plt.gca().invert_yaxis()

    # Add title to the plot
    plt.title("Top 10 Feature Importance")

    # Display the plot
    plt.show()


def shap_explain(rf_clf, X_test):
    # Create SHAP explainer using the first estimator of the Random Forest model
    explainer = shap.TreeExplainer(rf_clf.estimators_[0])

    # Calculate SHAP values for the test dataset
    shap_values = explainer.shap_values(X_test)

    # Generate SHAP summary plot to visualize feature impact on predictions
    shap.summary_plot(shap_values, X_test)