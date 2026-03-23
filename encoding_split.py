# Import pandas for data manipulation and analysis (handling DataFrames)
import pandas as pd

# Import MultiLabelBinarizer to convert multiple genre labels into binary format (multi-label encoding)
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# Import StandardScaler to standardize numerical features (mean = 0, std = 1)
from sklearn.model_selection import train_test_split

def encode_and_split(df):
    
    # Convert the 'listed_in' column (genre column) from a string 
    # like "Drama, Comedy" into a list ["Drama", "Comedy"]
    # This is required for multi-label processing
    df['listed_in'] = df['listed_in'].apply(lambda x: x.split(', '))

    # Initialize MultiLabelBinarizer to convert list of genres into binary format
    # Each genre becomes a separate column with 0/1 values
    mlb = MultiLabelBinarizer()

    # Transform the genre lists into a binary matrix (multi-label target variable)
    # Example:
    # ["Drama", "Comedy"] -> [1, 0, 1, 0, 1]
    Y = mlb.fit_transform(df['listed_in'])

    # Drop columns
    df.drop([
    'id',             # no predictive value
    'title',          # already converted to length
    'description',    # already converted to length
    'director',       # too high cardinality (not encoded)
    'cast',           # too high cardinality (not encoded)
    'country',        # too high cardinality (not encoded)
    'date_added',     # replaced by days_since_added
    'release_year',   # replaced by movie_age_in_years
    'duration',       # replaced by duration_num
    'duration_num',   # replaced by split features (movie_duration_minutes and tv_show_num_seasons)
    'listed_in'       # target already extracted
    ], axis=1, inplace=True)

    # Features
    X = df.copy()

    # Fill NaNs with 0
    X.fillna(0, inplace=True)

    # Dynamically get categorical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    # Apply one-hot encoding
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    # Dynamically get numerical columns
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # Remove one-hot encoded columns (binary columns)
    num_cols = [col for col in num_cols if X[col].nunique() > 2]

    # Initialize StandardScaler to standardize numerical features
    # It scales data to have mean = 0 and standard deviation = 1
    scaler = StandardScaler()

    # Fit the scaler on training data and transform it
    # Only training data is used to learn scaling parameters (mean & std)
    X_train.loc[:, num_cols] = scaler.fit_transform(X_train[num_cols])

    # Apply the same transformation to test data using the already fitted scaler
    # Important: We DO NOT fit again on test data to avoid data leakage
    X_test.loc[:, num_cols] = scaler.transform(X_test[num_cols])

    # Return all processed datasets and objects:
    # X_train, X_test -> Feature sets for training and testing
    # y_train, y_test -> Target labels for training and testing
    # mlb -> Fitted MultiLabelBinarizer (used later to decode predictions back to genre names)
    # X -> Final processed feature dataset (useful for feature importance or full dataset analysis)
    return X_train, X_test, y_train, y_test, mlb, X