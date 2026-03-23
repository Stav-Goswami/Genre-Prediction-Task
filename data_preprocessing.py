# Import pandas for data manipulation and analysis (handling DataFrames)
import pandas as pd

def preprocess_data(file_path):
    # Load dataset from CSV file into a pandas DataFrame
    df = pd.read_csv(file_path)

    # Initial Data Overview

    print("Dataset Shape:", df.shape)

    # Missing Value Analysis

    # Count missing values for each column
    missing = df.isnull().sum().sort_values(ascending=False)

    print("\nMissing Values:\n", missing)

    # Calculate percentage of missing values
    missing_pct = (missing / len(df)) * 100

    print("\nMissing Percentage (%):\n", missing_pct)

    # Handling Missing Values

    # High missing values -> fill with 'Unknown' to avoid data loss
    df['director'].fillna('Unknown', inplace=True)
    df['cast'].fillna('Unknown', inplace=True)
    df['country'].fillna('Unknown', inplace=True)

    # Few missing values -> Dropped the rows
    df.dropna(subset=['rating', 'duration', 'date_added'], inplace=True)

    ## Date Conversion & Feature Engineering

    # Convert 'date_added' column to datetime format for time-based calculations
    df['date_added'] = pd.to_datetime(df['date_added'])

    # Get current date (used as reference point for calculating recency features)
    today = pd.to_datetime('today')

    # Calculate how many days have passed since the content was added to the platform
    df['days_since_added'] = (today - df['date_added']).dt.days

    # Calculate the age of the movie/show based on release year
    df['movie_age_in_years'] = today.year - df['release_year']

    ## Duration Feature Extraction

    # Extract numeric value from duration column (e.g., "90 min" -> 90, "2 Seasons" -> 2)
    df['duration_num'] = df['duration'].str.extract('(\d+)').astype(float)

    # Create separate features for Movies and TV Shows:
    # - Movie duration in minutes
    # - Number of seasons for TV shows
    df['movie_duration_minutes'] = df['duration_num'].where(df['type'] == 'Movie')
    df['tv_show_num_seasons'] = df['duration_num'].where(df['type'] == 'TV Show')

    ## Text-based Feature Engineering

    # Convert text fields into numeric features by calculating their lengths
    df['title_length'] = df['title'].apply(len)
    df['description_length'] = df['description'].apply(len)

    # Return the processed DataFrame
    return df