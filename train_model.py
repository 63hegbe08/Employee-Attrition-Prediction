

import numpy as np
import pandas as pd
import joblib
from category_encoders import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split


DROPPED_COLUMNS = [
    'JobLevel',
    'PerformanceRating',
    'YearsWithCurrManager',
    'YearsInCurrentRole',
    'TotalWorkingYears',
]


def train_and_save(csv_path: str = "HR-Employee-Attrition.csv", model_path: str = "model.pkl"):
    df = pd.read_csv(csv_path)

    
    df['Attrition'] = (
        df['Attrition'].astype(str).str.strip().map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
    )

   
    numerical_columns = [c for c in df.select_dtypes(include=['number']).columns if c != 'Attrition']
    categorical_columns = df.select_dtypes(exclude=['number']).columns.tolist()

    
    numeric_stats = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
        }
        for col in numerical_columns
    }
    categorical_options = {col: sorted(df[col].dropna().unique().tolist()) for col in categorical_columns}

    
    scaling_stats = {}
    for col in numerical_columns:
        mean = df[col].mean()
        std = df[col].std(ddof=0)
        if std == 0 or np.isnan(std):
            std = 1.0  
        scaling_stats[col] = {"mean": float(mean), "std": float(std)}
        df[col] = (df[col] - mean) / std

    
    df = df.drop(columns=DROPPED_COLUMNS)

    x = df.drop(columns=['Attrition'])
    y = df['Attrition'].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=10)
    y_train = y_train.astype('int')
    y_test = y_test.astype('int')

    model = make_pipeline(OneHotEncoder(), LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)

    accuracy = model.score(x_test, y_test)
    print(f"Test accuracy: {accuracy:.4f}")

    feature_columns = x.columns.tolist()
    final_numeric_columns = [c for c in numerical_columns if c in feature_columns]
    final_categorical_columns = [c for c in categorical_columns if c in feature_columns]

    joblib.dump(
        {
            "model": model,
            "scaling_stats": scaling_stats,
            "numeric_stats": numeric_stats,
            "categorical_options": categorical_options,
            "feature_columns": feature_columns,
            "numeric_columns": final_numeric_columns,
            "categorical_columns": final_categorical_columns,
            "accuracy": accuracy,
        },
        model_path,
    )
    print(f"Model and metadata saved to '{model_path}'")


if __name__ == "__main__":
    train_and_save()
