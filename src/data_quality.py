import pandas as pd
import sys
import os

def check_data_quality(file_path):
    print(f"Checking data quality for {file_path}...")
    
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found.")
        sys.exit(1)

    df = pd.read_csv(file_path)
    
    # 1. Completitud: % de nulos < 5%
    null_percentages = df.isnull().mean()
    max_null_percent = null_percentages.max()
    print(f"Max null percentage: {max_null_percent:.2%}")
    
    if max_null_percent > 0.05:
        print("Error: Null percentage exceeds 5%.")
        sys.exit(1)
        
    # 2. Unicidad: Clave primaria sin duplicados (asumiendo 'id' como PK)
    if 'id' in df.columns:
        if df['id'].duplicated().any():
            print("Error: Duplicate IDs found.")
            sys.exit(1)
        else:
            print("Uniqueness check passed: No duplicate IDs.")
    else:
        print("Warning: 'id' column not found. Skipping uniqueness check.")

    # 3. Validez (Ejemplo simple: vote_average entre 0 y 10)
    if 'vote_average' in df.columns:
        if not df['vote_average'].between(0, 10).all():
             print("Error: vote_average values out of range [0, 10].")
             sys.exit(1)
        else:
            print("Validity check passed: vote_average in range.")

    print("Data Quality checks passed successfully.")

if __name__ == "__main__":
    check_data_quality("data/movies.csv")
