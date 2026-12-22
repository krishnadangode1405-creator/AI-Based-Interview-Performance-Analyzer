import pandas as pd

file_path = "data/interviews/features.csv"

df = pd.read_csv(file_path)

print("=" * 60)
print("MULTIMODAL DATASET CHECK")
print("=" * 60)

print("Number of records:", len(df))
print("Number of features:", len(df.columns))

print("\nColumns:")
print(df.columns.tolist())

print("\nDataset:")
print(df)

print("\nMissing values:")
print(df.isnull().sum())

if "overall" in df.columns:
    print("\nOverall rating distribution:")
    print(df["overall"].value_counts().sort_index())