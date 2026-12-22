import pandas as pd

file_path = "data/facial/fer2013.csv"

df = pd.read_csv(file_path)

print("Dataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nEmotion Distribution:")
print(df["emotion"].value_counts())

print("\nUsage Distribution:")
print(df["Usage"].value_counts())

print("\nFirst Row:")
print(df.head(1))