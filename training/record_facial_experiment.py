import os
import csv


RESULTS_FILE = "results/facial_experiments.csv"

os.makedirs("results", exist_ok=True)


# ============================================================
# ENTER ACTUAL RESULTS
# ============================================================

experiment_name = input("Experiment name: ")

accuracy = input("Test Accuracy (%): ")

macro_precision = input("Macro Precision: ")

macro_recall = input("Macro Recall: ")

macro_f1 = input("Macro F1: ")


# ============================================================
# CREATE CSV IF IT DOES NOT EXIST
# ============================================================

file_exists = os.path.exists(RESULTS_FILE)

with open(
    RESULTS_FILE,
    "a",
    newline=""
) as file:

    writer = csv.writer(file)

    if not file_exists:
        writer.writerow([
            "Experiment",
            "Test Accuracy (%)",
            "Macro Precision",
            "Macro Recall",
            "Macro F1"
        ])

    writer.writerow([
        experiment_name,
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1
    ])


print("\nExperiment result saved successfully.")