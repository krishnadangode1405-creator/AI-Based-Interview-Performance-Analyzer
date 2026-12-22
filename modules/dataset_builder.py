import csv
import os

from fusion import MultimodalFusion


# ============================================================
# MULTIMODAL DATASET BUILDER
# ============================================================

class MultimodalDatasetBuilder:

    def __init__(self, output_file):
        self.output_file = output_file
        self.fusion = MultimodalFusion()

    # ========================================================
    # ADD ONE INTERVIEW
    # ========================================================

    def add_interview(
        self,
        candidate_id,
        facial_features,
        speech_features,
        content_features,
        ratings=None
    ):

        combined = self.fusion.fuse(
            facial_features,
            speech_features,
            content_features
        )

        combined["candidate_id"] = candidate_id

        if ratings:

            combined.update(ratings)

        return combined

    # ========================================================
    # SAVE DATASET
    # ========================================================

    def save(self, records):

        if not records:
            print("No records to save.")
            return

        os.makedirs(
            os.path.dirname(
                self.output_file
            ),
            exist_ok=True
        )

        fieldnames = list(
            records[0].keys()
        )

        with open(
            self.output_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(records)

        print(
            f"Dataset saved successfully: "
            f"{self.output_file}"
        )