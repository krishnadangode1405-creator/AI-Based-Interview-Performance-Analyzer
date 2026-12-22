import numpy as np

from sklearn.preprocessing import StandardScaler


# ============================================================
# FEATURE NORMALIZER
# ============================================================

class FeatureNormalizer:

    def __init__(self):

        self.scaler = StandardScaler()

        self.is_fitted = False


    # ========================================================
    # FIT
    # ========================================================

    def fit(
        self,
        feature_matrix
    ):

        feature_matrix = np.asarray(
            feature_matrix,
            dtype=float
        )

        self.scaler.fit(
            feature_matrix
        )

        self.is_fitted = True


    # ========================================================
    # TRANSFORM
    # ========================================================

    def transform(
        self,
        feature_matrix
    ):

        if not self.is_fitted:

            raise RuntimeError(
                "Normalizer must be fitted "
                "before transform."
            )

        feature_matrix = np.asarray(
            feature_matrix,
            dtype=float
        )

        return self.scaler.transform(
            feature_matrix
        )


    # ========================================================
    # FIT + TRANSFORM
    # ========================================================

    def fit_transform(
        self,
        feature_matrix
    ):

        feature_matrix = np.asarray(
            feature_matrix,
            dtype=float
        )

        result = self.scaler.fit_transform(
            feature_matrix
        )

        self.is_fitted = True

        return result