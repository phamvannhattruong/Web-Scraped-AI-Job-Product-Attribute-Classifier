from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class TextStatsTransformer(BaseEstimator, TransformerMixin):
    """Compute leak-free numeric text statistics directly from raw text columns.

    Embedding this inside the scikit-learn Pipeline guarantees identical feature
    computation during training and serving (preventing training-serving skew).
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> TextStatsTransformer:
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        titles = X["title"].fillna("").astype(str)
        descs = X["description_text"].fillna("").astype(str)

        title_len = titles.str.len().to_numpy(dtype=np.float32)
        desc_len = descs.str.len().to_numpy(dtype=np.float32)
        desc_words = descs.str.split().str.len().to_numpy(dtype=np.float32)
        avg_word_len = np.where(desc_words > 0, desc_len / desc_words, 0.0).astype(np.float32)

        return np.column_stack([title_len, desc_len, desc_words, avg_word_len])


def build_feature_transformer(
    max_features_title: int = 3000,
    max_features_desc: int = 10000,
    min_df: int = 2,
    svd_components: int | None = None,
    random_state: int = 42,
) -> ColumnTransformer:
    """Build a ColumnTransformer combining TF-IDF (title + description) and text stats.

    When `svd_components` is set (for tree-based models), applies TruncatedSVD (LSA)
    to project high-dimensional sparse TF-IDF matrices into dense semantic features.
    """
    stats_pipe = Pipeline(
        steps=[
            ("stats", TextStatsTransformer()),
            ("scaler", StandardScaler()),
        ]
    )

    title_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features_title,
        min_df=min_df,
        sublinear_tf=True,
        dtype=np.float32,
    )
    desc_tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features_desc,
        min_df=min_df,
        sublinear_tf=True,
        stop_words="english",
        dtype=np.float32,
    )

    if svd_components is not None:
        title_branch: object = Pipeline(
            steps=[
                ("tfidf", title_tfidf),
                ("svd", TruncatedSVD(n_components=min(svd_components // 2, 64), random_state=random_state)),
            ]
        )
        desc_branch: object = Pipeline(
            steps=[
                ("tfidf", desc_tfidf),
                ("svd", TruncatedSVD(n_components=svd_components, random_state=random_state)),
            ]
        )
    else:
        title_branch = title_tfidf
        desc_branch = desc_tfidf

    return ColumnTransformer(
        transformers=[
            ("title_tfidf", title_branch, "title"),
            ("desc_tfidf", desc_branch, "description_text"),
            ("text_stats", stats_pipe, ["title", "description_text"]),
        ],
        remainder="drop",
    )

