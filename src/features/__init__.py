"""Dimensionality reduction (PCA & LDA) and comparison utilities for H2."""

from .dimensionality import (
    compare_original_pca_lda,
    compare_pca_models,
    fit_pca_analysis,
    make_lda_pipeline,
    make_pca_pipeline,
    select_n_components_for_variance,
)
from .run_pca_lda import measure_duplicate_overlap, run_pca_lda_study

__all__ = [
    "compare_original_pca_lda",
    "compare_pca_models",
    "fit_pca_analysis",
    "make_lda_pipeline",
    "make_pca_pipeline",
    "measure_duplicate_overlap",
    "run_pca_lda_study",
    "select_n_components_for_variance",
]
