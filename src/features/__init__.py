"""Dimensionality reduction (PCA & LDA) and comparison utilities for H2."""

from .dimensionality import (
    compare_original_pca_lda,
    compare_pca_models,
    fit_pca_analysis,
    make_lda_pipeline,
    make_pca_pipeline,
    select_n_components_for_variance,
)

__all__ = [
    "compare_original_pca_lda",
    "compare_pca_models",
    "fit_pca_analysis",
    "make_lda_pipeline",
    "make_pca_pipeline",
    "select_n_components_for_variance",
]
