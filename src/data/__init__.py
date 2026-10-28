"""Data loading, schema validation, and deterministic splitting.

Public API:
    load_h2              Read and normalize the H2 dataset.
    validate_schema      Validate the exact 31-label schema and report quality facts.
    write_schema_report  Persist a SchemaReport as JSON.
    file_sha256          Hash the dataset for split metadata.
    make_split           Build one deterministic train/validation/test split.
    save_split           Persist split indices and metadata.
    load_split           Reload a saved split.
"""

from .load import (
    SOURCE_COLUMNS,
    SchemaError,
    SchemaReport,
    file_sha256,
    load_h2,
    validate_schema,
    write_schema_report,
)
from .split import (
    Split,
    assert_complete,
    assert_disjoint,
    load_split,
    make_split,
    save_split,
)

__all__ = [
    "SOURCE_COLUMNS",
    "SchemaError",
    "SchemaReport",
    "Split",
    "assert_complete",
    "assert_disjoint",
    "file_sha256",
    "load_h2",
    "load_split",
    "make_split",
    "save_split",
    "validate_schema",
    "write_schema_report",
]
