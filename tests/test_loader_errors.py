"""Friendly loader errors for empty/corrupt/header-only files (UI tail fix)."""

from io import BytesIO

import pytest

from bizlens.core.loader import load_dataset
from bizlens.core.refinery import RawFileInput, SmartDataRefinery


@pytest.mark.parametrize(
    "filename,data,needle",
    [
        ("empty.csv", b"", "文件为空"),
        ("empty.xlsx", b"", "文件为空"),
        ("blank.csv", b"\n\n\n", "文件为空"),
        ("corrupt.xlsx", b"not a zip at all" * 20, "Excel 文件损坏"),
        ("corrupt.parquet", b"PAR1garbage" * 10, "Parquet 文件损坏"),
        ("header_only.csv", b"a,b,c\n", "只有表头"),
    ],
)
def test_loader_friendly_errors(filename, data, needle):
    with pytest.raises(ValueError, match=needle):
        load_dataset(BytesIO(data), filename=filename)


def test_refinery_skips_bad_files_with_reason():
    """UI upload path: bad files become skipped records, never raise."""
    for name, data in [
        ("empty.csv", b""),
        ("corrupt.xlsx", b"not a zip at all" * 20),
        ("header_only.csv", b"a,b,c\n"),
    ]:
        result = SmartDataRefinery.inspect_files([RawFileInput(name=name, content=data)])
        assert result.clusters == []
        assert result.skipped_files and result.skipped_files[0].reason
