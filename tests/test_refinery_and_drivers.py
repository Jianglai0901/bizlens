"""Unit tests for SmartDataRefinery (UCI .data/.names/.zip handling) and Driver Analyzer."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import zipfile

from typer.testing import CliRunner

from bizlens.cli import app
from bizlens.core.refinery import RawFileInput, SmartDataRefinery
from bizlens.engine import run_one_click_analysis


SAMPLE_HEART_NAMES = """
Title: Heart Disease Databases

7. Attribute Information:
   -- Only 14 used
      -- 1. #3  (age)
      -- 2. #4  (sex)
      -- 3. #9  (cp)
      -- 4. #10 (trestbps)
      -- 5. #12 (chol)
      -- 6. #16 (fbs)
      -- 7. #19 (restecg)
      -- 8. #32 (thalach)
      -- 9. #38 (exang)
      -- 10. #40 (oldpeak)
      -- 11. #41 (slope)
      -- 12. #44 (ca)
      -- 13. #51 (thal)
      -- 14. #58 (num)       (the predicted attribute)
"""

SAMPLE_CLEVELAND_DATA = "\n".join(
    [
        "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0",
        "67.0,1.0,4.0,160.0,286.0,0.0,2.0,108.0,1.0,1.5,2.0,3.0,3.0,2",
        "67.0,1.0,4.0,120.0,229.0,0.0,2.0,129.0,1.0,2.6,2.0,2.0,7.0,1",
        "37.0,1.0,3.0,130.0,250.0,0.0,0.0,187.0,0.0,3.5,3.0,0.0,3.0,0",
        "41.0,0.0,2.0,130.0,204.0,0.0,2.0,172.0,0.0,1.4,1.0,0.0,?,0",
        "56.0,1.0,2.0,120.0,236.0,0.0,0.0,178.0,0.0,0.8,1.0,0.0,3.0,0",
        "62.0,0.0,4.0,140.0,268.0,0.0,2.0,160.0,0.0,3.6,3.0,2.0,3.0,3",
        "57.0,0.0,4.0,120.0,354.0,0.0,0.0,163.0,1.0,0.6,1.0,0.0,3.0,0",
    ]
)

SAMPLE_HUNGARIAN_DATA = "\n".join(
    [
        "28,1,2,130,132,0,2,185,0,0,?,?,?,0",
        "29,1,2,120,243,0,0,160,0,0,?,?,?,0",
        "30,0,1,170,237,0,1,170,0,0,?,?,6,0",
        "31,0,2,100,219,0,1,150,0,0,?,?,?,0",
        "32,0,2,105,198,0,0,165,0,0,?,?,?,0",
        "48,1,4,160,329,0,0,92,1,1.5,2,?,?,1",
        "54,1,4,150,280,0,0,115,1,2.0,2,?,?,1",
        "58,1,4,140,260,1,1,110,1,2.5,2,?,?,1",
    ]
)

SAMPLE_REPROCESSED_SPACE_DATA = "\n".join(
    [
        "28.0 1.0 2.0 130.0 132.0 0.0 2.0 185.0 0.0 0.0 -9.0 -9.0 -9.0 0",
        "48.0 1.0 4.0 160.0 329.0 0.0 0.0 92.0 1.0 1.5 2.0 -9.0 -9.0 1",
        "54.0 1.0 4.0 150.0 280.0 0.0 0.0 115.0 1.0 2.0 2.0 -9.0 -9.0 1",
    ]
)

SAMPLE_MULTILINE_RAW = (
    "3001 0 65 1 1 1 1\n"
    "115 0 1 2 0 -9 145 0 0\n"
    "1 1 0 1 name\n"
)


def test_uci_heart_disease_batch_and_zip_refinery() -> None:
    zip_buf = BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("WARNING", "WARNING: Do not use raw files blindly.\n")
        zf.writestr("cleve.mod", "(defrule r1 (age > 50) => (risk high))\n")
        zf.writestr("switzerland.data", SAMPLE_MULTILINE_RAW)
        zf.writestr("heart-disease.names", SAMPLE_HEART_NAMES)
        zf.writestr("processed.cleveland.data", SAMPLE_CLEVELAND_DATA)
        zf.writestr("processed.hungarian.data", SAMPLE_HUNGARIAN_DATA)
        zf.writestr("reprocessed.hungarian.data", SAMPLE_REPROCESSED_SPACE_DATA)

    res = SmartDataRefinery.inspect_files([RawFileInput("heart+disease.zip", zip_buf.getvalue())])
    assert len(res.clusters) == 1
    cluster = res.clusters[0]
    assert cluster.n_cols == 14
    assert cluster.inferred_columns[0] == "age"
    assert cluster.inferred_columns[-1] == "num"

    # Build refined table (excluding duplicate reprocessed.hungarian.data)
    df = SmartDataRefinery.build_refined_dataframe(
        cluster,
        selected_table_names=["processed.cleveland.data", "processed.hungarian.data"],
        add_source_column=True,
    )
    assert len(df) == 16
    assert df.columns[0] == "source_dataset"
    assert set(df["source_dataset"].unique()) == {"cleveland", "hungarian"}
    # `?` must be converted to NaN and numeric columns coerced to float/int
    assert df["thal"].isna().sum() >= 5
    assert df["age"].dtype.kind in ("i", "f")

    # Run BizLens One-Click Analysis on refined UCI cross-sectional dataset
    report = run_one_click_analysis(df, dataset_name="uci_heart_disease")
    assert "quality" in report.sections
    assert "drivers" in report.sections
    assert report.schema.metric == "num"


def test_cli_refine_directory(tmp_path: Path) -> None:
    raw_dir = tmp_path / "uci_raw"
    raw_dir.mkdir()
    (raw_dir / "WARNING").write_text("Warning note", encoding="utf-8")
    (raw_dir / "heart-disease.names").write_text(SAMPLE_HEART_NAMES, encoding="utf-8")
    (raw_dir / "processed.cleveland.data").write_text(SAMPLE_CLEVELAND_DATA, encoding="utf-8")
    (raw_dir / "processed.hungarian.data").write_text(SAMPLE_HUNGARIAN_DATA, encoding="utf-8")

    out_csv = tmp_path / "heart_cleaned.csv"
    runner = CliRunner()
    result = runner.invoke(app, ["refine", str(raw_dir), "--output", str(out_csv)])
    assert result.exit_code == 0, result.output
    assert out_csv.exists()
    content = out_csv.read_text(encoding="utf-8-sig")
    assert "source_dataset,age,sex,cp" in content


def test_illegal_control_chars_excel_sanitization() -> None:
    import pandas as pd
    from bizlens.core.refinery import sanitize_dataframe_for_office

    dirty_df = pd.DataFrame(
        {
            "col_a": ["32<<<\x04\x04<", "normal_text", "bad\x0b\x1fval"],
            "col_b": [1.0, 2.0, 3.0],
        }
    )
    safe_df = sanitize_dataframe_for_office(dirty_df)
    assert safe_df["col_a"].tolist() == ["32<<<<", "normal_text", "badval"]

    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        safe_df.to_excel(writer, index=False, sheet_name="cleaned_data")
    assert len(buf.getvalue()) > 1000

