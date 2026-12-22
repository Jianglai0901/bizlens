"""Smart Raw Data Refinery: Normalize messy UCI/Kaggle archives (.zip, .data, .names, .txt, .arff) into clean tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
import re
from typing import BinaryIO, Optional, Sequence, Union
import zipfile

import numpy as np
import pandas as pd

from bizlens.core.loader import CSV_ENCODINGS


IGNORED_FILENAMES = {
    "warning",
    "index",
    "readme",
    "readme.md",
    "readme.txt",
    "license",
    "citation",
    "citation.cff",
    "bak",
    "makefile",
    ".ds_store",
    "thumbs.db",
}

IGNORED_EXTENSIONS = {
    ".mod",
    ".bak",
    ".pdf",
    ".doc",
    ".docx",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".py",
    ".sh",
    ".c",
    ".h",
    ".exe",
    ".dll",
    ".html",
    ".htm",
}

STANDARD_MISSING_TOKENS = {
    "?",
    "??",
    "na",
    "n/a",
    "null",
    "none",
    "nan",
    "nil",
    "--",
    "-",
    "",
}

ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_xml_text(value: object) -> str:
    """Remove ASCII control characters disallowed by Excel (openpyxl) and Word (XML)."""
    return ILLEGAL_XML_CHARS_RE.sub("", str(value))


def sanitize_dataframe_for_office(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with XML-illegal control characters stripped from all string cells & headers."""
    safe = df.copy()
    safe.columns = [sanitize_xml_text(c) for c in safe.columns]
    for col in safe.columns:
        s = safe[col]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            safe[col] = s.map(lambda v: sanitize_xml_text(v) if isinstance(v, str) else v)
    return safe


def _is_binary_content(raw: bytes, sample_size: int = 4096) -> bool:
    """Return True if raw bytes contain NUL bytes or excessive non-printable control characters."""
    chunk = raw[:sample_size]
    if not chunk:
        return True
    if b"\x00" in chunk:
        return True
    ctrl_count = sum(1 for b in chunk if b < 32 and b not in (9, 10, 12, 13))
    return (ctrl_count / len(chunk)) > 0.02


@dataclass
class RawFileInput:
    """In-memory representation of a raw uploaded or extracted file."""

    name: str
    content: bytes


@dataclass
class ParsedCandidateTable:
    """A single successfully parsed tabular candidate from raw files."""

    name: str
    stem_label: str
    df: pd.DataFrame
    has_original_header: bool
    delimiter_desc: str
    n_rows: int
    n_cols: int


@dataclass
class SkippedFileRecord:
    """Diagnostic record for non-tabular or metadata files skipped during refinery."""

    name: str
    reason: str


@dataclass
class RefineryCluster:
    """A group of compatible tables sharing the same column count/structure."""

    cluster_id: str
    n_cols: int
    tables: list[ParsedCandidateTable] = field(default_factory=list)
    inferred_columns: list[str] = field(default_factory=list)
    column_source: str = "auto"

    @property
    def total_rows(self) -> int:
        return sum(t.n_rows for t in self.tables)

    @property
    def label(self) -> str:
        names_preview = ", ".join(t.name for t in self.tables[:3])
        if len(self.tables) > 3:
            names_preview += f" 等 {len(self.tables)} 个文件"
        return f"{self.n_cols} 列结构组（共 {len(self.tables)} 个表 / {self.total_rows:,} 行：{names_preview}）"


@dataclass
class RefineryResult:
    """Output of scanning a batch of raw files, folders, or .zip archives."""

    clusters: list[RefineryCluster] = field(default_factory=list)
    skipped_files: list[SkippedFileRecord] = field(default_factory=list)
    names_metadata: dict[str, list[list[str]]] = field(default_factory=dict)
    needs_refinery_ui: bool = False


def _decode_text(raw: bytes) -> str:
    for enc in CSV_ENCODINGS:
        try:
            return raw.decode(enc)
        except Exception:  # noqa: BLE001
            continue
    return raw.decode("latin1", errors="replace")


def _clean_stem_label(filename: str) -> str:
    """Extract clean source tag (e.g. 'processed.cleveland.data' -> 'cleveland')."""
    base = Path(filename).name
    for prefix in ("reprocessed.", "processed.", "raw.", "clean.", "data."):
        if base.lower().startswith(prefix):
            base = base[len(prefix):]
    stem = Path(base).stem
    return stem or Path(filename).stem


def parse_uci_names_columns(text: str) -> list[list[str]]:
    """Extract candidate attribute name lists from UCI `.names` documentation files."""
    candidates: list[list[str]] = []

    # Pattern A: UCI numbered parenthesized attributes e.g. `-- 1. #3  (age)` or `1. #3 (age)`
    paren_matches = re.findall(
        r"^\s*(?:[-*]+\s*)?\d+\.\s*#\d+\s*\(([A-Za-z_][A-Za-z0-9_-]*)\)",
        text,
        flags=re.MULTILINE,
    )
    if len(paren_matches) >= 2:
        candidates.append(paren_matches)

    # Pattern B: ARFF style `@attribute <name> <type>`
    arff_matches = re.findall(
        r"^\s*@attribute\s+['\"]?([A-Za-z0-9_.-]+)['\"]?\s+",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if len(arff_matches) >= 2:
        candidates.append(arff_matches)

    # Pattern C: Colon-style attribute blocks e.g. `age: continuous.` or `1. sepal length: ...`
    # Look specifically after "Attribute Information" if present
    attr_sec_match = re.search(
        r"Attribute\s+Information.*?:(.*?)(?:\n\s*\d+\.\s+[A-Z]|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    search_zone = attr_sec_match.group(1) if attr_sec_match else text

    numbered_colon = re.findall(
        r"^\s*\d+[\.\)]\s*([A-Za-z][A-Za-z0-9_ /()-]{0,32}?)\s*(?::|--|-|\n)",
        search_zone,
        flags=re.MULTILINE,
    )
    if len(numbered_colon) >= 2:
        cleaned = [re.sub(r"\s+", "_", c.strip().strip("()")).lower() for c in numbered_colon]
        candidates.append(cleaned)

    plain_colon = re.findall(
        r"^\s*[-*]?\s*([A-Za-z][A-Za-z0-9_-]{1,28})\s*:\s*(?:continuous|categorical|numeric|integer|real|nominal|[A-Za-z0-9,\s]+)\.",
        search_zone,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if len(plain_colon) >= 2:
        candidates.append(plain_colon)

    return candidates


def _looks_like_data_row_not_header(first_row_tokens: list[str], next_rows_tokens: list[list[str]]) -> bool:
    """Return True if the first row looks like data values rather than column headers."""
    if not first_row_tokens:
        return True

    cleaned = [t.strip().strip('"').strip("'") for t in first_row_tokens]

    # Duplicate non-empty values in row 0 almost certainly means data (e.g. `1.0, 1.0, 0.0`)
    non_empty = [c for c in cleaned if c != ""]
    if len(non_empty) != len(set(non_empty)):
        return True

    # Count numeric literals or missing tokens in row 0
    num_or_missing = 0
    pure_identifier = 0
    for tok in cleaned:
        if tok.lower() in STANDARD_MISSING_TOKENS:
            num_or_missing += 1
            continue
        try:
            float(tok)
            num_or_missing += 1
        except ValueError:
            if re.match(r"^[A-Za-z_\u4e00-\u9fff][A-Za-z0-9_\s\u4e00-\u9fff/()%.-]*$", tok):
                pure_identifier += 1

    if num_or_missing / max(1, len(cleaned)) >= 0.35:
        return True

    # Compare type signature of row 0 vs row 1..5: if row 0 has exact same string values appearing in body, it's headerless!
    if next_rows_tokens:
        body_values_per_col = [
            {r[c_i].strip().strip('"').strip("'") for r in next_rows_tokens if c_i < len(r)}
            for c_i in range(len(cleaned))
        ]
        overlap = sum(1 for c_i, tok in enumerate(cleaned) if tok in body_values_per_col[c_i])
        if overlap >= max(1, len(cleaned) // 3):
            return True

    return pure_identifier == 0


def _parse_arff_text(text: str) -> tuple[pd.DataFrame, bool] | None:
    lines = text.splitlines()
    attrs: list[str] = []
    data_start = None
    for idx, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if s.lower().startswith("@attribute"):
            m = re.match(r"@attribute\s+['\"]?([^\s'\"]+)['\"]?", s, flags=re.IGNORECASE)
            attrs.append(m.group(1) if m else f"col_{len(attrs)+1:02d}")
        elif s.lower().startswith("@data"):
            data_start = idx + 1
            break
    if data_start is None or not attrs:
        return None
    data_lines = [
        ln.strip()
        for ln in lines[data_start:]
        if ln.strip() and not ln.strip().startswith("%")
    ]
    if not data_lines:
        return None
    df = pd.read_csv(
        BytesIO("\n".join(data_lines).encode("utf-8")),
        header=None,
        na_values=list(STANDARD_MISSING_TOKENS),
    )
    if df.shape[1] == len(attrs):
        df.columns = attrs
        return df, True
    return df, False


def _try_parse_delimited_text(text: str) -> tuple[pd.DataFrame, bool, str] | None:
    """Detect delimiter & header status on raw `.data` / `.txt` / `.csv` text."""
    raw_lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.lstrip().startswith(("#", "%", "//"))
    ]
    if len(raw_lines) < 3:
        return None

    sample_lines = raw_lines[:300]

    candidates: list[tuple[str, str, list[list[str]]]] = [
        (",", "逗号分隔 (,)", [ln.split(",") for ln in sample_lines]),
        ("\t", "制表符分隔 (Tab)", [ln.split("\t") for ln in sample_lines]),
        (";", "分号分隔 (;)", [ln.split(";") for ln in sample_lines]),
        ("|", "竖线分隔 (|)", [ln.split("|") for ln in sample_lines]),
        (r"\s+", "空白符分隔 (Space)", [ln.split() for ln in sample_lines]),
    ]

    best_sep: Optional[str] = None
    best_desc = ""
    best_score = -1.0
    best_tokens: list[list[str]] = []

    for sep, desc, tokenized in candidates:
        lengths = [len(row) for row in tokenized if len(row) >= 2]
        if len(lengths) < max(3, int(len(sample_lines) * 0.85)):
            continue
        vals, counts = np.unique(lengths, return_counts=True)
        mode_idx = int(np.argmax(counts))
        mode_len = int(vals[mode_idx])
        consistency = float(counts[mode_idx]) / len(sample_lines)
        if mode_len < 2 or consistency < 0.88:
            continue
        # Reject prose paragraphs or multi-line UCI wrapped records (e.g. lines ending in `name`)
        if sep == r"\s+":
            name_sentinel_ratio = sum(1 for row in tokenized if row and row[-1].lower() == "name") / len(tokenized)
            if name_sentinel_ratio >= 0.05:
                continue
            alpha_words = sum(
                1 for row in tokenized[:15] if len(row) == mode_len
                for tok in row if re.fullmatch(r"[A-Za-z]{4,}", tok)
            )
            total_cells = max(1, sum(len(row) for row in tokenized[:15] if len(row) == mode_len))
            if alpha_words / total_cells > 0.65:
                continue

        sep_bonus = 0.08 if sep != r"\s+" else 0.0
        score = consistency + min(0.15, mode_len * 0.005) + sep_bonus
        if score > best_score:
            best_score = score
            best_sep = sep
            best_desc = desc
            best_tokens = [r for r in tokenized if len(r) == mode_len]

    if best_sep is None or not best_tokens:
        return None

    is_headerless = _looks_like_data_row_not_header(best_tokens[0], best_tokens[1:10])

    try:
        if best_sep == r"\s+":
            df = pd.read_csv(
                BytesIO("\n".join(raw_lines).encode("utf-8")),
                sep=r"\s+",
                header=None if is_headerless else 0,
                engine="python",
                on_bad_lines="skip",
            )
        else:
            df = pd.read_csv(
                BytesIO("\n".join(raw_lines).encode("utf-8")),
                sep=best_sep,
                header=None if is_headerless else 0,
                low_memory=False,
                on_bad_lines="skip",
            )
    except Exception:  # noqa: BLE001
        return None

    if df.empty or df.shape[1] < 2 or len(df) < 2:
        return None

    # Reject ragged multi-line dumps where >15% of lines were skipped by on_bad_lines="skip"
    expected_rows = len(raw_lines) if is_headerless else max(1, len(raw_lines) - 1)
    if len(df) < expected_rows * 0.85:
        return None

    if is_headerless:
        df.columns = [f"col_{i+1:02d}" for i in range(df.shape[1])]
    else:
        df.columns = [str(c).strip() for c in df.columns]

    return df, (not is_headerless), best_desc


def normalize_dirty_dataframe(
    df: pd.DataFrame,
    treat_negative_nine_as_na: bool = False,
) -> pd.DataFrame:
    """Clean dirty placeholders (?, NA, null, optionally -9/-9.0/-999) and auto-cast numeric columns."""
    clean = df.copy()
    na_set = set(STANDARD_MISSING_TOKENS)
    numeric_sentinels = {-9.0, -999.0, -9999.0}

    for col in clean.columns:
        s = clean[col]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            stripped = s.astype(str).str.replace(ILLEGAL_XML_CHARS_RE, "", regex=True).str.strip()
            mask_na = s.isna() | stripped.str.lower().isin(na_set)
            if treat_negative_nine_as_na:
                mask_na = mask_na | stripped.isin({"-9", "-9.0", "-9.00", "-999", "-999.0", "-9999"})
            cleaned_s = stripped.mask(mask_na, np.nan)

            # Attempt numeric coercion if >= 85% of non-null values are valid numbers
            non_null = cleaned_s.dropna()
            if not non_null.empty:
                coerced = pd.to_numeric(non_null, errors="coerce")
                if float(coerced.notna().mean()) >= 0.85:
                    num_col = pd.to_numeric(cleaned_s, errors="coerce")
                    if treat_negative_nine_as_na:
                        num_col = num_col.mask(num_col.isin(numeric_sentinels), np.nan)
                    clean[col] = num_col
                else:
                    clean[col] = cleaned_s
            else:
                clean[col] = cleaned_s
        elif treat_negative_nine_as_na and pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean[col] = s.mask(s.isin(numeric_sentinels), np.nan)

    clean = clean.dropna(how="all").reset_index(drop=True)
    return clean


def _expand_inputs_with_zips(raw_inputs: Sequence[RawFileInput]) -> tuple[list[RawFileInput], list[SkippedFileRecord]]:
    expanded: list[RawFileInput] = []
    skipped: list[SkippedFileRecord] = []

    for item in raw_inputs:
        fname = Path(item.name).name
        if fname.startswith("._") or "__MACOSX" in item.name:
            continue
        if fname.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(BytesIO(item.content), "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        inner_name = info.filename
                        if "__MACOSX" in inner_name or Path(inner_name).name.startswith("._"):
                            continue
                        expanded.append(RawFileInput(name=Path(inner_name).name, content=zf.read(info.filename)))
            except Exception as exc:  # noqa: BLE001
                skipped.append(SkippedFileRecord(name=fname, reason=f"ZIP 解压失败: {exc}"))
        else:
            expanded.append(RawFileInput(name=fname, content=item.content))

    return expanded, skipped


class SmartDataRefinery:
    """Inspect, group, enrich headers from `.names`, clean dirty tokens, and merge heterogeneous dataset files."""

    @classmethod
    def inspect_files(cls, raw_inputs: Sequence[RawFileInput]) -> RefineryResult:
        expanded, skipped = _expand_inputs_with_zips(raw_inputs)
        names_meta: dict[str, list[list[str]]] = {}
        parsed_tables: list[ParsedCandidateTable] = []

        needs_refinery = len(raw_inputs) > 1 or any(
            Path(x.name).suffix.lower() not in (".csv", ".xlsx", ".xls", ".parquet")
            for x in raw_inputs
        )

        # Pass 1: Extract `.names` schema dictionaries first
        remaining: list[RawFileInput] = []
        for item in expanded:
            low_name = item.name.lower()
            suffix = Path(low_name).suffix
            if suffix in (".names", ".dsc"):
                cols_lists = parse_uci_names_columns(_decode_text(item.content))
                if cols_lists:
                    names_meta[item.name] = cols_lists
                    skipped.append(
                        SkippedFileRecord(
                            name=item.name,
                            reason=f"已作为元数据字典解析（提取到 {len(cols_lists)} 组字段定义）",
                        )
                    )
                else:
                    skipped.append(SkippedFileRecord(name=item.name, reason="字段说明文档（非数据表，已跳过）"))
                needs_refinery = True
                continue
            remaining.append(item)

        # Pass 2: Parse candidate data tables
        for item in remaining:
            low_name = item.name.lower()
            stem_low = Path(low_name).stem
            suffix = Path(low_name).suffix

            if low_name in IGNORED_FILENAMES or stem_low in IGNORED_FILENAMES or low_name.startswith("ask-"):
                skipped.append(SkippedFileRecord(name=item.name, reason="数据集说明/告警文本，已自动过滤"))
                continue
            if suffix in IGNORED_EXTENSIONS:
                skipped.append(SkippedFileRecord(name=item.name, reason=f"非表格代码/模型文件 ({suffix})，已自动过滤"))
                continue
            if len(item.content.strip()) == 0:
                skipped.append(SkippedFileRecord(name=item.name, reason="空文件，已跳过"))
                continue

            # Standard binary formats
            if suffix in (".parquet", ".pq"):
                try:
                    df = pd.read_parquet(BytesIO(item.content))
                    parsed_tables.append(
                        ParsedCandidateTable(
                            name=item.name,
                            stem_label=_clean_stem_label(item.name),
                            df=df,
                            has_original_header=True,
                            delimiter_desc="Parquet 列式存储",
                            n_rows=len(df),
                            n_cols=df.shape[1],
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    skipped.append(SkippedFileRecord(name=item.name, reason=f"Parquet 解析失败: {exc}"))
                continue

            if suffix in (".xlsx", ".xls"):
                try:
                    df = pd.read_excel(BytesIO(item.content))
                    parsed_tables.append(
                        ParsedCandidateTable(
                            name=item.name,
                            stem_label=_clean_stem_label(item.name),
                            df=df,
                            has_original_header=True,
                            delimiter_desc="Excel 工作表",
                            n_rows=len(df),
                            n_cols=df.shape[1],
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    skipped.append(SkippedFileRecord(name=item.name, reason=f"Excel 解析失败: {exc}"))
                continue

            if suffix in (".json", ".jsonl"):
                try:
                    df = pd.read_json(BytesIO(item.content), lines=(suffix == ".jsonl"))
                    parsed_tables.append(
                        ParsedCandidateTable(
                            name=item.name,
                            stem_label=_clean_stem_label(item.name),
                            df=df,
                            has_original_header=True,
                            delimiter_desc="JSON 结构化文件",
                            n_rows=len(df),
                            n_cols=df.shape[1],
                        )
                    )
                    needs_refinery = True
                except Exception as exc:  # noqa: BLE001
                    skipped.append(SkippedFileRecord(name=item.name, reason=f"JSON 解析失败: {exc}"))
                continue

            if _is_binary_content(item.content):
                skipped.append(
                    SkippedFileRecord(
                        name=item.name,
                        reason="包含二进制/不可打印控制字符（非纯文本数据表），已自动过滤",
                    )
                )
                continue

            text = _decode_text(item.content)
            if suffix == ".arff" or "@attribute" in text[:1000].lower():
                arff_res = _parse_arff_text(text)
                if arff_res is not None:
                    df_arff, has_hdr = arff_res
                    parsed_tables.append(
                        ParsedCandidateTable(
                            name=item.name,
                            stem_label=_clean_stem_label(item.name),
                            df=df_arff,
                            has_original_header=has_hdr,
                            delimiter_desc="WEKA/UCI ARFF 格式",
                            n_rows=len(df_arff),
                            n_cols=df_arff.shape[1],
                        )
                    )
                    needs_refinery = True
                    continue

            delim_res = _try_parse_delimited_text(text)
            if delim_res is not None:
                df_txt, has_hdr, delim_desc = delim_res
                if not has_hdr:
                    needs_refinery = True
                parsed_tables.append(
                    ParsedCandidateTable(
                        name=item.name,
                        stem_label=_clean_stem_label(item.name),
                        df=df_txt,
                        has_original_header=has_hdr,
                        delimiter_desc=delim_desc,
                        n_rows=len(df_txt),
                        n_cols=df_txt.shape[1],
                    )
                )
            else:
                skipped.append(
                    SkippedFileRecord(
                        name=item.name,
                        reason="非标准二维表（多行折行原始记录或纯文本说明），已自动跳过",
                    )
                )

        # Group parsed tables by column count & header signature
        clusters_by_cols: dict[int, list[ParsedCandidateTable]] = {}
        for tbl in parsed_tables:
            clusters_by_cols.setdefault(tbl.n_cols, []).append(tbl)

        all_extracted_col_lists = [cl for lists in names_meta.values() for cl in lists]

        clusters: list[RefineryCluster] = []
        for n_cols, tbls in clusters_by_cols.items():
            # Prefer non-duplicate processed files first in ordering
            tbls_sorted = sorted(tbls, key=lambda t: (t.name.lower().startswith("reprocessed."), t.name.lower()))
            col_names: list[str] = []
            col_source = "原始文件自带表头"

            # Check if any table in this cluster already has real headers
            with_hdr = [t for t in tbls_sorted if t.has_original_header]
            if with_hdr:
                col_names = list(with_hdr[0].df.columns)
            else:
                # Match against `.names` attribute dictionary by exact column count!
                matched_meta = [cl for cl in all_extracted_col_lists if len(cl) == n_cols]
                if matched_meta:
                    col_names = matched_meta[0]
                    col_source = "从 .names 说明文件自动匹配提取"
                else:
                    col_names = [f"col_{i+1:02d}" for i in range(n_cols)]
                    col_source = "无表头原始数据（已自动生成标准列名，支持下方自定义）"

            clusters.append(
                RefineryCluster(
                    cluster_id=f"cols_{n_cols}",
                    n_cols=n_cols,
                    tables=tbls_sorted,
                    inferred_columns=col_names,
                    column_source=col_source,
                )
            )

        # Sort clusters: prioritize metadata-matched / explicit-header / processed multi-column tables
        def _cluster_rank(c: RefineryCluster) -> tuple[int, int, int, int, int]:
            has_real_names = int(
                c.column_source in ("原始文件自带表头", "从 .names 说明文件自动匹配提取")
            )
            has_processed = int(
                any(t.name.lower().startswith("processed.") or "逗号" in t.delimiter_desc or "Excel" in t.delimiter_desc or "Parquet" in t.delimiter_desc for t in c.tables)
            )
            is_rich_table = int(c.n_cols >= 4)
            return (has_real_names, has_processed, is_rich_table, len(c.tables), c.total_rows)

        clusters.sort(key=_cluster_rank, reverse=True)

        return RefineryResult(
            clusters=clusters,
            skipped_files=skipped,
            names_metadata=names_meta,
            needs_refinery_ui=needs_refinery or len(skipped) > 0,
        )

    @classmethod
    def build_refined_dataframe(
        cls,
        cluster: RefineryCluster,
        selected_table_names: Optional[Sequence[str]] = None,
        custom_columns: Optional[Sequence[str]] = None,
        add_source_column: bool = True,
        treat_negative_nine_as_na: bool = False,
    ) -> pd.DataFrame:
        """Merge selected tables in a cluster, apply unified headers, clean dirty tokens, and cast types."""
        chosen = [
            t for t in cluster.tables
            if (selected_table_names is None or t.name in selected_table_names)
        ]
        if not chosen:
            chosen = cluster.tables

        target_cols = list(custom_columns) if (custom_columns and len(custom_columns) == cluster.n_cols) else list(cluster.inferred_columns)
        # Ensure unique non-empty column names
        seen: dict[str, int] = {}
        dedup_cols: list[str] = []
        for idx, c in enumerate(target_cols):
            c_clean = str(c).strip() or f"col_{idx+1:02d}"
            if c_clean in seen:
                seen[c_clean] += 1
                c_clean = f"{c_clean}_{seen[c_clean]}"
            else:
                seen[c_clean] = 0
            dedup_cols.append(c_clean)

        frames: list[pd.DataFrame] = []
        for tbl in chosen:
            part = tbl.df.copy()
            part.columns = dedup_cols
            if add_source_column and len(chosen) > 1:
                part.insert(0, "source_dataset", tbl.stem_label)
            frames.append(part)

        merged = pd.concat(frames, ignore_index=True)
        return normalize_dirty_dataframe(
            merged,
            treat_negative_nine_as_na=treat_negative_nine_as_na,
        )


def refine_path_to_dataframe(
    input_path: Union[str, Path],
    treat_negative_nine_as_na: bool = False,
) -> tuple[pd.DataFrame, RefineryResult, str]:
    """Load and auto-refine a local file, `.zip` archive, or directory of messy dataset files."""
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在: {p}")

    raw_inputs: list[RawFileInput] = []
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.is_file():
                raw_inputs.append(RawFileInput(name=child.name, content=child.read_bytes()))
        dataset_name = p.name
    else:
        raw_inputs.append(RawFileInput(name=p.name, content=p.read_bytes()))
        dataset_name = p.stem

    res = SmartDataRefinery.inspect_files(raw_inputs)
    if not res.clusters:
        raise ValueError("未在输入路径中检出任何有效的二维表格文件。")

    best_cluster = res.clusters[0]
    # By default exclude redundant `reprocessed.*` if corresponding `processed.*` already exists
    existing_stems = {
        t.stem_label for t in best_cluster.tables if not t.name.lower().startswith("reprocessed.")
    }
    default_names = [
        t.name
        for t in best_cluster.tables
        if not (t.name.lower().startswith("reprocessed.") and t.stem_label in existing_stems)
    ]
    refined_df = SmartDataRefinery.build_refined_dataframe(
        best_cluster,
        selected_table_names=default_names,
        add_source_column=(len(default_names) > 1),
        treat_negative_nine_as_na=treat_negative_nine_as_na,
    )
    return refined_df, res, dataset_name
