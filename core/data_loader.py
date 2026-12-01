"""Validated CSV and Excel ingestion module for InsightFlow AI.

Always preserves the original uploaded dataset untouched (immutable raw copy).
Handles multi-sheet Excel workbooks, encoding fallbacks, empty files, oversized
uploads, and invalid formats cleanly.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, List, Optional, Tuple, Union

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xlsm"}
LEGACY_EXCEL_EXTENSIONS = {".xls"}


class DataLoadError(ValueError):
    """Raised when an uploaded file fails validation or cannot be parsed."""


@dataclass(frozen=True)
class RawDataset:
    """Immutable container for an uploaded dataset prior to any cleaning."""

    filename: str
    file_format: str
    sheet_name: Optional[str]
    available_sheets: Tuple[str, ...]
    size_bytes: int
    raw_df: pd.DataFrame

    def get_raw_copy(self) -> pd.DataFrame:
        """Return a defensive deep copy so callers cannot mutate the original data."""
        return self.raw_df.copy(deep=True)


def _read_bytes(source: Union[Path, str, bytes, BinaryIO]) -> Tuple[bytes, str]:
    """Extract raw bytes and filename from a path, bytes object, or Streamlit UploadedFile."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise DataLoadError(f"File not found: {path}")
        return path.read_bytes(), path.name

    if isinstance(source, bytes):
        return source, "uploaded_data.csv"

    # File-like object (e.g., Streamlit UploadedFile or io.BytesIO)
    name = getattr(source, "name", "uploaded_data")
    if hasattr(source, "seek"):
        source.seek(0)
    data = source.read()
    if hasattr(source, "seek"):
        source.seek(0)
    if not isinstance(data, (bytes, bytearray)):
        raise DataLoadError("Unsupported upload stream; expected binary file content.")
    return bytes(data), str(name)


def validate_file_metadata(filename: str, data: bytes, max_upload_mb: int = 50) -> str:
    """Validate file extension, non-empty size, size cap, and basic magic bytes."""
    if not data or len(data) == 0:
        raise DataLoadError("The uploaded file is empty (0 bytes).")

    max_bytes = max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        size_mb = len(data) / (1024 * 1024)
        raise DataLoadError(
            f"File size ({size_mb:.1f} MB) exceeds the {max_upload_mb} MB limit."
        )

    ext = Path(filename).suffix.lower()
    if ext in LEGACY_EXCEL_EXTENSIONS:
        raise DataLoadError(
            "Legacy .xls (Excel 97-2003) files are not supported. "
            "Please re-save the workbook as .xlsx or .csv and upload again."
        )
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(
            f"Unsupported file format '{ext or 'none'}'. "
            "Please upload a .csv, .xlsx, or .xlsm file."
        )

    # Magic-byte check for .xlsx/.xlsm (ZIP container starts with PK\x03\x04)
    if ext in {".xlsx", ".xlsm"} and not data[:4].startswith(b"PK\x03\x04"):
        raise DataLoadError(
            f"File '{filename}' has an Excel extension ({ext}) but is not a valid OOXML workbook."
        )

    return ext


def list_excel_sheets(
    source: Union[Path, str, bytes, BinaryIO],
    filename_override: Optional[str] = None,
    max_upload_mb: int = 50,
) -> List[str]:
    """Return all worksheet names for a validated Excel workbook."""
    data, inferred_name = _read_bytes(source)
    filename = filename_override or inferred_name
    ext = validate_file_metadata(filename, data, max_upload_mb=max_upload_mb)

    if ext == ".csv":
        return []

    try:
        with pd.ExcelFile(io.BytesIO(data), engine="openpyxl") as excel:
            return [str(s) for s in excel.sheet_names]
    except Exception as exc:
        raise DataLoadError(f"Could not inspect Excel worksheets: {exc}") from exc


def _parse_csv_bytes(data: bytes) -> pd.DataFrame:
    """Parse CSV bytes with UTF-8/UTF-8-SIG/Latin-1 fallback and empty checks."""
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=encoding)
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError("The CSV file contains no rows or columns.") from exc
        except pd.errors.ParserError as exc:
            raise DataLoadError(f"Malformed CSV structure: {exc}") from exc
        except Exception as exc:
            raise DataLoadError(f"Failed to read CSV file: {exc}") from exc

    raise DataLoadError(f"Could not decode CSV file with supported encodings: {last_error}")


def load_dataset(
    source: Union[Path, str, bytes, BinaryIO],
    sheet_name: Optional[str] = None,
    filename_override: Optional[str] = None,
    max_upload_mb: int = 50,
) -> RawDataset:
    """Validate and load a CSV or Excel file into an immutable RawDataset."""
    data, inferred_name = _read_bytes(source)
    filename = filename_override or inferred_name
    ext = validate_file_metadata(filename, data, max_upload_mb=max_upload_mb)

    available_sheets: Tuple[str, ...] = ()
    selected_sheet: Optional[str] = None

    if ext == ".csv":
        df = _parse_csv_bytes(data)
    else:
        sheets = list_excel_sheets(data, filename_override=filename, max_upload_mb=max_upload_mb)
        if not sheets:
            raise DataLoadError("The Excel workbook contains no worksheets.")
        available_sheets = tuple(sheets)
        selected_sheet = sheet_name if sheet_name is not None else sheets[0]
        if selected_sheet not in available_sheets:
            raise DataLoadError(
                f"Worksheet '{selected_sheet}' not found. Available sheets: {', '.join(available_sheets)}"
            )
        try:
            df = pd.read_excel(io.BytesIO(data), sheet_name=selected_sheet, engine="openpyxl")
        except Exception as exc:
            raise DataLoadError(f"Failed to read worksheet '{selected_sheet}': {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DataLoadError(
            "The selected dataset has no data rows or no columns after parsing."
        )

    # Ensure column names are strings for safe display, without modifying cell values
    df.columns = [str(col) for col in df.columns]

    return RawDataset(
        filename=filename,
        file_format=ext.lstrip("."),
        sheet_name=selected_sheet,
        available_sheets=available_sheets,
        size_bytes=len(data),
        raw_df=df.copy(deep=True),
    )
