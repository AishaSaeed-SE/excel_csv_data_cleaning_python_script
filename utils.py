
import os
import logging
from datetime import datetime
import pandas as pd
import numpy as np


# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logger(name: str = "ExcelCleaner") -> logging.Logger:
    """Configure and return a logger with console + file output."""
    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    log_file = f"cleaning_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


logger = setup_logger()


# ── File Validation ────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

def validate_file(file_path: str) -> str:
   
    abs_path = os.path.abspath(file_path)

    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"File not found: {abs_path}")

    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    logger.info(f"File validated: {abs_path}")
    return abs_path


# ── Column Type Detection ──────────────────────────────────────────────────────

def detect_column_types(df: pd.DataFrame) -> dict:
    
    types: dict = {}

    for col in df.columns:
        col_lower = col.lower()
        series = df[col].dropna()

        if pd.api.types.is_numeric_dtype(df[col]):
            types[col] = "numeric"

        elif pd.api.types.is_datetime64_any_dtype(df[col]) or \
                any(kw in col_lower for kw in ("date", "time", "dob", "birth")):
            types[col] = "datetime"

        elif any(kw in col_lower for kw in ("email", "mail", "e-mail")):
            types[col] = "email"

        elif any(kw in col_lower for kw in ("name", "first", "last", "fullname")):
            types[col] = "name"

        else:
            # Check if the column looks like emails by content
            if len(series) > 0:
                email_ratio = series.astype(str).str.contains(
                    r"^[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}$", regex=True
                ).mean()
                types[col] = "email" if email_ratio > 0.6 else "text"
            else:
                types[col] = "text"

    return types


# ── Reporting ──────────────────────────────────────────────────────────────────

def build_cleaning_report(original: pd.DataFrame,
                           cleaned: pd.DataFrame,
                           steps: list[str]) -> str:
    """
    Generate a human-readable summary comparing original vs cleaned DataFrames.
    """
    orig_rows, orig_cols = original.shape
    clean_rows, clean_cols = cleaned.shape
    removed_rows = orig_rows - clean_rows
    orig_nulls = int(original.isnull().sum().sum())
    clean_nulls = int(cleaned.isnull().sum().sum())

    lines = [
        "=" * 60,
        "       EXCEL DATA CLEANER — CLEANING REPORT",
        "=" * 60,
        f"  Original shape : {orig_rows} rows × {orig_cols} cols",
        f"  Cleaned shape  : {clean_rows} rows × {clean_cols} cols",
        f"  Rows removed   : {removed_rows}",
        f"  Nulls before   : {orig_nulls}",
        f"  Nulls after    : {clean_nulls}",
        f"  Nulls resolved : {orig_nulls - clean_nulls}",
        "-" * 60,
        "  STEPS APPLIED:",
    ]
    for i, step in enumerate(steps, 1):
        lines.append(f"   {i:02d}. {step}")
    lines.append("=" * 60)

    report = "\n".join(lines)
    logger.info("\n" + report)
    return report


# ── Missing-Value Threshold Helper ─────────────────────────────────────────────

def missing_ratio(series: pd.Series) -> float:
    """Return the fraction of NaN values in a Series."""
    return series.isnull().mean()
