import os
import re
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler

from utils import (
    validate_file,
    detect_column_types,
    missing_ratio,
    logger,
)


# ── 1. Load Data ───────────────────────────────────────────────────────────────

def load_data(file_path: str) -> pd.DataFrame:
    """
    Validate and load a .csv or .xlsx file into a pandas DataFrame.
    """
    path = validate_file(file_path)
    ext  = os.path.splitext(path)[1].lower()

    try:
        if ext == ".csv":
            df = pd.read_csv(path, encoding="utf-8", on_bad_lines="warn")
        else:                         # .xlsx / .xls
            df = pd.read_excel(path, engine="openpyxl")

        logger.info(f"Loaded {df.shape[0]} rows × {df.shape[1]} cols from '{path}'")
        return df

    except Exception as exc:
        logger.error(f"Failed to load file: {exc}")
        raise


# ── 2. Standardise Column Names ────────────────────────────────────────────────

def standardize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    before = list(df.columns)
    df.columns = (
        df.columns
          .str.strip()
          .str.lower()
          .str.replace(r"[\s\-/\\]+", "_", regex=True)
          .str.replace(r"[^\w]", "", regex=True)
    )
    after = list(df.columns)
    changed = [(b, a) for b, a in zip(before, after) if b != a]
    step = f"Standardised {len(changed)} column name(s)"
    if changed:
        logger.debug("Column renames: " + ", ".join(f"'{b}'→'{a}'" for b, a in changed))
    logger.info(step)
    return df, step


# ── 3. Remove Duplicates ───────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    step = f"Removed {removed} duplicate row(s)"
    logger.info(step)
    return df, step


# ── 4. Clean Text Data ─────────────────────────────────────────────────────────

def clean_text(df: pd.DataFrame,
               col_types: dict) -> tuple[pd.DataFrame, str]:
    cleaned_cols: list[str] = []

    for col, ctype in col_types.items():
        if col not in df.columns:
            continue

        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype(str).str.strip().replace("nan", np.nan)

            if ctype == "name":
                df[col] = df[col].str.title()
                cleaned_cols.append(f"{col}(name→TitleCase)")
            elif ctype == "email":
                df[col] = df[col].str.lower()
                cleaned_cols.append(f"{col}(email→lower)")
            else:
                cleaned_cols.append(f"{col}(stripped)")

    step = f"Text cleaned on {len(cleaned_cols)} column(s)"
    logger.info(step)
    return df, step


# ── 5. Fix Data Types ──────────────────────────────────────────────────────────

def fix_data_types(df: pd.DataFrame,
                   col_types: dict) -> tuple[pd.DataFrame, str]:
    fixed: list[str] = []

    for col, ctype in col_types.items():
        if col not in df.columns:
            continue

        if ctype == "numeric" and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            fixed.append(f"{col}→numeric")

        elif ctype == "datetime" and not pd.api.types.is_datetime64_any_dtype(df[col]):
            
            DATE_FORMATS = [
                "%Y-%m-%d",   # 2019-12-01
                "%m/%d/%Y",   # 1/15/2020
                "%d/%m/%Y",   # 15/01/2020
                "%d-%b-%y",   # 5-Apr-18
                "%d-%b-%Y",   # 5-Apr-2018
                "%Y.%m.%d",   # 2019.12.01
                "%d.%m.%Y",   # 15.01.2020
                "%m-%d-%Y",   # 01-15-2020
                "%b %d, %Y",  # Apr 5, 2018
                "%d %b %Y",   # 05 Apr 2018
                "%Y/%m/%d",   # 2020/01/15
            ]

            
            parsed = pd.to_datetime(df[col], errors="coerce")

            
            for fmt in DATE_FORMATS:
                if parsed.isna().sum() == 0:
                    break                          
                mask = parsed.isna()
                attempt = pd.to_datetime(
                    df[col].where(mask),           
                    errors="coerce",
                )
                parsed = parsed.where(~mask, attempt)   

            recovered = parsed.notna().sum()
            total     = len(df[col].dropna())
            logger.info(
                f"Date parsing '{col}': {recovered}/{total} values parsed "
                f"({parsed.isna().sum()} remain NaT)"
            )

            
            df[col] = parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), other=pd.NA)
            fixed.append(f"{col}→datetime")

    step = f"Fixed data types on {len(fixed)} column(s)"
    if fixed:
        logger.debug("Type fixes: " + ", ".join(fixed))
    logger.info(step)
    return df, step


def fix_float_precision(df: pd.DataFrame, col_types: dict) -> tuple[pd.DataFrame, str]:
    fixed = []

    
    INTEGER_HINTS = (
        "age", "count", "qty", "quantity", "year", "month", "day",
        "num", "number", "id", "rank", "score", "grade", "level",
        "cholesterol", "glucose", "bmi", "pulse", "heart_rate",
        "bp", "pressure", "children", "dependents", "visits", "days",
    )

    for col, ctype in col_types.items():
        if ctype != "numeric" or col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        non_null = df[col].dropna()
        if len(non_null) == 0:
            continue

        col_lower = col.lower()
        all_whole    = (non_null % 1 == 0).all()
        integer_hint = any(hint in col_lower for hint in INTEGER_HINTS)

        if all_whole or integer_hint:
            # Use pandas nullable Int64 so NaN is preserved (regular int can't hold NaN)
            df[col] = df[col].round(0).astype("Int64")
            fixed.append(f"{col}(→integer)")
            logger.debug(f"Cast '{col}' to integer (all_whole={all_whole}, hint={integer_hint})")
            continue

        
        def count_decimals(val):
            try:
                s = str(round(float(val), 10)).rstrip('0')
                return len(s.split('.')[1]) if '.' in s else 0
            except Exception:
                return 0

        decimal_counts = non_null.apply(count_decimals)
        most_common_precision = int(decimal_counts.mode().iloc[0]) if len(decimal_counts) else 2
        most_common_precision = min(most_common_precision, 2)

        df[col] = df[col].round(most_common_precision)
        fixed.append(f"{col}(→{most_common_precision}dp)")

    step = f"Float precision standardised on {len(fixed)} column(s): {', '.join(fixed)}"
    logger.info(step)
    return df, step



def convert_word_numbers(df: pd.DataFrame, col_types: dict) -> tuple[pd.DataFrame, str]:
    try:
        from word2number import w2n
    except ImportError:
        logger.warning("'word2number' not installed. Run: pip install word2number")
        return df, "Word-number conversion skipped (word2number not installed)"

    converted_cols = []

    def try_convert(val):
        if pd.isna(val):
            return val
        s = str(val).strip()
        try:
            return float(s)
        except ValueError:
            pass
        try:
            return float(w2n.word_to_num(s.lower()))
        except Exception:
            return val

    word_pattern = re.compile(
        r'\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|'
        r'eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|'
        r'eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|'
        r'eighty|ninety|hundred|thousand|million|billion)\b', re.IGNORECASE
    )

    for col, ctype in col_types.items():
        if col not in df.columns:
            continue
        if ctype not in ("text", "numeric"):
            continue

        series = df[col].dropna().astype(str)
        if len(series) == 0:
            continue

        word_ratio = series.apply(lambda x: bool(word_pattern.search(x))).mean()
        if word_ratio >= 0.10:
            df[col] = df[col].apply(try_convert)
            original = df[col].copy()
            converted = pd.to_numeric(df[col], errors="coerce")
            df[col] = converted.where(converted.notna(), original)
            converted_cols.append(f"{col}({word_ratio:.0%} words)")

    step = (f"Word-number conversion on {len(converted_cols)} column(s): "
            + ", ".join(converted_cols) if converted_cols
            else "No word-number columns detected")
    logger.info(step)
    return df, step



_KNN_THRESHOLD  = 0.15
_DROP_THRESHOLD = 0.70
_KNN_NEIGHBOURS = 5


def handle_missing_values(df: pd.DataFrame,
                           col_types: dict) -> tuple[pd.DataFrame, str]:
    steps_detail: list[str] = []
    LEAVE_EMPTY_KEYWORDS = (
        "email", "mail", "phone", "mobile", "cell", "fax",
        "address", "addr", "street", "city", "zip", "postal",
        "postcode", "url", "website", "link", "contact",
    )

    def is_identity_col(col_name: str, col_type: str) -> bool:
        col_lower = col_name.lower()
        if col_type == "email":
            return True
        return any(kw in col_lower for kw in LEAVE_EMPTY_KEYWORDS)

    num_cols = [c for c, t in col_types.items()
                if t == "numeric" and c in df.columns]
    cat_cols = [c for c, t in col_types.items()
                if t in ("text", "email", "name") and c in df.columns]

    for col in cat_cols:
        ratio = missing_ratio(df[col])
        if ratio == 0:
            continue

        
        if is_identity_col(col, col_types.get(col, "")):
            steps_detail.append(f"'{col}': left empty (identity/contact column)")
            logger.info(f"Skipped imputation for identity column '{col}' — left as NaN")
            continue

        if ratio > _DROP_THRESHOLD:
            df.drop(columns=[col], inplace=True)
            steps_detail.append(f"Dropped '{col}' ({ratio:.0%} missing)")
            continue
        mode_vals = df[col].mode(dropna=True)
        fill_val  = mode_vals.iloc[0] if len(mode_vals) else "Unknown"
        df[col] = df[col].fillna(fill_val)
        steps_detail.append(f"'{col}': {ratio:.0%} missing → filled with mode='{fill_val}'")

    num_cols = [c for c in num_cols if c in df.columns]
    cols_for_knn    = []
    cols_for_median = []

    for col in num_cols:
        ratio = missing_ratio(df[col])
        if ratio == 0:
            continue
        if ratio > _DROP_THRESHOLD:
            df.drop(columns=[col], inplace=True)
            steps_detail.append(f"Dropped '{col}' ({ratio:.0%} missing)")
        elif ratio > _KNN_THRESHOLD:
            cols_for_knn.append(col)
        else:
            cols_for_median.append(col)

    for col in cols_for_median:
        med = df[col].median()
        non_null = df[col].dropna()
        is_integer_col = (non_null == non_null.round(0)).all()

        if is_integer_col:
            fill_val = round(med)
            df[col] = df[col].fillna(fill_val).astype("Int64")
            steps_detail.append(f"'{col}': filled with median={fill_val} (integer)")
        else:
           df[col] = df[col].fillna(med)
           steps_detail.append(f"'{col}': filled with median={med:.4g} (float)")
    
    if cols_for_knn:
        logger.info(f"Applying KNN imputer on {len(cols_for_knn)} column(s): {cols_for_knn}")
        subset = df[cols_for_knn].copy()
        scaler = MinMaxScaler()
        scaled = pd.DataFrame(
            scaler.fit_transform(subset),
            columns=cols_for_knn,
            index=df.index,
        )
        imputer = KNNImputer(n_neighbors=_KNN_NEIGHBOURS)
        imputed = pd.DataFrame(
            imputer.fit_transform(scaled),
            columns=cols_for_knn,
            index=df.index,
        )
        restored = pd.DataFrame(
            scaler.inverse_transform(imputed),
            columns=cols_for_knn,
            index=df.index,
        )
        for col in cols_for_knn:
          non_null = df[col].dropna()
          is_integer_col = (non_null == non_null.round(0)).all()
    
          if is_integer_col:
            df[col] = restored[col].round(0).astype("Int64")
          else:
           df[col] = restored[col]
        steps_detail.append(f"KNN imputation (k={_KNN_NEIGHBOURS}) on: {', '.join(cols_for_knn)}")

    step = (
        f"Missing values handled across {len(cat_cols) + len(num_cols)} column(s): "
        + "; ".join(steps_detail) if steps_detail
        else "No missing values found"
    )
    logger.info("Missing value handling complete.")
    return df, step


# ── 7. Handle Outliers 

def handle_outliers(df: pd.DataFrame,
                    col_types: dict,
                    method: str = "cap") -> tuple[pd.DataFrame, str]:
    num_cols = [c for c, t in col_types.items()
                if t == "numeric" and c in df.columns
                and pd.api.types.is_numeric_dtype(df[c])]

    if not num_cols:
        step = "Outlier handling skipped (no numeric columns)"
        logger.info(step)
        return df, step

    total_outliers = 0
    outlier_mask   = pd.Series(False, index=df.index)

    for col in num_cols:
        q1  = df[col].quantile(0.25)
        q3  = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        is_outlier = (df[col] < lower) | (df[col] > upper)
        n_out      = is_outlier.sum()
        total_outliers += n_out

        if n_out == 0:
            continue

        if method == "cap":
            df[col] = df[col].clip(lower=lower, upper=upper)
            logger.debug(f"Winsorised '{col}': {n_out} value(s) → [{lower:.4g}, {upper:.4g}]")
        else:
            outlier_mask = outlier_mask | is_outlier

    if method == "remove" and outlier_mask.any():
        before = len(df)
        df     = df[~outlier_mask].reset_index(drop=True)
        logger.info(f"Removed {before - len(df)} outlier row(s)")

    step = (
        f"Outlier handling ({method}): {total_outliers} outlier(s) detected "
        f"across {len(num_cols)} numeric column(s)"
    )
    logger.info(step)
    return df, step


# ── 8. Drop Empty Rows 

def drop_empty_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    before  = len(df)
    df      = df.dropna(how="all").reset_index(drop=True)
    removed = before - len(df)
    step    = f"Removed {removed} fully-empty row(s)"
    logger.info(step)
    return df, step


# ── 9. Save Data
def save_data(df: pd.DataFrame, output_path: str = "cleaned_data.xlsx") -> str:
    
    # ── FIX 1: Always work with the absolute path 
    abs_out = os.path.abspath(output_path)
    logger.info(f"save_data() resolved output path: '{abs_out}'")

    if df.empty:
        raise ValueError("Cannot save: cleaned DataFrame is empty.")

    # ── FIX 2: Ensure the output directory exists 
    output_dir = os.path.dirname(abs_out)
    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir, exist_ok=True)
            logger.info(f"Created output directory: '{output_dir}'")
        except PermissionError:
            raise PermissionError(f"No permission to create directory: '{output_dir}'")

    df = df.copy()
    for col in df.select_dtypes(include=["datetimetz"]).columns:
        df[col] = df[col].dt.tz_localize(None)
        logger.debug(f"Stripped timezone from column '{col}' before saving.")

    try:
        with pd.ExcelWriter(abs_out, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Cleaned_Data")

            ws = writer.sheets["Cleaned_Data"]
            for col_cells in ws.columns:
                max_len = max(
                    (len(str(cell.value)) for cell in col_cells if cell.value),
                    default=10,
                )
                ws.column_dimensions[col_cells[0].column_letter].width = min(max_len + 4, 50)

        # ── FIX 4: Verify the file actually landed on disk ────────────────────
        if not os.path.exists(abs_out):
            raise FileNotFoundError(
                f"Save appeared to succeed but file is missing on disk: '{abs_out}'\n"
                "Check that the directory is writable and not on a read-only mount."
            )

        size_kb = os.path.getsize(abs_out) / 1024
        if size_kb == 0:
            raise IOError(f"File was created but is 0 bytes — write failed: '{abs_out}'")

        logger.info(f"✅ Cleaned data saved → '{abs_out}'  ({size_kb:.1f} KB)")
        return abs_out

    except PermissionError:
        raise PermissionError(
            f"Cannot write to '{abs_out}'.\n"
            "Make sure the file is not already open in Excel and that you have write permission."
        )
    except Exception as exc:
        logger.error(f"Failed to save file: {exc}")
        raise