import os
import sys

FILE_PATH = r"C:\Users\PMLS\Downloads\messy_HR_data.csv"
OUTPUT_PATH = r"C:\Users\PMLS\Downloads\cleaned_HR_data.xlsx"

# Input File Validation 

if not FILE_PATH or not FILE_PATH.strip():
    print("ERROR: FILE_PATH is empty. Please provide a valid file path.")
    sys.exit(1)

FILE_PATH = os.path.abspath(FILE_PATH.strip())

if not os.path.exists(FILE_PATH):
    print(f"ERROR: Input file not found:\n  {FILE_PATH}")
    print("Please check the path and ensure the file exists.")
    sys.exit(1)

if not os.path.isfile(FILE_PATH):
    print(f"ERROR: The path is a directory, not a file:\n  {FILE_PATH}")
    sys.exit(1)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
file_ext = os.path.splitext(FILE_PATH)[1].lower()
if file_ext not in SUPPORTED_EXTENSIONS:
    print(f"ERROR: Unsupported file format '{file_ext}'.")
    print(f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
    sys.exit(1)

if os.path.getsize(FILE_PATH) == 0:
    print(f"ERROR: Input file is empty:\n  {FILE_PATH}")
    sys.exit(1)

print(f"Input file validated: {FILE_PATH}")

# Output Path Handling 
if not OUTPUT_PATH or not OUTPUT_PATH.strip():
    print("ERROR: OUTPUT_PATH is empty. Please provide a valid output path.")
    sys.exit(1)

OUTPUT_PATH = os.path.abspath(OUTPUT_PATH.strip())

# Ensuring output directory exists
output_dir = os.path.dirname(OUTPUT_PATH)
if output_dir and not os.path.exists(output_dir):
    try:
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")
    except PermissionError:
        print(f"ERROR: No permission to create directory:\n  {output_dir}")
        sys.exit(1)

# Prevent overwriting the input file
if os.path.abspath(FILE_PATH) == os.path.abspath(OUTPUT_PATH):
    print("ERROR: OUTPUT_PATH cannot be the same as FILE_PATH.")
    print("Please choose a different name or location for the output.")
    sys.exit(1)

# If output file already exists, auto-version it
if os.path.exists(OUTPUT_PATH):
    base, ext = os.path.splitext(OUTPUT_PATH)
    counter = 1
    while os.path.exists(f"{base}_v{counter}{ext}"):
        counter += 1
    OUTPUT_PATH = f"{base}_v{counter}{ext}"
    print(f"Output file already exists. Saving as: {OUTPUT_PATH}")
else:
    print(f"Output will be saved to: {OUTPUT_PATH}")

# Outlier handling strategy: 'cap' (winsorise) or 'remove' (drop rows)
OUTLIER_METHOD = "cap"

# ── Pipeline 
from utils   import logger, detect_column_types, build_cleaning_report
from cleaner import (
    load_data,
    standardize_columns,
    remove_duplicates,
    clean_text,
    fix_data_types,
    fix_float_precision,
    convert_word_numbers,
    handle_missing_values,
    handle_outliers,
    drop_empty_rows,
    save_data,
)


def run_pipeline(file_path: str,
                 output_path: str,
                 outlier_method: str = OUTLIER_METHOD) -> None:
    """Execute the full data-cleaning pipeline and save the result."""

    output_path = os.path.abspath(output_path)

    logger.info("=" * 60)
    logger.info("  EXCEL DATA CLEANER — PIPELINE START")
    logger.info("=" * 60)
    logger.info(f"  Input  : {file_path}")
    logger.info(f"  Output : {output_path}")          # ← now always logged
    logger.info("=" * 60)

    steps_log: list[str] = []

    # ── Stage 1: Load ──────────────────────────────────────────────────────────
    logger.info("STAGE 1 — Loading data")
    df_original = load_data(file_path)
    df          = df_original.copy()

    # ── Stage 2: Standardise column names ─────────────────────────────────────
    logger.info("STAGE 2 — Standardising column names")
    df, step = standardize_columns(df)
    steps_log.append(step)

    # ── Stage 3: Remove duplicates ─────────────────────────────────────────────
    logger.info("STAGE 3 — Removing duplicates")
    df, step = remove_duplicates(df)
    steps_log.append(step)

    # ── Stage 4: Detect column types ──────────────────────────────────────────
    logger.info("STAGE 4 — Detecting column types")
    col_types = detect_column_types(df)
    logger.info(f"Detected types: {col_types}")
    steps_log.append(f"Column types detected: {col_types}")

    # ── Stage 5: Fix data types ────────────────────────────────────────────────
    logger.info("STAGE 5 — Fixing data types")
    df, step = fix_data_types(df, col_types)
    steps_log.append(step)

    # Re-detect after type coercion (numeric cols may have changed)
    col_types = detect_column_types(df)

    # ── Stage 5b: Convert word numbers ────────────────────────────────────────
    logger.info("STAGE 5b — Converting word-form numbers to digits")
    df, step = convert_word_numbers(df, col_types)
    steps_log.append(step)

    # Re-detect types after word conversion (some text cols may now be numeric)
    col_types = detect_column_types(df)

    # ── Stage 5c: Standardise float precision ──────────────────────────────────
    logger.info("STAGE 5c — Standardising float precision")
    df, step = fix_float_precision(df, col_types)
    steps_log.append(step)

    # ── Stage 6: Clean text ────────────────────────────────────────────────────
    logger.info("STAGE 6 — Cleaning text data")
    df, step = clean_text(df, col_types)
    steps_log.append(step)

    # ── Stage 7: Handle missing values ─────────────────────────────────────────
    logger.info("STAGE 7 — Handling missing values")
    df, step = handle_missing_values(df, col_types)
    steps_log.append(step)

    # ── Stage 8: Handle outliers ───────────────────────────────────────────────
    logger.info(f"STAGE 8 — Handling outliers (method='{outlier_method}')")
    df, step = handle_outliers(df, col_types, method=outlier_method)
    steps_log.append(step)

    # ── Stage 9: Drop empty rows ───────────────────────────────────────────────
    logger.info("STAGE 9 — Dropping fully-empty rows")
    df, step = drop_empty_rows(df)
    steps_log.append(step)

    # ── Stage 10: Save ─────────────────────────────────────────────────────────
    logger.info(f"STAGE 10 — Saving cleaned data to: '{output_path}'")
    saved_path = save_data(df, output_path)           # ← passes local var, not global
    steps_log.append(f"Saved to: {saved_path}")

    # ── Stage 11: Report ───────────────────────────────────────────────────────
    report = build_cleaning_report(df_original, df, steps_log)
    print("\n" + report)

    logger.info("Pipeline complete.")
    print(f"\n✅ Cleaned file saved to: {saved_path}")


# ── CLI entry-point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        # Allow overriding FILE_PATH and OUTPUT_PATH via command-line arguments
        fp  = sys.argv[1] if len(sys.argv) > 1 else FILE_PATH
        out = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH   # ← BUG FIX: accept output path from CLI too
        run_pipeline(file_path=fp, output_path=out)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(2)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(3)