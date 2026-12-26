"""Cleaning step for the diabetes-records spreadsheet.

Policy (pinned down by test_cleaning.py):
  * missing-value tokens -> NaN, no imputation here
  * 0 in glucose / blood pressure / skin thickness / insulin / BMI -> NaN
  * negative values (e.g. the -999 sentinel) and ages above 120 -> NaN
  * unit suffixes, quotes, padding and decimal commas are normalised
  * unknown text raises ValueError instead of silently becoming NaN
  * exact duplicate rows are dropped (first kept)
"""
import math
import re

import pandas as pd

FEATURES = [
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree",
    "age",
]
TARGET = "outcome"
ALL_COLUMNS = FEATURES + [TARGET]

_MISSING_TOKENS = {"?", "n/a", "na", "missing", "null", "none", "zero", ""}
_ZERO_IS_MISSING = {"glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"}
_MAX_AGE = 120
_UNIT_SUFFIX = re.compile(r"\s*(mg/dl|mmhg|kg/m2)$", re.IGNORECASE)

_POSITIVE = {"1", "yes", "pos", "positive", "true"}
_NEGATIVE = {"0", "no", "neg", "negative", "false"}


def _is_empty(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def clean_cell(value, column):
    """Return the cell as a float, or NaN when it is missing / impossible."""
    if column not in FEATURES:
        raise ValueError(f"unknown feature column: {column!r}")
    if _is_empty(value):
        return math.nan

    if isinstance(value, str):
        text = value.strip().strip('"').strip()
        if text.lower() in _MISSING_TOKENS:
            return math.nan
        text = _UNIT_SUFFIX.sub("", text).replace(",", ".")
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"cannot parse {value!r} in column {column!r}") from None
    else:
        number = float(value)

    if number < 0:
        return math.nan
    if number == 0 and column in _ZERO_IS_MISSING:
        return math.nan
    if column == "age" and number > _MAX_AGE:
        return math.nan
    return number


def clean_outcome(value):
    """Map any known spelling of the label to 0 or 1; raise otherwise."""
    if _is_empty(value) or isinstance(value, bool):
        if isinstance(value, bool):
            return int(value)
        raise ValueError(f"missing outcome label: {value!r}")
    text = str(value).strip().lower()
    if text in _POSITIVE:
        return 1
    if text in _NEGATIVE:
        return 0
    raise ValueError(f"unrecognised outcome label: {value!r}")


def clean_dataframe(raw_df):
    """Clean the raw sheet into canonical columns. The input is not modified."""
    if raw_df.shape[1] != len(ALL_COLUMNS):
        raise ValueError(
            f"expected {len(ALL_COLUMNS)} columns, got {raw_df.shape[1]}"
        )
    raw_columns = list(raw_df.columns)  # columns are positional in the sheet
    data = {
        name: [clean_cell(v, name) for v in raw_df[raw_col]]
        for name, raw_col in zip(FEATURES, raw_columns[:8])
    }
    data[TARGET] = pd.Series(
        [clean_outcome(v) for v in raw_df[raw_columns[8]]], dtype="int64"
    )
    cleaned = pd.DataFrame(data, columns=ALL_COLUMNS)
    return cleaned.drop_duplicates().reset_index(drop=True)


def load_clean(path, sheet_name="Data"):
    """Read the spreadsheet (header on sheet row 2) and return the cleaned frame."""
    raw = pd.read_excel(
        path,
        sheet_name=sheet_name,
        header=1,
        dtype=object,
        keep_default_na=False,
        na_filter=False,
    )
    return clean_dataframe(raw)
