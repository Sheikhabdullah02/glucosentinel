"""Test-first specification for the diabetes-records cleaner.

Every example below is a value that actually occurs in
patients.xlsx (sheet "Data", header on sheet row 2).

Interface under test (module ``cleaning``):

    clean_cell(value, column) -> float      # number, or float("nan") for missing
    clean_outcome(value)      -> int        # 0 or 1; ValueError if unrecognised
    clean_dataframe(raw_df)   -> DataFrame  # canonical columns, deduplicated

Policy decisions this file pins down (change the constants, not the tests):

* Missing-value tokens ("?", "N/A", "n/a", "missing", "null", "None", "zero")
  become NaN. The cleaner does NOT impute; imputation belongs after the
  train/test split so no information leaks.
* A 0 in glucose, blood pressure, skin thickness, insulin or BMI is a missing
  reading, not a measurement (nobody has 0 mmHg), so it becomes NaN.
  A 0 in pregnancies is a real value and stays 0. The text "zero" in the
  insulin column therefore means the same as a numeric 0: NaN.
* The sentinel -999 and impossible ages (-25, 500) become NaN.
* Unit suffixes (mg/dL, mmHg, kg/m2), stray quotes, padding spaces and decimal
  commas are stripped / normalised.
* Exact duplicate rows are dropped (first occurrence kept): 776 -> 768 rows,
  which gives 268 positives, the well-known Pima dataset shape.
"""
import math
import os
from pathlib import Path

import pandas as pd
import pytest

import cleaning  # noqa: F401
from cleaning import clean_cell, clean_dataframe, clean_outcome

DATA_PATH = Path(
    os.environ.get(
        "PATIENT_DATA", Path(__file__).parents[1] / "data" / "patients.xlsx"
    )
)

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

# Raw headers exactly as they appear in the file (note padding / odd casing).
RAW_HEADERS = [
    "Pregnancies ",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    " Age ",
    "Outcome / Target",
]

NAN = None  # shorthand used in the case tables: "expected result is NaN"

# --------------------------------------------------------------------------
# 1. Cell-level examples: (column, raw cell value, expected number or NaN)
# --------------------------------------------------------------------------
CELL_CASES = [
    # --- pregnancies: ints, quoted ints, "? " with trailing space ---------
    ("pregnancies", 6, 6.0),
    ("pregnancies", 17, 17.0),
    ("pregnancies", '"2"', 2.0),
    ("pregnancies", '"11"', 11.0),
    ("pregnancies", 0, 0.0),            # a real zero: NOT missing here
    ("pregnancies", '"0"', 0.0),
    ("pregnancies", "? ", NAN),
    # --- glucose: "NNN mg/dL" strings, several missing tokens, zeros ------
    ("glucose", 148, 148.0),
    ("glucose", "116 mg/dL", 116.0),
    ("glucose", "44 mg/dL", 44.0),      # low but genuine; must survive
    ("glucose", "196 mg/dL", 196.0),
    ("glucose", "?", NAN),
    ("glucose", "N/A", NAN),
    ("glucose", "missing", NAN),
    ("glucose", "null", NAN),
    ("glucose", 0, NAN),                # impossible glucose
    # --- blood pressure: mmHg strings, tokens, zeros, -999 sentinel -------
    ("blood_pressure", 72, 72.0),
    ("blood_pressure", "74 mmHg", 74.0),
    ("blood_pressure", "110 mmHg", 110.0),
    ("blood_pressure", "0 mmHg", NAN),
    ("blood_pressure", 0, NAN),
    ("blood_pressure", "-999", NAN),
    ("blood_pressure", "n/a", NAN),
    ("blood_pressure", "None", NAN),
    ("blood_pressure", "?", NAN),
    # --- skin thickness: plain ints ---------------------------------------
    ("skin_thickness", 35, 35.0),
    ("skin_thickness", 99, 99.0),       # extreme but present in the data; keep
    ("skin_thickness", 0, NAN),
    # --- insulin: "N/A", the word "zero", numeric zero --------------------
    ("insulin", 94, 94.0),
    ("insulin", 846, 846.0),            # largest real value; keep
    ("insulin", "N/A", NAN),
    ("insulin", "zero", NAN),           # same meaning as numeric 0
    ("insulin", 0, NAN),
    # --- BMI: floats, ints, "kg/m2" strings, decimal commas, padding ------
    ("bmi", 33.6, 33.6),
    ("bmi", 32, 32.0),
    ("bmi", "28.1 kg/m2", 28.1),
    ("bmi", "52.9 kg/m2", 52.9),
    ("bmi", "43,1", 43.1),
    ("bmi", "25,0", 25.0),
    ("bmi", " missing ", NAN),
    ("bmi", "0,0", NAN),                # decimal-comma zero is still a zero
    ("bmi", 0, NAN),
    # --- diabetes pedigree: quoted floats and decimal commas --------------
    ("diabetes_pedigree", 0.672, 0.672),
    ("diabetes_pedigree", '"0.627"', 0.627),
    ("diabetes_pedigree", '"0.93"', 0.93),
    ("diabetes_pedigree", '"0.2"', 0.2),
    ("diabetes_pedigree", "0,351", 0.351),
    ("diabetes_pedigree", "1,222", 1.222),
    ("diabetes_pedigree", "0,13", 0.13),
    ("diabetes_pedigree", "0,3", 0.3),
    # --- age: ints, plus two impossible values ----------------------------
    ("age", 50, 50.0),
    ("age", 21, 21.0),
    ("age", 81, 81.0),                  # oldest real patient; keep
    ("age", -25, NAN),
    ("age", 500, NAN),
]


@pytest.mark.parametrize(
    "column, raw, expected",
    CELL_CASES,
    ids=[f"{c}:{r!r}" for c, r, _ in CELL_CASES],
)
def test_clean_cell(column, raw, expected):
    result = clean_cell(raw, column)
    if expected is NAN:
        assert isinstance(result, float) and math.isnan(result)
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("column", FEATURES)
@pytest.mark.parametrize("empty", [None, float("nan")])
def test_clean_cell_passes_through_already_empty_cells(column, empty):
    # Loading with pandas defaults turns "N/A"/"null"/"None" into NaN before
    # the cleaner ever sees them; those must stay NaN, not crash.
    assert math.isnan(clean_cell(empty, column))


def test_clean_cell_rejects_unknown_column():
    with pytest.raises(ValueError):
        clean_cell(1, "not_a_column")


@pytest.mark.parametrize(
    "column, raw",
    [("glucose", "abc"), ("bmi", "28.1 lbs"), ("age", "fifty")],
)
def test_clean_cell_unparseable_text_is_an_error_not_silent_nan(column, raw):
    # Only the known missing tokens may become NaN silently; anything else we
    # have not seen should be loud so new dirt in the data gets noticed.
    with pytest.raises(ValueError):
        clean_cell(raw, column)


# --------------------------------------------------------------------------
# 2. Outcome spellings: (raw, expected 0/1)
# --------------------------------------------------------------------------
OUTCOME_CASES = [
    # positive spellings
    ("Positive", 1),
    ("Pos", 1),
    ("Yes", 1),
    (" true ", 1),
    ("1", 1),
    (1, 1),
    # negative spellings
    ("Negative", 0),
    ("Neg", 0),
    ("No", 0),
    (" false ", 0),
    ("0", 0),
    (0, 0),
]


@pytest.mark.parametrize(
    "raw, expected", OUTCOME_CASES, ids=[repr(r) for r, _ in OUTCOME_CASES]
)
def test_clean_outcome(raw, expected):
    result = clean_outcome(raw)
    assert result == expected
    assert isinstance(result, int) and not isinstance(result, bool)


@pytest.mark.parametrize("raw", ["maybe", "", "2", 2, None, float("nan")])
def test_clean_outcome_rejects_unknown_or_missing_labels(raw):
    # The target is never imputed: an unrecognised label must fail loudly.
    with pytest.raises(ValueError):
        clean_outcome(raw)


# --------------------------------------------------------------------------
# 3. Whole-dataframe checks, run against the real file
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def raw_df():
    if not DATA_PATH.exists():
        pytest.skip(f"needs the patient file, which is not shared: {DATA_PATH} (or set PATIENT_DATA)")
    # Header is on sheet row 2 (row 1 is blank). Defaults are switched off so
    # tokens such as "N/A", "None" and "null" reach the cleaner as text.
    return pd.read_excel(
        DATA_PATH,
        sheet_name="Data",
        header=1,
        dtype=object,
        keep_default_na=False,
        na_filter=False,
    )


@pytest.fixture(scope="module")
def cleaned(raw_df):
    return clean_dataframe(raw_df.copy())


def test_raw_file_is_what_the_tests_assume(raw_df):
    assert list(raw_df.columns) == RAW_HEADERS
    assert len(raw_df) == 776


def test_cleaner_does_not_mutate_its_input(raw_df):
    before = raw_df.copy(deep=True)
    clean_dataframe(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_columns_are_canonical_and_ordered(cleaned):
    assert list(cleaned.columns) == ALL_COLUMNS


def test_row_count_is_776_minus_8_exact_duplicates(cleaned):
    assert len(cleaned) == 768


def test_no_duplicate_rows_remain(cleaned):
    assert not cleaned.duplicated().any()


def test_index_is_reset(cleaned):
    assert list(cleaned.index) == list(range(len(cleaned)))


def test_dtypes(cleaned):
    for col in FEATURES:
        assert pd.api.types.is_float_dtype(cleaned[col]), col
    assert pd.api.types.is_integer_dtype(cleaned[TARGET])


def test_outcome_is_binary_complete_and_matches_known_balance(cleaned):
    assert cleaned[TARGET].notna().all()
    assert set(cleaned[TARGET].unique()) == {0, 1}
    assert int(cleaned[TARGET].sum()) == 268  # positives among the 768 rows


def test_no_negative_values(cleaned):
    assert not (cleaned[FEATURES] < 0).any().any()  # kills -999 and age -25


def test_zero_is_missing_for_columns_where_zero_is_impossible(cleaned):
    for col in ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]:
        assert not (cleaned[col] == 0).any(), col
    # ...but zero pregnancies is a genuine value and must remain.
    assert (cleaned["pregnancies"] == 0).any()


# Generous physiological bounds; every genuine value in the file fits inside.
PLAUSIBLE_RANGES = {
    "pregnancies": (0, 20),
    "glucose": (40, 400),
    "blood_pressure": (20, 200),
    "skin_thickness": (1, 100),
    "insulin": (1, 1000),
    "bmi": (10, 70),
    "diabetes_pedigree": (0.05, 2.5),
    "age": (18, 100),
}


@pytest.mark.parametrize("column", FEATURES)
def test_values_are_in_plausible_range(cleaned, column):
    lo, hi = PLAUSIBLE_RANGES[column]
    observed = cleaned[column].dropna()
    assert len(observed) > 0
    assert observed.between(lo, hi).all(), (
        column,
        observed.min(),
        observed.max(),
    )


def test_genuine_extremes_are_not_clipped_or_dropped(cleaned):
    assert cleaned["insulin"].max() == pytest.approx(846)
    assert cleaned["age"].max() == pytest.approx(81)
    assert cleaned["glucose"].min() == pytest.approx(44)
    assert cleaned["bmi"].max() == pytest.approx(67.1)
    assert cleaned["blood_pressure"].min() == pytest.approx(24)


# Exact number of missing cells per column after cleaning (768 rows), i.e. the
# cleaner turned every missing token / impossible value into NaN and nothing
# else, and did not impute.
EXPECTED_NAN_COUNTS = {
    "pregnancies": 25,
    "glucose": 39,
    "blood_pressure": 63,
    "skin_thickness": 227,
    "insulin": 410,
    "bmi": 30,
    "diabetes_pedigree": 0,
    "age": 2,
    "outcome": 0,
}


def test_missing_value_counts_per_column(cleaned):
    assert cleaned.isna().sum().to_dict() == EXPECTED_NAN_COUNTS


def test_first_rows_are_cleaned_and_kept_in_original_order(cleaned):
    nan = float("nan")
    expected = pd.DataFrame(
        [
            # raw: 6, 148, 72, 35, 0, 33.6, '"0.627"', 50, 'Positive'
            [6, 148, 72, 35, nan, 33.6, 0.627, 50, 1],
            # raw: 1, 85, 66, 29, 0, 26.6, '0,351', 31, 'Negative'
            [1, 85, 66, 29, nan, 26.6, 0.351, 31, 0],
            # raw: 8, 183, 64, 0, 0, 23.3, 0.672, 32, 1
            [8, 183, 64, nan, nan, 23.3, 0.672, 32, 1],
            # raw: 1, 89, 66, 23, 94, '28.1 kg/m2', 0.167, 21, 0
            [1, 89, 66, 23, 94, 28.1, 0.167, 21, 0],
        ],
        columns=ALL_COLUMNS,
    )
    head = cleaned.head(4)
    pd.testing.assert_frame_equal(
        head[FEATURES],
        expected[FEATURES].astype("float64"),
        check_index_type=False,
    )
    assert head[TARGET].tolist() == expected[TARGET].tolist()
