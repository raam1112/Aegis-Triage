"""Central configuration, schema contracts, and safety assertions.

Keeping all seeds, split ratios, feature contracts, clinical thresholds, and
plotting constants in a single module prevents silent drift between data
generation, modeling, calibration, conformal prediction, and figure generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Directory layout (resolved relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# Dataset size and four-way split proportions
# ---------------------------------------------------------------------------
N_SAMPLES: int = 20_000

# Four-way stratified split:
#   - train (50%): fit base classifiers only
#   - val   (15%): fit post-hoc probability calibrators (temp scaling / isotonic)
#   - cal   (15%): compute conformal nonconformity quantiles (NEVER touches train/val)
#   - test  (20%): untouched final evaluation of calibration, coverage, and cost
#
# Pitfall prevented: fitting calibrators or conformal quantiles on training data
# (or evaluating on the calibration set) produces over-optimistic ECE and
# invalidates the finite-sample conformal coverage guarantee.
SPLIT_RATIOS: dict[str, float] = {
    "train": 0.50,
    "val": 0.15,
    "cal": 0.15,
    "test": 0.20,
}

# ---------------------------------------------------------------------------
# Schema contracts & protected-attribute firewall
# ---------------------------------------------------------------------------
ID_COLUMN: str = "patient_id"
TARGET_COLUMN: str = "acuity"

CLASS_LABELS: dict[int, str] = {
    0: "Low acuity",
    1: "Medium acuity",
    2: "High acuity",
}
N_CLASSES: int = len(CLASS_LABELS)

NUMERIC_FEATURES: tuple[str, ...] = (
    "heart_rate",
    "systolic_bp",
    "resp_rate",
    "spo2",
    "temperature",
    "pain_score",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("arrival_mode",)
MODEL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ARRIVAL_MODES: tuple[str, ...] = ("walk_in", "ambulance", "transfer")

# Protected attributes are permitted ONLY for fairness/subgroup auditing
# (calibration, conditional coverage, and Mondrian group stratification).
# They must NEVER enter the feature matrix X used to train or score a model.
PROTECTED_ATTRIBUTES: tuple[str, ...] = ("age_band", "sex")
AUDIT_ONLY_COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    TARGET_COLUMN,
    "age_band",
    "sex",
    "subgroup",
    "latent_risk_true",  # Synthetic DGP diagnostic only; never observed clinically
)

AGE_BANDS: tuple[str, ...] = ("18-39", "40-64", "65+")
SEX_VALUES: tuple[str, ...] = ("female", "male")

# Minimum sample size threshold for reliable subgroup estimation in the audit.
# Below n=200, 95% Wilson intervals for a 90% coverage proportion exceed ~8 pp
# full width, and group-conditional conformal quantiles become high-variance.
MIN_RELIABLE_SUBGROUP_N: int = 200

# ---------------------------------------------------------------------------
# Calibration, conformal, and abstention defaults
# ---------------------------------------------------------------------------
ECE_N_BINS: int = 15
CONFORMAL_ALPHA: float = 0.10  # Target 1 - alpha = 90% marginal coverage
WILSON_Z: float = 1.959963984540054  # Two-sided 95% CI normal critical value

# Default clinical cost ratio C_miss / C_ref (swept in Part 4 sensitivity)
DEFAULT_COST_RATIO: float = 20.0
COST_RATIO_GRID: tuple[float, ...] = (5.0, 10.0, 20.0, 50.0, 100.0)

# ---------------------------------------------------------------------------
# Visual styling constants (colorblind-safe Okabe-Ito-inspired clinical palette)
# ---------------------------------------------------------------------------
FIGURE_DPI: int = 200
PALETTE: dict[str, str] = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "sky": "#0284C7",
    "muted": "#94A3B8",
    "bg_light": "#F8FAFC",
}


@dataclass(frozen=True)
class MissingnessSpec:
    """Documents each feature's synthetic missingness mechanism for auditing."""

    column: str
    mechanism: str  # "MCAR" or "MNAR"
    description: str


MISSINGNESS_SPECS: tuple[MissingnessSpec, ...] = (
    MissingnessSpec(
        column="temperature",
        mechanism="MCAR",
        description=(
            "4.0% completely random omission (unrecorded oral probe during "
            "routine intake, independent of physiology and acuity)."
        ),
    ),
    MissingnessSpec(
        column="resp_rate",
        mechanism="MCAR",
        description=(
            "3.0% completely random omission (manual respiratory count skipped "
            "at triage desk, independent of physiology and acuity)."
        ),
    ),
    MissingnessSpec(
        column="pain_score",
        mechanism="MNAR",
        description=(
            "3.0% baseline missingness rising to ~32% when true latent risk is "
            "high (obtunded, hypoxic, or ambulance-critical patients unable to "
            "self-report a 0-10 numeric pain score)."
        ),
    ),
    MissingnessSpec(
        column="spo2",
        mechanism="MNAR",
        description=(
            "1.0% baseline missingness rising to ~14% when true systolic_bp < 95 "
            "mmHg (peripheral hypoperfusion causing pulse oximetry waveform failure)."
        ),
    ),
)


def assert_no_protected_attributes(feature_columns: Iterable[str]) -> None:
    """Hard runtime firewall preventing protected or audit-only columns in X.

    Raises
    ------
    AssertionError
        If any protected attribute, identifier, target, or latent DGP column
        is present in the supplied feature list.
    """
    cols = set(feature_columns)
    forbidden = set(PROTECTED_ATTRIBUTES) | set(AUDIT_ONLY_COLUMNS)
    leaked = sorted(cols.intersection(forbidden))
    assert not leaked, (
        f"Protected or audit-only columns leaked into model features: {leaked}. "
        f"Protected attributes {list(PROTECTED_ATTRIBUTES)} may ONLY be used "
        "for post-hoc auditing."
    )


def validate_split_ratios(ratios: dict[str, float] = SPLIT_RATIOS) -> None:
    """Verify the four-way split proportions sum to 1.0 and are strictly positive."""
    expected_keys = {"train", "val", "cal", "test"}
    assert set(ratios.keys()) == expected_keys, (
        f"Expected split keys {expected_keys}, got {set(ratios.keys())}"
    )
    for name, val in ratios.items():
        assert 0.0 < val < 1.0, f"Split ratio for '{name}' must be in (0, 1), got {val}"
    total = sum(ratios.values())
    assert abs(total - 1.0) < 1e-9, f"Split ratios must sum to 1.0, got {total}"


def ensure_directories() -> None:
    """Create output directories if they do not already exist."""
    for path in (ARTIFACTS_DIR, FIGURES_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def get_feature_columns(columns: Sequence[str] | None = None) -> list[str]:
    """Return validated model feature columns after enforcing the protected firewall."""
    cols = list(MODEL_FEATURES) if columns is None else list(columns)
    assert_no_protected_attributes(cols)
    return cols


# Validate configuration invariants immediately on import.
assert_no_protected_attributes(MODEL_FEATURES)
validate_split_ratios(SPLIT_RATIOS)
