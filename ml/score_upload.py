"""
Validate and score one uploaded machine dataset.

Accepted inputs
---------------
1. Model-ready table (CSV/TXT, or a ZIP containing one such table):
   a ``timestamp`` column plus the 194 columns in feature_columns.json.
2. Raw IMS-style snapshots: a ZIP of files named YYYY.MM.DD.HH.MM.SS.
   Each snapshot must contain 20,480 rows and 1 or 2 numeric channels
   (one bearing). Features are extracted with the same functions used
   to train the models.

The script prints one JSON object to stdout. Progress goes to stderr.

Usage:
    python score_upload.py <file> --mode validate
    python score_upload.py <file> --mode score
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parent
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from add_temporal_features import TEMPORAL_FEATURES, add_temporal_features  # noqa: E402
from dataset_config import load_dataset_spec  # noqa: E402
from extract_features import (  # noqa: E402
    SIGNAL_LENGTH,
    TIMESTAMP_PATTERN,
    combine_channel_features,
    extract_channel_features,
    parse_timestamp,
)
from failure_classifier_infer import load_classifier  # noqa: E402
from isolation_forest_infer import load_detector  # noqa: E402
from refine_features import REMOVE_FEATURES_CANDIDATES  # noqa: E402
from rul_regressor_infer import load_regressor  # noqa: E402
from scoring_utils import FeatureSchemaError, validate_feature_matrix  # noqa: E402

FEATURE_PATH = ML_ROOT / "models" / "isolation_forest" / "feature_columns.json"
THRESHOLD_PATH = ML_ROOT / "models" / "failure_classifier" / "threshold.json"
BASELINE_PATH = ML_ROOT / "models" / "isolation_forest" / "baseline_score_summary.csv"
METRICS_CLASSIFIER = ML_ROOT / "models" / "failure_classifier" / "metrics.csv"
METRICS_IF = ML_ROOT / "models" / "isolation_forest" / "metrics.json"
METRICS_RUL = ML_ROOT / "models" / "rul_regressor" / "metrics.csv"
SELECTED_IF = ML_ROOT / "models" / "isolation_forest" / "selected_model.json"

BAND_COLS = [
    "band_energy_0_500_mean",
    "band_energy_500_1000_mean",
    "band_energy_1000_2000_mean",
    "band_energy_2000_4000_mean",
]
MAX_ZIP_MEMBERS = 20000
MAX_ZIP_BYTES = 400 * 1024 * 1024
MIN_ROWS = 2


class UploadError(ValueError):
    """The uploaded file cannot be scored."""


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=True))
    sys.stdout.write("\n")


def fail(message: str, **extra) -> dict:
    body = {
        "ok": False,
        "status": "rejected",
        "message": message[:1000],
        "rows": extra.get("rows"),
        "columns": extra.get("columns"),
        "kind": extra.get("kind", "unknown"),
    }
    return body


def load_features() -> list[str]:
    return list(json.loads(FEATURE_PATH.read_text(encoding="utf-8")))


def round_value(value, digits=4):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def safe_zip_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = []
    total = 0
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if name.endswith("/"):
            continue
        parts = Path(name).parts
        if name.startswith("/") or ".." in parts:
            raise UploadError("ZIP contains an unsafe file path.")
        total += int(info.file_size or 0)
        if total > MAX_ZIP_BYTES:
            raise UploadError("ZIP is larger than 400 MB after extraction.")
        members.append(info)
        if len(members) > MAX_ZIP_MEMBERS:
            raise UploadError("ZIP contains too many files.")
    return members


def read_table(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise UploadError(f"The table could not be read: {exc}") from exc
    if frame.shape[1] <= 1:
        raise UploadError("The file does not contain a comma-separated table.")
    frame.columns = [str(col).strip() for col in frame.columns]
    if frame.columns.duplicated().any():
        dupes = sorted({name for name in frame.columns if list(frame.columns).count(name) > 1})
        raise UploadError("Duplicate column names: " + ", ".join(dupes[:8]) + ".")
    return frame


def looks_like_model_table(frame: pd.DataFrame, features: list[str]) -> bool:
    columns = set(frame.columns)
    return "timestamp" in columns and all(name in columns for name in features)


def missing_feature_message(frame: pd.DataFrame, features: list[str]) -> str:
    missing = [name for name in features if name not in frame.columns]
    preview = ", ".join(missing[:8])
    extra = "" if len(missing) <= 8 else f" and {len(missing) - 8} more"
    has_timestamp = "timestamp" in frame.columns
    stamp = "" if has_timestamp else " The timestamp column is also missing."
    return (
        f"This file is not a model-ready table. It is missing {len(missing)} of "
        f"{len(features)} required feature columns ({preview}{extra}).{stamp} "
        "Upload a table with timestamp plus those feature columns, or a ZIP of "
        "raw IMS snapshots named YYYY.MM.DD.HH.MM.SS with 20,480 rows and 1 or 2 channels."
    )


def prepare_model_table(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    if frame.empty:
        raise UploadError("The table has no data rows.")
    if "timestamp" not in frame.columns:
        raise UploadError(missing_feature_message(frame, features))
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise UploadError(missing_feature_message(frame, features))

    if "test_id" in frame.columns and "bearing_id" in frame.columns:
        pairs = frame[["test_id", "bearing_id"]].drop_duplicates()
        if len(pairs) > 1:
            raise UploadError(
                "This file contains more than one bearing. Upload one machine per file."
            )

    stamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    if stamps.isna().any():
        bad = int(stamps.isna().sum())
        raise UploadError(f"{bad} timestamp value(s) could not be read.")
    if stamps.duplicated().any():
        raise UploadError("The timestamp column contains duplicate values.")

    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    non_numeric = int((numeric.isna() & frame[features].notna()).sum().sum())
    if non_numeric:
        raise UploadError(
            f"{non_numeric} feature cell(s) are not numeric. Every model feature must be a number or empty."
        )

    prepared = frame.copy()
    prepared["timestamp"] = stamps
    prepared[features] = numeric
    prepared = prepared.sort_values("timestamp").reset_index(drop=True)

    threshold = float(load_dataset_spec()["targets"]["artifact_rms_threshold"])
    operational = prepared[prepared["rms_mean"] > threshold].copy()
    if len(operational) < MIN_ROWS:
        raise UploadError(
            f"After removing near-zero RMS rows (rms_mean <= {threshold}), "
            f"fewer than {MIN_ROWS} operational rows remain."
        )
    return operational.reset_index(drop=True)


def snapshot_name(name: str) -> str | None:
    base = Path(name.replace("\\", "/")).name
    if TIMESTAMP_PATTERN.match(base):
        return base
    return None


def read_snapshot(path: Path) -> np.ndarray:
    try:
        data = np.loadtxt(path)
    except Exception as exc:
        raise UploadError(f"{path.name} could not be read as a numeric snapshot: {exc}") from exc
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2:
        raise UploadError(f"{path.name} is not a 2-D snapshot.")
    rows, cols = data.shape
    if rows != SIGNAL_LENGTH:
        raise UploadError(
            f"{path.name} has {rows} rows. Raw IMS snapshots must have {SIGNAL_LENGTH} rows."
        )
    if cols not in (1, 2):
        raise UploadError(
            f"{path.name} has {cols} channels. Upload one bearing: 1 channel, or 2 channels for a two-accelerometer bearing."
        )
    if not np.isfinite(data).all():
        raise UploadError(f"{path.name} contains non-finite samples.")
    return data


def features_from_snapshots(files: list[Path]) -> pd.DataFrame:
    if len(files) < MIN_ROWS:
        raise UploadError(
            f"Raw IMS upload needs at least {MIN_ROWS} snapshot files named YYYY.MM.DD.HH.MM.SS."
        )
    rows = []
    channel_count = None
    for index, path in enumerate(files, start=1):
        data = read_snapshot(path)
        if channel_count is None:
            channel_count = data.shape[1]
        elif data.shape[1] != channel_count:
            raise UploadError("Snapshot files do not all have the same channel count.")
        channel_features = [
            extract_channel_features(data[:, channel]) for channel in range(data.shape[1])
        ]
        combined = combine_channel_features(channel_features)
        row = {
            "test_id": "upload",
            "bearing_id": 1,
            "timestamp": parse_timestamp(path.name),
            "source_file": path.name,
        }
        row.update(combined)
        rows.append(row)
        if index % 25 == 0:
            print(f"Extracted {index}/{len(files)} snapshots", file=sys.stderr)

    frame = pd.DataFrame(rows)
    drop = [col for col in REMOVE_FEATURES_CANDIDATES if col in frame.columns]
    frame = frame.drop(columns=drop)
    missing_temporal = [name for name in TEMPORAL_FEATURES if name not in frame.columns]
    if missing_temporal:
        raise UploadError(
            "Feature extraction did not produce required columns: "
            + ", ".join(missing_temporal[:8])
            + "."
        )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if frame["timestamp"].duplicated().any():
        raise UploadError("Two snapshot files have the same timestamp.")
    temporal = add_temporal_features(frame)
    # Training drops the first row of each sequence because it has no previous sample.
    temporal = temporal.iloc[1:].reset_index(drop=True)
    temporal["large_gap_flag"] = temporal["large_gap_flag"].fillna(0).astype(int)
    features = load_features()
    missing = [name for name in features if name not in temporal.columns]
    if missing:
        raise UploadError(
            "Extracted features are missing model columns: " + ", ".join(missing[:8]) + "."
        )
    return prepare_model_table(temporal, features)


def extract_zip(path: Path, dest: Path) -> tuple[str, Path | list[Path]]:
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise UploadError("File is not a valid ZIP archive.") from exc
    with archive:
        members = safe_zip_members(archive)
        tables = [
            info
            for info in members
            if Path(info.filename).suffix.lower() in {".csv", ".txt"}
            and snapshot_name(info.filename) is None
        ]
        snapshots = [info for info in members if snapshot_name(info.filename)]
        if tables and snapshots:
            raise UploadError(
                "ZIP contains both a table and raw snapshot files. Upload one format only."
            )
        if tables:
            if len(tables) > 1:
                raise UploadError("ZIP contains more than one CSV or TXT table. Upload one table.")
            member = tables[0]
            target = dest / Path(member.filename).name
            target.write_bytes(archive.read(member))
            return "table", target
        if snapshots:
            extracted = []
            for info in snapshots:
                target = dest / snapshot_name(info.filename)
                target.write_bytes(archive.read(info))
                extracted.append(target)
            extracted.sort(key=lambda item: item.name)
            return "raw", extracted
    raise UploadError(
        "ZIP has no model-ready CSV/TXT and no raw IMS snapshots named YYYY.MM.DD.HH.MM.SS."
    )


def load_upload(path: Path, work: Path) -> tuple[pd.DataFrame, str]:
    features = load_features()
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        frame = read_table(path)
        if not looks_like_model_table(frame, features):
            raise UploadError(missing_feature_message(frame, features))
        return prepare_model_table(frame, features), "features"
    if suffix == ".zip":
        kind, payload = extract_zip(path, work)
        if kind == "table":
            frame = read_table(payload)
            if not looks_like_model_table(frame, features):
                raise UploadError(missing_feature_message(frame, features))
            return prepare_model_table(frame, features), "features"
        return features_from_snapshots(payload), "raw"
    raise UploadError("Only CSV, ZIP, and TXT files are accepted.")


def score_frame(frame: pd.DataFrame) -> pd.DataFrame:
    detector = load_detector()
    classifier = load_classifier()
    regressor = load_regressor()
    validate_feature_matrix(frame, detector["features"])

    features = detector["features"]
    prepared, _report = validate_feature_matrix(frame, features, allow_nan=True, replace_inf=True)
    pipeline = detector["pipeline"]
    estimator = pipeline.named_steps["isolation_forest"]
    transformed = prepared[features]
    for _, step in pipeline.steps[:-1]:
        transformed = step.transform(transformed)
    raw_score = estimator.score_samples(transformed)
    prepared["anomaly_score"] = -raw_score
    prepared["anomaly_flag"] = estimator.predict(transformed) == -1

    probability = classifier["model"].predict_proba(prepared[classifier["features"]])[:, 1]
    prepared["failure_probability"] = probability
    prepared["predicted_failure_within_24h"] = (probability >= classifier["threshold"]).astype(int)

    log_pred = regressor["model"].predict(prepared[regressor["features"]])
    prepared["predicted_rul_hours"] = np.maximum(np.expm1(log_pred), 0.0)
    return prepared


def mean_or_none(series: pd.Series, digits=4):
    series = series.dropna()
    if series.empty:
        return None
    return round_value(series.mean(), digits)


def build_machine_payload(group: pd.DataFrame) -> dict:
    group = group.sort_values("timestamp").reset_index(drop=True)
    n = len(group)
    early_n = max(1, int(n * 0.2))
    late_n = max(1, int(n * 0.1))
    early = group.iloc[:early_n]
    late = group.iloc[-late_n:]
    latest_row = group.iloc[-1]

    indexed = group.set_index("timestamp")
    resampled = indexed.resample("12h").agg(
        {
            "rms_mean": "mean",
            "peak_mean": "mean",
            "kurtosis_mean": "mean",
            "skewness_mean": "mean",
            "crest_factor_mean": "mean",
            "anomaly_score": "mean",
            "anomaly_flag": "max",
            "bpfo_magnitude_mean": "mean",
            "bpfi_magnitude_mean": "mean",
            "failure_probability": "mean",
            "predicted_failure_within_24h": "max",
            "predicted_rul_hours": "mean",
        }
    )
    resampled = resampled.dropna(subset=["rms_mean"])

    series = []
    for ts, row in resampled.iterrows():
        fail_prob = row["failure_probability"]
        fail_pred = row["predicted_failure_within_24h"]
        rul = row["predicted_rul_hours"]
        series.append(
            {
                "t": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                "rms": round_value(row["rms_mean"]),
                "peak": round_value(row["peak_mean"]),
                "kurtosis": round_value(row["kurtosis_mean"], 3),
                "skew": round_value(row["skewness_mean"], 3),
                "crest": round_value(row["crest_factor_mean"], 3),
                "anomaly": round_value(row["anomaly_score"], 3),
                "flag": bool(row["anomaly_flag"]) if pd.notna(row["anomaly_flag"]) else False,
                "failProb": round_value(fail_prob, 4) if pd.notna(fail_prob) else None,
                "failPred": int(fail_pred) if pd.notna(fail_pred) else None,
                "rul": round_value(rul, 1) if pd.notna(rul) else None,
                "bpfo": round_value(row["bpfo_magnitude_mean"], 5),
                "bpfi": round_value(row["bpfi_magnitude_mean"], 5),
            }
        )

    recent = []
    for _, row in group.tail(6).iterrows():
        recent.append(
            {
                "t": row["timestamp"].strftime("%Y-%m-%dT%H:%M:%S"),
                "rms": round_value(row["rms_mean"]),
                "peak": round_value(row["peak_mean"]),
                "anomaly": round_value(row["anomaly_score"], 3),
                "failProb": round_value(row["failure_probability"], 4)
                if pd.notna(row["failure_probability"])
                else None,
                "rul": round_value(row["predicted_rul_hours"], 1)
                if pd.notna(row["predicted_rul_hours"])
                else None,
                "flag": bool(row["anomaly_flag"]),
                "failPred": int(row["predicted_failure_within_24h"])
                if pd.notna(row["predicted_failure_within_24h"])
                else None,
            }
        )

    latest_fail = latest_row["failure_probability"]
    latest_pred = latest_row["predicted_failure_within_24h"]
    latest_rul = latest_row["predicted_rul_hours"]
    return {
        "documentedDamage": None,
        "start": group["timestamp"].iloc[0].strftime("%Y-%m-%dT%H:%M:%S"),
        "end": group["timestamp"].iloc[-1].strftime("%Y-%m-%dT%H:%M:%S"),
        "nWindows": int(n),
        "earlyMean": {
            "rms": round_value(early["rms_mean"].mean()),
            "peak": round_value(early["peak_mean"].mean()),
            "kurtosis": round_value(early["kurtosis_mean"].mean(), 3),
            "anomalyScore": round_value(early["anomaly_score"].mean(), 3),
            "bandEnergy": [round_value(early[col].mean(), 6) for col in BAND_COLS],
            "bpfo": round_value(early["bpfo_magnitude_mean"].mean(), 5),
            "bpfi": round_value(early["bpfi_magnitude_mean"].mean(), 5),
        },
        "lateMean": {
            "rms": round_value(late["rms_mean"].mean()),
            "peak": round_value(late["peak_mean"].mean()),
            "anomalyScore": round_value(late["anomaly_score"].mean(), 3),
            "failureProbability": mean_or_none(late["failure_probability"], 4),
        },
        "latest": {
            "timestamp": latest_row["timestamp"].strftime("%Y-%m-%dT%H:%M:%S"),
            "rms": round_value(latest_row["rms_mean"]),
            "peak": round_value(latest_row["peak_mean"]),
            "kurtosis": round_value(latest_row["kurtosis_mean"], 3),
            "anomalyScore": round_value(latest_row["anomaly_score"], 3),
            "anomalyFlag": bool(latest_row["anomaly_flag"]),
            "failureProbability": round_value(latest_fail, 4) if pd.notna(latest_fail) else None,
            "predictedFailure24h": int(latest_pred) if pd.notna(latest_pred) else None,
            "predictedRulHours": round_value(latest_rul, 1) if pd.notna(latest_rul) else None,
        },
        "latestBands": [round_value(latest_row[col], 6) for col in BAND_COLS],
        "latestFaultFreq": {
            "ftf": round_value(latest_row["ftf_magnitude_mean"], 5),
            "bsf": round_value(latest_row["bsf_magnitude_mean"], 5),
            "bpfo": round_value(latest_row["bpfo_magnitude_mean"], 5),
            "bpfi": round_value(latest_row["bpfi_magnitude_mean"], 5),
        },
        "recentWindows": recent,
        "series": series,
    }


def model_meta() -> dict:
    threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    baseline = pd.read_csv(BASELINE_PATH)
    baseline_mean = float(baseline.loc[baseline["baseline_group"] == "baseline", "mean"].iloc[0])
    selected = json.loads(SELECTED_IF.read_text(encoding="utf-8"))
    return {
        "classifierThreshold": float(threshold["threshold"]),
        "ifContamination": float(selected["selected_contamination"]),
        "ifBaselineMean": round_value(baseline_mean, 3),
    }


def validate_path(path: Path) -> dict:
    if not path.is_file():
        return fail("Uploaded file was not found on disk.")
    try:
        with tempfile.TemporaryDirectory(prefix="maintiq-upload-") as tmp:
            frame, kind = load_upload(path, Path(tmp))
        label = "model-ready feature table" if kind == "features" else "raw IMS snapshots"
        return {
            "ok": True,
            "status": "parsed",
            "message": (
                f"Accepted {label}: {len(frame)} operational rows, "
                f"{frame['timestamp'].iloc[0]} to {frame['timestamp'].iloc[-1]}."
            ),
            "rows": int(len(frame)),
            "columns": int(len(load_features()) + 1),
            "kind": kind,
        }
    except (UploadError, FeatureSchemaError) as exc:
        return fail(str(exc))
    except Exception as exc:
        return fail(f"The file could not be checked: {exc}")


def score_path(path: Path) -> dict:
    if not path.is_file():
        return fail("Uploaded file was not found on disk.")
    try:
        with tempfile.TemporaryDirectory(prefix="maintiq-upload-") as tmp:
            frame, kind = load_upload(path, Path(tmp))
        print(f"Scoring {len(frame)} rows ({kind})", file=sys.stderr)
        scored = score_frame(frame)
        machine = build_machine_payload(scored)
        if not machine["series"]:
            return fail("Scoring produced no 12-hour windows.")
        meta = model_meta()
        label = "model-ready feature table" if kind == "features" else "raw IMS snapshots"
        return {
            "ok": True,
            "status": "scored",
            "message": (
                f"Scored {label}: {machine['nWindows']} operational rows, "
                f"{len(machine['series'])} twelve-hour windows."
            ),
            "rows": machine["nWindows"],
            "columns": int(len(load_features()) + 1),
            "kind": kind,
            "meta": meta,
            "machine": machine,
        }
    except (UploadError, FeatureSchemaError) as exc:
        return fail(str(exc))
    except Exception as exc:
        return fail(f"Scoring failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or score an uploaded machine dataset.")
    parser.add_argument("input_path", type=Path)
    parser.add_argument("--mode", choices=("validate", "score"), default="score")
    args = parser.parse_args()
    if args.mode == "validate":
        emit(validate_path(args.input_path))
    else:
        emit(score_path(args.input_path))


if __name__ == "__main__":
    main()
