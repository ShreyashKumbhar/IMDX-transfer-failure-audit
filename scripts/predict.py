"""CLI entrypoint for hidden future test compatibility (`make predict INPUT=... OUTPUT=...`)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from app.config import ID_COL, KNOWN_AT_START_COLUMNS
from app.inference import ModelPredictor


def predict_csv(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Read known-at-start future CSV and write `job_id,p_fail,decision` preserving order."""
    df = pd.read_csv(input_path)
    missing = [c for c in KNOWN_AT_START_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required known-at-start columns: {missing}")

    predictor = ModelPredictor()
    # Keep strictly known-at-start columns (never require target or leakage columns)
    known_df = df[KNOWN_AT_START_COLUMNS].copy()
    preds = predictor.predict_df(known_df, include_reasons=False)

    out_df = pd.DataFrame(
        {
            ID_COL: [p["job_id"] for p in preds],
            "p_fail": [p["p_fail"] for p in preds],
            "decision": [p["decision"] for p in preds],
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch predictions on future IMDX jobs CSV.")
    parser.add_argument("--input", required=True, help="Path to input CSV.")
    parser.add_argument("--output", required=True, help="Path to output CSV.")
    args = parser.parse_args()

    out_df = predict_csv(Path(args.input), Path(args.output))
    print(f"Wrote {len(out_df)} predictions to {args.output}")


if __name__ == "__main__":
    main()
