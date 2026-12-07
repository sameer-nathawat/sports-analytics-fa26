"""Export only the WR movement features used in the paper.

The full tracking engine computes additional diagnostic and experimental
features.  This script keeps the appendix reproducible without implying that
those unused fields entered the statistical analysis.

Input
-----
The drill-level table produced by the feature pipeline, normally
``data/wr_route_drills.csv``.  The supplied table contains the drill-level
fields that were retained in that export.  A few receiver-level fields used
later in the paper (path efficiency, lateral/forward ratio, and smoothness)
are not present in this older drill table and therefore are reported as
missing rather than fabricated here.

Output
------
``outputs/tables/wr_route_drills_used_features.csv``
"""

from pathlib import Path
import argparse
import pandas as pd


USED_FEATURES = [
    "maximum_velocity_mps",
    "time_to_5_mps_s",
    "acceleration_duration_s",
    "braking_duration_s",
    "average_braking_intensity_mps2",
    "cut_angle_deg",
    "entry_speed_mps",
    "high_velocity_duration_s",
    "speed_retention_pct",
    "turn_duration_s",
    "path_efficiency",
    "lateral_forward_ratio",
    "movement_smoothness_jerk",
]

META_COLUMNS = [
    "nfl_id", "display_name", "draft_year", "drill_name", "height_m",
    "weight_kg", "recorded_attempts", "measurement_status",
    "cut_measurement_status",
]


def export_used_features(input_csv: Path, output_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    missing_meta = [c for c in META_COLUMNS if c not in df.columns]
    if missing_meta:
        raise ValueError("Input is missing metadata columns: " + ", ".join(missing_meta))
    available = [c for c in USED_FEATURES if c in df.columns]
    unavailable = [c for c in USED_FEATURES if c not in df.columns]
    out = df[META_COLUMNS + available].copy()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    if unavailable:
        print("Not present in this drill-level export: " + ", ".join(unavailable))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = export_used_features(args.input, args.output)
    print(f"Wrote {len(out):,} drill-level rows and {len(out.columns) - len(META_COLUMNS)} available used features")


if __name__ == "__main__":
    main()
