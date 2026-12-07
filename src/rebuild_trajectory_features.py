"""Reconstruct the three trajectory features absent from the preserved engine.

These are explicitly reconstructed, not claimed to be the lost original code.
All summaries are medians across valid WR drill attempts.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "main_csvs"
OUT = ROOT / "analysis_outputs" / "wr_profiles"

def one_attempt(g):
    g = g.sort_values("time").drop_duplicates("time")
    if len(g) < 5: return None
    t = (pd.to_datetime(g.time) - pd.to_datetime(g.time).iloc[0]).dt.total_seconds().to_numpy()
    x = g.x.to_numpy(float) * .9144
    y = g.y.to_numpy(float) * .9144
    if not np.isfinite(np.c_[t, x, y]).all() or np.any(np.diff(t) <= 0): return None
    # Resample to the competition's 10-Hz interval.
    tt = np.arange(t[0], t[-1] + 1e-9, .1)
    xx, yy = np.interp(tt, t, x), np.interp(tt, t, y)
    dx, dy = np.diff(xx), np.diff(yy)
    path = float(np.hypot(dx, dy).sum())
    displacement = float(np.hypot(xx[-1] - xx[0], yy[-1] - yy[0]))
    if path <= 0: return None
    # Entry-aligned longitudinal/lateral coordinates.
    v = np.array([xx[min(5, len(xx)-1)]-xx[0], yy[min(5, len(yy)-1)]-yy[0]])
    norm = np.linalg.norm(v)
    if norm <= 1e-9: return None
    forward = v / norm
    lateral = np.array([-forward[1], forward[0]])
    longitudinal = np.diff(np.c_[xx, yy], axis=0) @ forward
    sideways = np.diff(np.c_[xx, yy], axis=0) @ lateral
    forward_distance = float(np.abs(longitudinal).sum())
    lateral_distance = float(np.abs(sideways).sum())
    # Jerk-based smoothness: normalized squared 2-D jerk over the trace.
    vx, vy = np.gradient(xx, .1), np.gradient(yy, .1)
    ax, ay = np.gradient(vx, .1), np.gradient(vy, .1)
    jx, jy = np.gradient(ax, .1), np.gradient(ay, .1)
    speed = np.hypot(vx, vy)
    duration = tt[-1] - tt[0]
    peak_speed = max(float(speed.max()), .01)
    jerk = (duration ** 3 / peak_speed ** 2) * np.trapezoid(jx*jx + jy*jy, tt)
    return {
        "path_efficiency": displacement / path,
        "lateral_forward_ratio": lateral_distance / max(forward_distance, .01),
        "movement_smoothness_jerk": float(jerk),
    }

def main():
    players = pd.read_csv(SRC / "players.csv", usecols=["nfl_id", "nfl_position"])
    wr = set(players.loc[players.nfl_position.eq("WR"), "nfl_id"])
    tr = pd.read_csv(SRC / "combine_tracking.csv")
    tr = tr[(tr.entity_type == "PLAYER") & tr.nfl_id.isin(wr)
            & tr.drill_type.eq("SKILL_DRILLS_WR")]
    rows = []
    keys = ["nfl_id", "draft_year", "drill_type", "drill_name", "event_id", "attempt"]
    for key, g in tr.groupby(keys, sort=False):
        vals = one_attempt(g)
        if vals is not None: rows.append(dict(zip(keys, key), **vals))
    attempts = pd.DataFrame(rows)
    profiles = attempts.groupby("nfl_id", as_index=False)[[
        "path_efficiency", "lateral_forward_ratio", "movement_smoothness_jerk"
    ]].median()
    OUT.mkdir(parents=True, exist_ok=True)
    attempts.to_csv(OUT / "wr_reconstructed_trajectory_attempts.csv", index=False)
    profiles.to_csv(OUT / "wr_reconstructed_trajectory_profiles.csv", index=False)
    print(f"Wrote {len(attempts):,} attempts and {len(profiles):,} WR profiles")

if __name__ == "__main__": main()
