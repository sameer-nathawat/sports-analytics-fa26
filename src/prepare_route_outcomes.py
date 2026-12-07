"""Create the NFL receiving-play input used by route-category analysis.

Uses only player_play.csv, games.csv, and players.csv from main_csvs.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "main_csvs"
OUT = ROOT / "analysis_outputs" / "wr_profiles"

def main():
    players = pd.read_csv(SRC / "players.csv", usecols=["nfl_id", "nfl_position", "draft_year"])
    games = pd.read_csv(SRC / "games.csv", usecols=["game_id", "season", "season_type"])
    plays = pd.read_csv(SRC / "player_play.csv")
    required = ["game_id", "play_id", "nfl_id", "route_ran", "target",
                "pass_length", "separation_at_pass_forward", "yards_after_catch",
                "expected_yards_after_catch", "play_nullified_by_penalty"]
    missing = [c for c in required if c not in plays.columns]
    if missing:
        raise ValueError("player_play.csv is missing: " + ", ".join(missing))
    out = (plays[required]
           .merge(games, on="game_id", validate="many_to_one")
           .merge(players, on="nfl_id", validate="many_to_one"))
    out = out[(out.nfl_position == "WR") & (out.season_type == "REG")
              & (out.route_ran.notna()) & (out.target == True)
              & (out.separation_at_pass_forward.notna())
              & (out.play_nullified_by_penalty == "N")].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "screen_play_data.csv", index=False)
    print(f"Wrote {len(out):,} qualifying WR target plays")

if __name__ == "__main__":
    main()
