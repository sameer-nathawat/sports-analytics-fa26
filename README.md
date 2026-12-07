# Catch Me If You Can: Exploring Relationships Between Combine Movement and NFL Receiving Performance

Final project for STSCI 4981 by Sameer Nathawat & Duncan Park.

This folder contains the actual scripts, derived CSV tables, feature definitions, and figures used in the paper.

The raw Big Data Bowl files are not included. Download them from the official Kaggle competition [page](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) and place them in the expected `main_csvs/` location before rebuilding the analysis.

## Reproducing the Analysis

1. Download the nine source files into `main_csvs/`.
2. Run `src/build_features_candidate.py` with the source path changed to that local `main_csvs/` directory. It calculates the full tracking feature inventory from `combine_tracking.csv`; `src/features.py` is its feature inventory and definition file.
3. Run `src/export_used_wr_features.py` to retain the movement fields used by the paper.
4. Build the receiver-level median profile table from the valid drill attempts.
5. Run `src/prepare_route_outcomes.py` to create the qualifying WR target-play table from `player_play.csv`, `games.csv`, and `players.csv`.
6. Run `src/run_route_category_analysis.py` to create route-specific NFL outcomes, correlations, and route figures.
7. Run `src/run_route_category_stats.py` to apply the nominal and multiple-comparison statistical checks.
8. Run `src/create_descriptive_figures.py` for the retained descriptive figures.

The appendix contains only the scripts, final analysis tables, and retained figures needed to document the project. The nine original CSVs are intentionally not duplicated here; the paper links to the official Kaggle download.
