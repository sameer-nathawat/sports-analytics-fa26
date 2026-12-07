# Data directory

The nine original Big Data Bowl CSVs should be downloaded from the Kaggle [page](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) and
placed in the project-level `main_csvs/` directory. They are not duplicated in
this repository.

`wr_route_drills.csv` is included here as the engineered WR Combine feature
table used by the analysis. It is a derived artifact generated from the
Combine tracking data; the feature-engineering scripts in `src/` document how
those measurements are calculated.
