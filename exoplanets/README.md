# Exoplanet transit search in public TESS data

Second research track of the project (see `LAB_NOTEBOOK.md`, entries from 2026-12-15).
A planet passing in front of its star makes a small periodic dip in the star's brightness.

| Script | Role |
|---|---|
| `tess_list_sector.py SECTOR keys.txt` | list the 2-min SPOC light curves of a sector on the public AWS copy (`stpubdata`) |
| `tess_headers.py keys.txt targets.csv` | read only the FITS headers (TIC, position, magnitude, star radius) |
| `known_planets_oec.py systems.xml.gz planets.csv` | known planets from the Open Exoplanet Catalogue |
| `match_known.py targets.csv planets.csv known.csv` | known transiting planets on the sector's stars |
| `tess_download.py targets.csv known.csv DIR N` | download host stars + N random control stars |
| `transit_search.py` | detrending + Box Least Squares search (parameters at the top) |
| `run_search.py DIR results.csv [cores]` | run the search on all light curves of a folder |
| `level1_recovery.py`, `level1_threshold_scan.py`, `level1_plots.py` | level-1 evaluation (known planets recovered, alerts on control stars) |

Light curves are not committed (`data/` is ignored); they are re-downloaded by the scripts.
