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
| `run_level2.ps1` | level 2 in one command on the compute PC (steps below) |
| `download_toi.py`, `make_pool.py`, `tess_s3.py` | official TOI table, pool of training stars, AWS helpers |
| `transit_model.py`, `views.py`, `make_stock.py` | injected planets and binaries, folded multi-channel views, training stock |
| `make_toi_test.py`, `get_level1_stars.py`, `make_candidates.py` | real exams (decided TOIs, sector-1 candidates); candidates for the hunt |
| `train_vetter.py`, `evaluate_vetter.py` | the six judges adapted to vetting, meta-judge and exams |
| `run_level3.ps1` | the hunt on the latest sectors in one command |
| `download_known_planets.py` | confirmed planets (many are not TOIs), for the cross-match of the hunt |
| `hunt_sector.py`, `hunt_score.py`, `vet_candidates.py` | streamed search of a whole sector, jury + catalogue cross-match, detailed checks and vetting sheets |
| `hand_check.py` | level 4 hand checks of the last survivors: dips at data-segment edges, depth at predicted transit times in the neighbouring sectors, joint BLS, pulsation periods |
| `usp_search.py`, `usp_validation.py`, `usp_recovery.py` | ultra-short-period track (P < 0.5 d): search with 4-min bins and short boxes, recovery of known short-period TOIs, false alarms on control stars |
| `run_usp.ps1` | the USP track on the compute PC in one command: stocks with contact binaries and pulsators, fine-tuned judges, exams, hunt of sectors 107-109, vetting (`--usp` options of the level 2-3 scripts) |
| `run_more_sectors.ps1` | more sectors with the already trained judges (default 106, 105, 104; `-Sectors`, `-Tracks both/normal/usp`): normal and USP hunts, jury, vetting of every new signal; restartable |
| `vet_audit.py` | audit of the vetting on signals of known nature (confirmed planets kept by the jury: each rejection is a false rejection) and re-vetting of the new signals; results in `results_vet_audit/` (16 Dec) |

Light curves are not committed (`data/` is ignored); they are re-downloaded by the scripts.
