"""Download the 1,048 sector-1 light curves of the level-1 test (48 planet hosts + 1,000 control stars,
list in results_level1/selection_sector1.csv) and write their local paths to a list file.
Usage: python get_level1_stars.py data/sector1 data/sector1_files.txt"""
import os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tess_s3
folder, out = sys.argv[1], sys.argv[2]
sel = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_level1", "selection_sector1.csv"))
paths = [p for p in tess_s3.download(list(sel.key), folder) if p]
open(out, "w").write("\n".join(paths) + "\n")
print(len(paths), "light curves in", folder)
