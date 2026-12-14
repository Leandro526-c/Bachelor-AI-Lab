"""Run transit_search on every light curve of a folder (parallel) and write one CSV row per signal."""
import sys, glob, os, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transit_search as ts

if __name__ == "__main__":
    folder, out = sys.argv[1], sys.argv[2]
    cores = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    files = sorted(glob.glob(os.path.join(folder, "*s_lc.fits")))
    with Pool(cores) as pool:
        rows = [r for rs in pool.imap_unordered(ts.run_file, files, chunksize=4) for r in rs]
    df = pd.DataFrame(rows)
    df["tic"] = df.file.str.extract(r"-(\d{16})-")[0].astype("int64")
    df.to_csv(out, index=False)
    print(len(files), "stars,", len(df), "rows written to", out)
