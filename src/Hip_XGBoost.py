"""Terminal entry point for the XGBoost experiment."""
from pathlib import Path
import argparse
from Xgboost import run, plots

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--folds-dir', type=Path)
    parser.add_argument('--out-dir', type=Path, default=Path('hip_xgb_results'))
    parser.add_argument('--keep-boundaries', action='store_true')
    args = parser.parse_args()
    folds_dir = args.folds_dir if args.folds_dir is not None else args.data_dir/'5x2_folds'
    summary, importance, predictions, audit = run(args.data_dir, folds_dir, args.out_dir, remove_boundary=not args.keep_boundaries)
    plots(summary, importance, predictions, args.out_dir)
    print(summary.to_string(index=False))
