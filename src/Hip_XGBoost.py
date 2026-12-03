"""Run the LSTM-aligned XGBoost experiment from the project root."""
from pathlib import Path
import argparse
from src.hip_xgb_utils import PARAMS, FEATURES, run_hip

if __name__ == '__main__':
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hip', choices=['Left','Right','Both'], default='Both')
    parser.add_argument('--data-dir', type=Path, default=root/'data')
    parser.add_argument('--out-dir', type=Path, default=root/'notebooks'/'model_weights')
    parser.add_argument('--figures-dir', type=Path, default=root/'figures')
    parser.add_argument('--no-gait', action='store_true')
    parser.add_argument('--remove-boundaries', action='store_true')
    args=parser.parse_args()
    tag = '_'.join(x for x, enabled in [('no_gait', args.no_gait), ('cleaned', args.remove_boundaries)] if enabled)
    if tag:
        args.out_dir = args.out_dir / tag
        args.figures_dir = args.figures_dir / tag
    for hip in (['Left','Right'] if args.hip=='Both' else [args.hip]):
        run_hip(hip,args.data_dir,args.out_dir,args.figures_dir,model_params=PARAMS,
                feature_cols=FEATURES[:-1] if args.no_gait else FEATURES,
                remove_boundary=args.remove_boundaries,show=False)
