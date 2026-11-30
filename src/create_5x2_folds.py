import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from typing import Sequence
import argparse
import os

def read_train_df(fpath: str) -> pd.DataFrame:
    """Function to read train csv as a pandas dataframe. Adds primary key `id` column to the front of the dataframe.
    
    Args:
        fpath: file path to csv train data

    Returns:
        pandas dataframe containing all data from csv
    """

    df = pd.read_csv(fpath)

    # rows where every value is -25
    mask = (df == -25).all(axis=1)
    df["id"] = mask.cumsum() # increments at each marker row

    df = df[~mask].reset_index(drop=True) # remove -25

    return df

def make_5x2_splits(df: pd.DataFrame, hip: str, n_repeats: int = 5, n_folds: int = 2, 
                    base_seed: int = 412) -> None:
    """Save the (repeat, fold, train_idx, val_idx) schedule for 5x2 CV.

    Each repetition reshuffles the data with its own seed and cuts it into
    two halves; the two folds within a repetition are the two ways
    of assigning those halves to train and validate.

    Args:
        df: dataframe used to generate splits
        n_repeats: number of repeated folds, default of 5
        n_folds: number of folds, default of 2
        base_seed: base seed that is used to ensure fold contain different splits

    Returns:
    
    """
    train_dir = os.path.join('..', 'data', '5x2_folds', f'{hip}', 'train')
    val_dir = os.path.join('..', 'data', '5x2_folds', f'{hip}', 'val')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    X = df[['id','Motor Angle','Combined FSR','Motor Torque','Delta Time','Percent Gait']]
    y = df[['id','True Hip Angle']]

    ids = df['id'].unique()

    for repeat in range(n_repeats):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=base_seed + repeat)
        for fold, (tr_g, va_g) in enumerate(kf.split(ids)):
            val_mask = df['id'].isin(ids[va_g]).to_numpy()
            X_train, y_train = X[~val_mask], y[~val_mask]
            X_val, y_val = X[val_mask], y[val_mask]

            X_train.to_csv(path_or_buf=os.path.join(train_dir, f'X_train_fold_{repeat}_{fold}.csv'), index=False)
            y_train.to_csv(path_or_buf=os.path.join(train_dir, f'y_train_fold_{repeat}_{fold}.csv'), index=False)

            X_val.to_csv(path_or_buf=os.path.join(val_dir, f'X_val_fold_{repeat}_{fold}.csv'), index=False)
            y_val.to_csv(path_or_buf=os.path.join(val_dir, f'y_val_fold_{repeat}_{fold}.csv'), index=False)


def yield_5x2_splits(df: pd.DataFrame, n_repeats: int = 5, n_folds: int = 2, base_seed: int = 412):

    """Yield the train and test dataframes for 5x2 CV.

    Each repetition reshuffles the data with its own seed and cuts it into
    two halves; the two folds within a repetition are the two ways
    of assigning those halves to train and validate.

    Args:
        df: dataframe used to generate splits
        n_repeats: number of repeated folds, default of 5
        n_folds: number of folds, default of 2
        base_seed: base seed that is used to ensure fold contain different splits

    Returns:
        X_train: Dataframe for training feature values
        y_train: Dataframe for training response values
        X_test: Dataframe for validation feature values
        y_test: Dataframe for validation response values
    
    """
    X = df[['id','Motor Angle','Combined FSR','Motor Torque','Delta Time','Percent Gait']]
    y = df[['id','True Hip Angle']]

    ids = df['id'].unique()

    for repeat in range(n_repeats):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=base_seed + repeat)
        for fold, (tr_g, va_g) in enumerate(kf.split(ids)):
            val_mask = df['id'].isin(ids[va_g]).to_numpy()
            X_train, y_train = X[~val_mask], y[~val_mask]
            X_val, y_val = X[val_mask], y[val_mask]

            yield X_train, y_train, X_val, y_val



def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Function for CLI arguments. Script requires filepath for hip data and the hip the data belongs to.

    Args:
        argv: string of CLI arguments
    
    Returns:
        arguments

    """

    parser = argparse.ArgumentParser(
        description="Process data file for 5x2 cross validation"
    )

    parser.add_argument("filename", help="Path to the data file")

    parser.add_argument("hip", help="The hip the data file belong to")

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:

    args = parse_args(argv)

    df = read_train_df(args.filename)

    make_5x2_splits(df=df, hip=args.hip)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())