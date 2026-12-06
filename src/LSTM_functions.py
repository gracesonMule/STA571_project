import torch
import torch.nn as nn
from torchvision import transforms
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader, Subset, TensorDataset
from sklearn.preprocessing import StandardScaler
from PIL import Image
import numpy as np
import pandas as pd
from livelossplot import PlotLosses
from livelossplot.outputs import ExtremaPrinter, MatplotlibPlot
import copy
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    precision_score,
)
import os
import random
import time
from create_5x2_folds import read_df
from functools import partial


def set_seed(seed: int = 412) -> None:
    """Function to set random seed for PyTorch
    
    Parameters: 
        seed: int, random seed to use for model training

    Returns:
        None
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Required for deterministic CUBLAS (CUDA >= 10.2) when using
    # torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # cuDNN: stop it from picking different (faster) algorithms each run
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Force deterministic kernels everywhere; will raise if an op
    # has no deterministic implementation
    torch.use_deterministic_algorithms(True)

def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SequenceDataset(Dataset):
    """
    Turns a time series into (window, target) pairs using a sliding window.

    data:    array of shape (n_timesteps, n_features)
    target:  array of shape (n_timesteps,) or (n_timesteps, n_targets)
    seq_len: number of past timesteps fed to the model per sample

    Sample i uses data[i : i + seq_len] to predict target[i + seq_len - 1].
    """

    def __init__(self, data, target, seq_len=10):
        self.X = torch.as_tensor(np.asarray(data), dtype=torch.float32)
        self.y = torch.as_tensor(np.asarray(target), dtype=torch.float32)
        if self.X.ndim == 1:
            self.X = self.X.unsqueeze(-1)  # (n,) -> (n, 1)
        if self.y.ndim == 1:
            self.y = self.y.unsqueeze(-1)  # (n,) -> (n, 1)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        x = self.X[idx : idx + self.seq_len]   # (seq_len, n_features)
        y = self.y[idx + self.seq_len - 1]     # (n_targets,)
        return x, y


class LSTMRegressor(nn.Module):
    """LSTM followed by a linear layer that maps the last hidden state to the output."""

    def __init__(self, input_size, hidden_size=64, num_layers=1, output_size=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,  # input shape: (batch, seq_len, input_size)
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)        # (batch, seq_len, hidden_size)
        last = out[:, -1, :]         # last timestep: (batch, hidden_size)
        return self.fc(last)         # (batch, output_size)


class RMSELoss(nn.Module):
    """Square root of MSE. The small eps keeps the gradient finite when MSE is 0."""

    def __init__(self, eps=1e-8):
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, output, target):
        return torch.sqrt(self.mse(output, target) + self.eps)


def make_windows(df, feature_cols, target_col, seq_len, id_col='id', pad=True):
    """Cut each sample's observations into sliding windows, one window per row.

    df: one row per observation, with an id column, feature columns and the
        response column(s). Rows must already be in time order within each id.

    Windows never cross from one sample into the next. Each window ends on the
    observation it predicts and covers the seq_len observations up to it.

    pad=True:  every observation gets a window. Each sample is left-padded with
               seq_len - 1 rows of NaN, so the first observation's window is
               seq_len - 1 NaN steps followed by that observation. _scale()
               later fills the NaN steps and flags them for the model.
    pad=False: only observations with seq_len real steps behind them get a
               window, and samples shorter than seq_len are skipped.

    Columns:
      id_col            the sample each window came from (used for splitting).
      '<feature>_t<k>'  feature value at step k of the window (t0 = oldest),
                        ordered timestep-first, so
                        values.reshape(n_windows, seq_len, n_features)
                        recovers the 3D LSTM input.
      'target'          the response ('target_0', 'target_1', ... if several).
    The index is the df index of the observation each window predicts.
    """
    feature_cols = list(feature_cols)
    window_cols = [f'{name}_t{k}' for k in range(seq_len) for name in feature_cols]

    parts, skipped = [], []
    for sample_id, g in df.groupby(id_col, sort=False):
        values = g[feature_cols].to_numpy(np.float32)
        if pad:
            padding = np.full((seq_len - 1, len(feature_cols)), np.nan, np.float32)
            values = np.vstack([padding, values])
        n_windows = len(values) - seq_len + 1   # = len(g) when padded
        if n_windows < 1:
            skipped.append(sample_id)
            continue
        X = np.stack([values[i:i + seq_len].ravel() for i in range(n_windows)])
        # Window i ends on the last of its rows, so the targets are the last n_windows rows
        y = g[target_col].to_numpy(np.float32)[-n_windows:]

        part = pd.DataFrame(np.hstack([X, y]), columns=window_cols + target_col,
                            index=g.index[-n_windows:])
        part.insert(0, id_col, sample_id)
        parts.append(part)

    if skipped:
        print(f"Skipped {len(skipped)} sample(s) with fewer than {seq_len} "
              f"observations: {skipped}")
    return pd.concat(parts)

def windows_to_arrays(windows, seq_len, target_col=['True Hip Angle'], id_col='id'):
    """Turn a make_windows() DataFrame back into LSTM arrays.

    Returns X (n_windows, seq_len, n_features), y (n_windows, n_targets) and
    groups (n_windows,), the id of each window.
    """
    groups = windows[id_col].to_numpy()
    X = windows.drop(columns=target_col + [id_col]).to_numpy(np.float32)
    X = X.reshape(len(windows), seq_len, -1)
    y = windows[target_col].to_numpy(np.float32)
    return X, y, groups


def _train_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch and return the RMSE over all its samples."""
    model.train()
    sq_err, n = 0.0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        # Sum squared errors so the epoch RMSE is exact, not a mean of batch RMSEs
        sq_err += ((output.detach() - target) ** 2).sum().item()
        n += target.numel()
    return (sq_err / n) ** 0.5


def _evaluate_rmse(model, loader, device):
    """Return the RMSE of the model over every sample in the loader."""
    model.eval()
    sq_err, n = 0.0, 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            sq_err += ((model(data) - target) ** 2).sum().item()
            n += target.numel()
    return (sq_err / n) ** 0.5


def train_one_fold(model, train_loader, val_loader, device, model_params):
    """Train one model on one train/validation split and return its best epoch.

    The model is trained for a fixed number of epochs. After every epoch the
    model is scored on the held-out half; the parameters and metrics from the
    epoch with the lowest validation RMSE are kept and returned.
    """

    _, _, _, epochs, _, lr, weight_decay, step_size, step_gamma, report_epoch = (
            model_params.values()
        )

    criterion = RMSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=step_size, gamma=step_gamma)

    best_val_rmse = float('inf')
    best_metrics = None
    best_state = None

    for epoch in range(epochs):
        train_rmse = _train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        val_rmse = _evaluate_rmse(model, val_loader, device)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_metrics = {'epoch': epoch + 1,
                            'train_rmse': train_rmse, 'val_rmse': val_rmse}
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % report_epoch == 0:
            print(f"  epoch {epoch + 1}: train_rmse={train_rmse:.4f} "
                  f"val_rmse={val_rmse:.4f}")

    return best_metrics, best_state


def make_5x2_splits(groups, n_repeats=5, n_folds=2, base_seed=412):
    """Yield the (repeat, fold, train_idx, val_idx) schedule for 5x2 CV.

    The split is made over sample ids, not windows: each repetition shuffles
    the ids with its own seed and cuts them into two halves, so every window
    from a sample lands on the same side. Returned indices are window positions.
    """
    groups = np.asarray(groups)
    ids = np.unique(groups)
    for repeat in range(n_repeats):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=base_seed + repeat)
        for fold, (train_ids, val_ids) in enumerate(kf.split(ids)):
            train_idx = np.flatnonzero(np.isin(groups, ids[train_ids]))
            val_idx = np.flatnonzero(np.isin(groups, ids[val_ids]))
            yield repeat, fold, train_idx, val_idx


def _scale(scaler, X):
    """Scale a (n_windows, seq_len, n_features) array and handle padding.

    Padded (NaN) steps are set to 0 and one extra channel is appended that is
    1 on padded steps and 0 on real ones. The output therefore has
    n_features + 1 channels, so the model's input_size must be n_features + 1.
    """
    n_features = X.shape[2]
    X = scaler.transform(X.reshape(-1, n_features)).reshape(X.shape)
    is_pad = np.isnan(X).any(axis=2, keepdims=True)
    X = np.nan_to_num(X, nan=0.0)
    return np.concatenate([X, is_pad], axis=2).astype(np.float32)


def cross_validate(windows, model_params, n_repeats=5, n_folds=2, device='cpu',
                   base_seed=412, seed_each_run=True,
                   target_col=['True Hip Angle'], id_col='id'):
    """Run 5x2 cross-validation, split by sample id, and return the best metrics per run.

    windows: DataFrame from make_windows(). seq_len must match the one used
    there, target_cols must name its target column(s) and id_col its id column.
    """
    seq_len, hidden_size, num_layers, _, batch_size, _, _, _, _, _ = (
            model_params.values()
        )

    X, y, groups = windows_to_arrays(windows, seq_len, target_col, id_col)

    n_runs = n_repeats * n_folds
    n_features = X.shape[2]
    fold_results = []

    for repeat, fold, tr, va in make_5x2_splits(groups, n_repeats, n_folds, base_seed):
        run = repeat * n_folds + fold
        print(f"\n--- Repeat {repeat + 1}/{n_repeats}, "
              f"Fold {fold + 1}/{n_folds}  (run {run + 1}/{n_runs}) ---")

        # Fit the scaler on the training half only, per feature
        scaler = StandardScaler().fit(X[tr].reshape(-1, n_features))
        X_tr = torch.tensor(_scale(scaler, X[tr]))
        X_va = torch.tensor(_scale(scaler, X[va]))
        y_tr = torch.tensor(y[tr], dtype=torch.float32)
        y_va = torch.tensor(y[va], dtype=torch.float32)

        # Reseed so weight init and shuffling are reproducible per run
        if seed_each_run:
            torch.manual_seed(base_seed + run)

        train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=batch_size, shuffle=False)

        # X_tr.shape[2] is n_features + 1: _scale() adds the padding channel
        model = LSTMRegressor(input_size=X_tr.shape[2], hidden_size=hidden_size,
                              num_layers=num_layers, output_size=y.shape[1]).to(device)
        metrics, _ = train_one_fold(model, train_loader, val_loader, device, model_params)

        metrics.update({'repeat': repeat + 1, 'fold': fold + 1, 'run': run + 1,
                        'n_train': len(tr), 'n_val': len(va),
                        'n_train_ids': len(np.unique(groups[tr])),
                        'n_val_ids': len(np.unique(groups[va]))})
        print(f"  {metrics['n_train_ids']} train ids / {metrics['n_val_ids']} val ids"
              f" -> best epoch {metrics['epoch']}: val_rmse={metrics['val_rmse']:.4f}")
        fold_results.append(metrics)

    return fold_results

def _label_plot(ax, group_name, x_label, title="", ylabel=""):
    """Set the title, axis labels and legend of a livelossplot chart.

    livelossplot calls this after drawing each chart, passing ax, group_name
    and x_label; title and ylabel are filled in with functools.partial.
    """
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"RMSE ({ylabel} Hip)")
    ax.legend(loc='center right')

def train_final_model(train_df, test_df, feature_cols, weights_fpath, hip, model_params,
                      target_col=['True Hip Angle'], id_col='id', device='cpu', seed=412):
    """Train the final model on all of train_df and report its RMSE on test_df.

    train_df, test_df: one row per observation, in the same layout make_windows()
    takes (an id column, feature columns, the response; time-ordered within
    each id). The two should hold different ids.

    Training and test RMSE are plotted live with livelossplot after every
    epoch. The test curve is for display only: training always runs the full
    `epochs` and the final-epoch model is returned, so the test set plays no
    part in choosing the model. Pick `epochs` from cross-validation instead
    (e.g. the median best epoch).

    Returns the trained model, the scaler fitted on the training data (needed
    to scale any new data before prediction) and the test RMSE.
    """
    seq_len, hidden_size, num_layers, epochs, batch_size, lr, weight_decay, step_size, step_gamma, _ = (
        model_params.values()
    )

    X_tr, y_tr, _ = windows_to_arrays(
        make_windows(df=train_df, feature_cols=feature_cols, target_col=target_col, 
                     id_col=id_col, seq_len=seq_len, pad=True),
        seq_len, target_col, id_col)
    X_te, y_te, test_groups = windows_to_arrays(
        make_windows(df=test_df, feature_cols=feature_cols, target_col=target_col, 
                     id_col=id_col, seq_len=seq_len, pad=True),
        seq_len, target_col, id_col)

    # Fit the scaler on the training data only, then apply it to both
    n_features = X_tr.shape[2]
    scaler = StandardScaler().fit(X_tr.reshape(-1, n_features))
    X_tr = torch.tensor(_scale(scaler, X_tr))
    X_te = torch.tensor(_scale(scaler, X_te))

    torch.manual_seed(seed)
    train_loader = DataLoader(TensorDataset(X_tr, torch.tensor(y_tr)),
                              batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_te, torch.tensor(y_te)),
                             batch_size=batch_size, shuffle=False)

    # X_tr.shape[2] is n_features + 1: _scale() adds the padding channel
    model = LSTMRegressor(input_size=X_tr.shape[2], hidden_size=hidden_size,
                          num_layers=num_layers, output_size=1).to(device)
    criterion = RMSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=step_size, gamma=step_gamma)

    # Draw 'RMSE' and 'test_RMSE' on one chart, labelled "training" and "test"
    # (livelossplot's default labels the second curve "validation")
    label_plot = partial(_label_plot, ylabel=hip)

    liveloss = PlotLosses(outputs=[MatplotlibPlot(after_subplot=label_plot, max_cols=1,
                                                  figsize=(8, 5)),
                                   ExtremaPrinter()],
                          group_patterns=[(r'^(?!test_)(.*)', 'training'),
                                          (r'^(test_)(.*)', 'test')])
    
    for epoch in range(epochs):
        train_rmse = _train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        test_rmse = _evaluate_rmse(model, test_loader, device)
        liveloss.update({'RMSE': train_rmse, 'test_RMSE': test_rmse})
        liveloss.send()

    print(f"\nFinal model ({epochs} epochs): train RMSE = {train_rmse:.4f}, "
          f"test RMSE = {test_rmse:.4f} "
          f"({len(y_te)} windows from {len(np.unique(test_groups))} test ids)")

    torch.save(model.state_dict(), weights_fpath)

    return model, scaler, test_rmse


def predict_observations(model, scaler, df, feature_cols, model_params,
                         target_col=['True Hip Angle'], id_col='id', batch_size=1024):
    """Predict the response for every observation of df.

    df:     one row per observation, in the layout make_windows() takes (an id
            column, feature columns, the response; time-ordered within each id).
    scaler: the scaler returned by train_final_model().

    Each observation is predicted from the window ending on it, so a sample's
    first seq_len - 1 observations are predicted from padded windows.

    Returns a Series of predictions with the same row order and index as df.
    """
    seq_len = list(model_params.values())[0]   # first entry, as cross_validate() unpacks it

    # Unique row labels, so each window can be matched back to its row
    positional = df.reset_index(drop=True)
    windows = make_windows(df=positional, feature_cols=feature_cols, target_col=target_col,
                           id_col=id_col, seq_len=seq_len, pad=True)
    X, _, _ = windows_to_arrays(windows, seq_len, target_col, id_col)
    X = torch.tensor(_scale(scaler, X))

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(X[i:i + batch_size].to(device)).cpu()
                          for i in range(0, len(X), batch_size)]).squeeze(-1).numpy()

    # Windows come grouped by sample; put the predictions back in df's row order
    pred = pd.Series(pred, index=windows.index).reindex(positional.index)
    return pd.Series(pred.to_numpy(), index=df.index, name='predicted')


def summarize_cv_results(fold_results, n_folds=2):
    """Print and return mean/std of train and validation RMSE across all runs."""
    summary = {}
    print(f"\n=== Summary over {len(fold_results)} runs "
          f"({len(fold_results) // n_folds}x{n_folds} CV) ===")
    for key in ['train_rmse', 'val_rmse']:
        values = np.array([r[key] for r in fold_results], dtype=float)
        summary[key] = {'mean': values.mean(), 'std': values.std(ddof=1), 'values': values}
        print(f"  {key:10s}: {values.mean():.4f} +/- {values.std(ddof=1):.4f}")

    repeats = sorted({r['repeat'] for r in fold_results})
    print("\n  Per-repetition mean val_rmse:")
    rep_means = []
    for rep in repeats:
        m = np.mean([r['val_rmse'] for r in fold_results if r['repeat'] == rep])
        rep_means.append(m)
        print(f"    repeat {rep}: {m:.4f}")
    summary['repeat_val_rmse_means'] = np.array(rep_means)
    print(f"  Spread across repetitions (std): {np.std(rep_means, ddof=1):.4f}")
    return summary


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _boxplot(ax, data, tick_labels):
    """Draw a boxplot, handling the matplotlib rename of `labels` -> `tick_labels`."""
    try:
        return ax.boxplot(data, tick_labels=tick_labels)
    except TypeError:
        return ax.boxplot(data, labels=tick_labels)


def plot_cv_boxplots(fold_results, n_folds=2, save_name='lstm_5x2cv_boxplot.pdf'):
    """Box plot of train vs validation RMSE across all runs, points labelled by repetition."""
    train_rmse = [r['train_rmse'] for r in fold_results]
    val_rmse = [r['val_rmse'] for r in fold_results]
    repeats = [r.get('repeat', 0) for r in fold_results]
    n_runs = len(fold_results)

    fig, ax = plt.subplots(figsize=(6, 5))
    _boxplot(ax, [train_rmse, val_rmse], ['Train', 'Validation'])

    rng = np.random.default_rng(0)
    for col, values in enumerate([train_rmse, val_rmse], start=1):
        xs = col + rng.uniform(-0.08, 0.08, size=len(values))
        ax.scatter(xs, values, s=18, zorder=3, alpha=0.7, color='darkorange')
        for x, v, rep in zip(xs, values, repeats):
            ax.annotate(str(rep), (x, v), fontsize=6, xytext=(3, 0),
                        textcoords='offset points', va='center', alpha=0.7)

    ax.set_title("")
    ax.set_ylabel('RMSE')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join('..', 'figures', 'LSTM_plots', save_name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.show()


def plot_step_prediction(model, scaler, df, step_id, feature_cols, model_params, hip='',
                         target_col=['True Hip Angle'], id_col='id', step_col=None,
                         x_col=None, save_name=None):
    """Plot the predicted hip angle over the true hip angle for one step.

    df:       the data holding the step, e.g. test_df, in the layout
              make_windows() takes
    step_id:  the value that identifies the step in step_col
    hip:      side label for the title and axis, e.g. 'Left'
    step_col: column that identifies steps. Defaults to id_col, i.e. one step
              is one sample. If steps are parts of samples, pass their column:
              predictions are still made over each whole sample, so every
              observation keeps its full history.
    x_col:    column for the x axis (e.g. a time column); defaults to the
              observation number within the step

    A sample's first seq_len - 1 observations are predicted from padded
    windows, with less history; they are shaded.

    Returns a DataFrame with the step's true and predicted values.
    """
    seq_len = list(model_params.values())[0]   # first entry, as cross_validate() unpacks it
    step_col = step_col or id_col
    target = target_col[0]

    in_step = (df[step_col] == step_id).to_numpy()
    if not in_step.any():
        available = pd.unique(df[step_col]).tolist()
        raise ValueError(f"No rows with {step_col} == {step_id!r}. "
                         f"Available values include: {available[:10]}")

    # Predict over the whole sample the step belongs to, then keep the step
    sample_ids = pd.unique(df.loc[in_step, id_col])
    if len(sample_ids) > 1:
        raise ValueError(f"{step_col} == {step_id!r} occurs in {len(sample_ids)} samples. "
                         f"Pass only one sample's rows, e.g. df[df['{id_col}'] == ...].")
    in_samples = df[id_col].isin(sample_ids).to_numpy()
    samples = df[in_samples]
    predicted = predict_observations(model, scaler, samples, feature_cols, model_params,
                                     target_col, id_col)
    # Observations with fewer than seq_len - 1 earlier ones in their sample were padded
    padded = (samples.groupby(id_col, sort=False).cumcount() < seq_len - 1).to_numpy()

    keep = in_step[in_samples]
    step = pd.DataFrame({'true': samples[target].to_numpy()[keep],
                         'predicted': predicted.to_numpy()[keep]},
                        index=samples.index[keep])
    padded = padded[keep]
    x = (samples[x_col].to_numpy()[keep] if x_col is not None
         else np.arange(1, len(step) + 1))
    rmse = np.sqrt(np.mean((step['predicted'] - step['true']) ** 2))

    side = f'{hip} Hip'.strip()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # if padded.any():
    #     n_padded = padded.sum()
    #     x_end = x[n_padded] if n_padded < len(x) else x[-1]
    #     ax.axvspan(x[0], x_end, color='grey', alpha=0.15,
    #                label='Padded windows (less history)')
    ax.plot(x, step['true'], color='black', linewidth=2, label='True')
    ax.plot(x, step['predicted'], color='darkorange', linewidth=2, linestyle='--',
            label='LSTM Prediction')

    # ax.set_title(f'{side}, step {step_id}: RMSE = {rmse:.2f}')
    ax.set_xlabel(x_col or 'Time step')
    ax.set_ylabel(f'{side} Angle')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join('..', 'figures', 'LSTM_plots', save_name or f'{hip}_hip_lstm_step_{step_id}_prediction.pdf')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.show()
    return step


# ---------------------------------------------------------------------------
# SHAP on the whole data (one trained model, every window)
# ---------------------------------------------------------------------------

def _raw_windows(df, feature_cols, target_col, id_col, seq_len):
    """Padded, unscaled windows of df: X (n_windows, seq_len, n_features) and window ids."""
    windows = make_windows(df=df, feature_cols=feature_cols, target_col=target_col,
                           id_col=id_col, seq_len=seq_len, pad=True)
    X, _, ids = windows_to_arrays(windows, seq_len, target_col, id_col)
    return X, ids


def compute_shap(model, train_df, explain_data, feature_cols, model_params, scaler=None,
                 target_col=['True Hip Angle'], id_col='id', n_background=200,
                 nsamples=200, max_windows_per_sample=None, seed=412):
    """SHAP values of one trained model, computed on whole datasets.

    Take the final model, draw a background sample from its training data, 
    and explain every window of the data passed in.

    model:        trained LSTMRegressor, e.g. from train_final_model()
    train_df:     the data the model was trained on; the background comes from it
    explain_data: a DataFrame, or a dict of named DataFrames to explain. Each
                  is windowed separately, so sample ids may repeat between them.
    model_params: the same dict given to train_final_model() (only seq_len is used)
    scaler:       the scaler returned by train_final_model(). If None, it is
                  refitted on train_df exactly as train_final_model() fits it,
                  so a model loaded from its saved weights can be explained too.
    n_background: number of randomly drawn training windows in the background
    nsamples:     expected-gradients samples per explained window
    max_windows_per_sample: explain at most this many randomly chosen windows
                  per sample (None = every window)

    Uses shap.GradientExplainer (expected gradients) on a CPU copy of the
    model. Each explained window gets one SHAP value per feature: the sum of
    that feature's attributions over the window's real (non-padded) timesteps,
    i.e. its whole contribution to that prediction, in units of the response.
    Attributions on padded steps and on the padding channel are left out, so
    base_value plus a window's values approximates its prediction only for
    windows without padding.

    Returns a dict with
      'values':        (n_windows, n_features) SHAP values
      'data':          (n_windows, n_features) raw feature values at the
                       observation each window predicts (colours the beeswarm)
      'ids', 'sets':   sample id of each window and the name of the DataFrame
                       it came from
      'feature_names': list of feature names
      'base_value':    mean prediction over the background windows
    """
    import shap  # imported here so the rest of this module works without shap installed

    seq_len = list(model_params.values())[0]   # first entry, as cross_validate() unpacks it
    if isinstance(explain_data, pd.DataFrame):
        explain_data = {'data': explain_data}

    # Background: random training windows, scaled as in training
    X_train, _ = _raw_windows(train_df, feature_cols, target_col, id_col, seq_len)
    n_features = X_train.shape[2]
    if scaler is None:
        scaler = StandardScaler().fit(X_train.reshape(-1, n_features))
    rng = np.random.default_rng(seed)
    background_idx = rng.choice(len(X_train), size=min(n_background, len(X_train)),
                                replace=False)
    background = torch.tensor(_scale(scaler, X_train[background_idx]))

    cpu_model = copy.deepcopy(model).cpu().eval()
    explainer = shap.GradientExplainer(cpu_model, background, batch_size=nsamples)
    with torch.no_grad():
        base_value = cpu_model(background).mean().item()

    values, data, ids, sets = [], [], [], []
    n_samples_total = sum(df[id_col].nunique() for df in explain_data.values())
    n_done, start = 0, time.time()
    for set_name, df in explain_data.items():
        X_raw, window_ids = _raw_windows(df, feature_cols, target_col, id_col, seq_len)
        X_scaled = torch.tensor(_scale(scaler, X_raw))

        # One sample at a time, to report progress on long runs
        for sample_id in pd.unique(window_ids):
            positions = np.flatnonzero(window_ids == sample_id)
            if max_windows_per_sample is not None and len(positions) > max_windows_per_sample:
                positions = np.sort(rng.choice(positions, size=max_windows_per_sample,
                                               replace=False))
            X_explained = X_scaled[positions]
            phi = explainer.shap_values(X_explained, nsamples=nsamples, rseed=seed + n_done)
            # (n_windows, seq_len, n_channels); drops the axis for the single model output
            phi = np.asarray(phi).reshape(X_explained.shape)

            # The last channel is the padding flag added by _scale(): 0 on real steps
            real_steps = (X_explained[:, :, -1] == 0).numpy()
            values.append((phi[:, :, :n_features] * real_steps[:, :, None]).sum(axis=1))
            data.append(X_raw[positions][:, -1, :])   # last step = observation predicted
            ids.append(window_ids[positions])
            sets.append(np.full(len(positions), set_name))

            n_done += 1
            if n_done % 10 == 0 or n_done == n_samples_total:
                print(f"  SHAP: {n_done}/{n_samples_total} samples explained "
                      f"({(time.time() - start) / 60:.1f} min)")

    return {'values': np.concatenate(values), 'data': np.concatenate(data),
            'ids': np.concatenate(ids), 'sets': np.concatenate(sets),
            'feature_names': list(feature_cols), 'base_value': base_value}


def shap_explanation(shap_results, sets=None):
    """A shap.Explanation of the results, for use with any shap plot (bar, scatter, ...).

    sets: names of the DataFrames to include, e.g. ['test']; None = all.
    """
    import shap

    keep = np.ones(len(shap_results['ids']), dtype=bool)
    if sets is not None:
        keep = np.isin(shap_results['sets'], sets)
    return shap.Explanation(values=shap_results['values'][keep],
                            base_values=np.full(keep.sum(), shap_results['base_value']),
                            data=shap_results['data'][keep],
                            feature_names=shap_results['feature_names'])


def summarize_shap_results(shap_results):
    """Rank features by mean |SHAP| over all explained windows, with spread across samples.

    shap_results: output of compute_shap().

    ranking has one row per feature, most important first:
      mean_abs_shap        mean |SHAP| over every explained window, the usual
                           SHAP global importance, in units of the response
      sd_samples           standard deviation across samples of each sample's
                           mean |SHAP|
      rank_mean_samples,   mean and standard deviation of the feature's rank
      rank_sd_samples      (1 = most important) across samples
      mean_abs_shap_<set>  mean |SHAP| within each explained DataFrame (e.g.
                           train, test), when there is more than one

    The spreads are descriptive, not standard errors.

    Returns a dict with the 'ranking' DataFrame and 'by_sample', one row per
    (set, sample) holding that sample's mean |SHAP| per feature.
    """
    feature_names = shap_results['feature_names']
    abs_values = pd.DataFrame(np.abs(shap_results['values']), columns=feature_names)
    abs_values['set'] = shap_results['sets']
    abs_values['id'] = shap_results['ids']

    by_sample = abs_values.groupby(['set', 'id'])[feature_names].mean()
    rank_by_sample = by_sample.rank(axis=1, ascending=False)

    ranking = pd.DataFrame({
        'mean_abs_shap': abs_values[feature_names].mean(),
        'sd_samples': by_sample.std(ddof=1),
        'rank_mean_samples': rank_by_sample.mean(),
        'rank_sd_samples': rank_by_sample.std(ddof=1),
    })
    set_names = pd.unique(shap_results['sets'])
    if len(set_names) > 1:
        for set_name in set_names:
            in_set = abs_values['set'] == set_name
            ranking[f'mean_abs_shap_{set_name}'] = abs_values.loc[in_set, feature_names].mean()
    ranking = ranking.sort_values('mean_abs_shap', ascending=False)
    ranking.insert(0, 'rank', np.arange(1, len(ranking) + 1))
    ranking.index.name = 'feature'

    print(f"\n=== SHAP feature importance: {len(abs_values)} windows, "
          f"{len(by_sample)} samples ({', '.join(set_names)}) ===")
    print("  mean_abs_shap is in units of the response; sd_samples is the spread "
          "across samples\n")
    print(ranking.round(3).to_string())
    return {'ranking': ranking, 'by_sample': by_sample}


def plot_shap_beeswarm(shap_results, ranking=None, sets=None, max_display=None,
                       title=None, xlabel='SHAP value',
                       save_name='lstm_shap_beeswarm.pdf'):
    """Beeswarm plot of the SHAP values from compute_shap().

    Each dot is one explained window. Its position is the feature's SHAP value
    for that prediction (summed over the window's timesteps) and its colour is
    the feature's value at the observation being predicted.

    ranking: the 'ranking' DataFrame from summarize_shap_results(). When given,
    features are listed in its order; otherwise by mean |SHAP| of the dots.
    sets:    names of the DataFrames to plot, e.g. ['test']; None = all.
    """
    import shap  # imported here so the rest of this module works without shap installed

    explanation = shap_explanation(shap_results, sets)
    feature_names = shap_results['feature_names']
    if ranking is not None:
        order = np.array([feature_names.index(name) for name in ranking.index])
    else:
        order = shap.Explanation.abs.mean(0)

    # Draw on a new figure; otherwise shap draws on whatever figure is current
    n_rows = min(max_display or len(feature_names), len(feature_names))
    fig, ax = plt.subplots(figsize=(8, 0.5 * n_rows + 1.5))
    shap.plots.beeswarm(explanation, order=order,
                        max_display=max_display or len(feature_names),
                        color_bar_label='Feature value at predicted step',
                        ax=ax, plot_size=None, show=False)
    set_label = ', '.join(sets) if sets is not None else ', '.join(pd.unique(shap_results['sets']))
    ax.set_title(title or f'SHAP values of {len(explanation.values)} windows ({set_label})')
    ax.set_xlabel(xlabel)

    plt.tight_layout()
    out_path = os.path.join('..', 'figures', 'LSTM_plots', save_name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()