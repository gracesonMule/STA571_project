"""XGBoost hip-angle regression with the LSTM experiment's window and CV layout."""
from pathlib import Path
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['Motor Angle', 'Combined FSR', 'Motor Torque', 'Delta Time', 'Percent Gait']
TARGET = 'True Hip Angle'
# Shared sequence length and learning rate; tree-specific settings are not LSTM equivalents.
PARAMS = dict(seq_len=20, n_estimators=350, max_depth=4, learning_rate=1e-2,
              min_child_weight=4, subsample=0.9, colsample_bytree=0.9,
              reg_lambda=2.0, reg_alpha=0.0, objective='reg:squarederror',
              eval_metric='rmse', tree_method='hist', importance_type='total_gain',
              n_jobs=2, report_rounds=10)


def set_seed(seed=412):
    random.seed(seed)
    np.random.seed(seed)


def find_data_file(data_dir, filename):
    matches = sorted(p for p in Path(data_dir).rglob(filename) if p.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected one {filename} under {data_dir}; found {matches}')
    return matches[0]


def read_df(fpath):
    """Use the supplied generator's separator-based IDs; keep all real rows as in LSTM.

    Standalone to support both versions of create_5x2_folds (read_df/read_train_df).
    """
    df = pd.read_csv(fpath)
    if list(df.columns) != FEATURES + [TARGET]:
        raise ValueError(f'Unexpected columns: {fpath}')
    df = df.apply(pd.to_numeric, errors='raise')
    mask = df.eq(-25).all(axis=1)
    df['id'] = mask.cumsum()
    df = df.loc[~mask].reset_index(drop=True)
    if not len(df) or not np.isfinite(df[FEATURES + [TARGET]].to_numpy()).all():
        raise ValueError(f'Empty or nonfinite dataset: {fpath}')
    return df


def clean_boundaries(df, enabled=False):
    """Optional removal of 100%-then-0% leading duplicate endpoints; off to match LSTM."""
    if not enabled:
        return df.copy().reset_index(drop=True)
    g = df.groupby('id', sort=False)
    mask = g.cumcount().eq(0) & df['Percent Gait'].eq(100) & g['Percent Gait'].shift(-1).eq(0)
    return df.loc[~mask].reset_index(drop=True)


def make_windows(df, feature_cols, target_col, seq_len, id_col='id', pad=True):
    """Match LSTM's timestep-first windows, with NaN left padding and no cross-ID history."""
    if seq_len < 1:
        raise ValueError('seq_len must be positive')
    feature_cols, target_col = list(feature_cols), list(target_col)
    if len(target_col) != 1:
        raise ValueError('One continuous hip-angle target is required')
    window_cols = [f'{name}_t{k}' for k in range(seq_len) for name in feature_cols]
    parts = []
    for sample_id, g in df.groupby(id_col, sort=False):
        values = g[feature_cols].to_numpy(np.float32)
        if pad:
            values = np.vstack([np.full((seq_len-1, len(feature_cols)), np.nan, np.float32), values])
        n = len(values)-seq_len+1
        if n < 1:
            continue
        X = np.stack([values[i:i+seq_len].ravel() for i in range(n)])
        y = g[target_col].to_numpy(np.float32)[-n:]
        part = pd.DataFrame(np.hstack([X, y]), columns=window_cols+target_col, index=g.index[-n:])
        part.insert(0, id_col, sample_id)
        parts.append(part)
    if not parts:
        raise ValueError('No windows were created')
    return pd.concat(parts)


def windows_to_arrays(windows, seq_len, target_col=(TARGET,), id_col='id'):
    """XGBoost requires a 2D matrix, unlike the 3D LSTM array; preserve column names."""
    X = windows.drop(columns=list(target_col)+[id_col])
    if X.shape[1] % seq_len:
        raise ValueError('Window width is inconsistent with seq_len')
    return X, windows[list(target_col)].to_numpy(np.float32).ravel(), windows[id_col].to_numpy()


def make_5x2_splits(groups, n_repeats=5, n_folds=2, base_seed=412):
    """Identical to LSTM: KFold on sorted unique gait IDs, not individual windows."""
    groups = np.asarray(groups)
    ids = np.unique(groups)
    for repeat in range(n_repeats):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=base_seed+repeat)
        for fold, (tr, va) in enumerate(kf.split(ids)):
            yield repeat, fold, np.flatnonzero(np.isin(groups, ids[tr])), np.flatnonzero(np.isin(groups, ids[va]))


def rmse(y, pred):
    y, pred = np.asarray(y, dtype=float).ravel(), np.asarray(pred, dtype=float).ravel()
    if y.shape != pred.shape or not y.size:
        raise ValueError('RMSE requires nonempty equal-length arrays')
    return float(np.sqrt(np.mean((y-pred)**2)))


def _model(model_params, seed):
    params = {k:v for k,v in {**PARAMS, **model_params}.items() if k not in ('seq_len','report_rounds')}
    # All rounds are fitted, exactly as in the LSTM validation loop.
    if params.get('early_stopping_rounds') is not None:
        raise ValueError('Do not use early_stopping_rounds in this fixed-budget experiment')
    params['random_state'] = seed
    return XGBRegressor(**params)


def train_one_fold(X_tr, y_tr, X_va, y_va, model_params, seed=412):
    """Fit full budget and report best validation round, plus fixed-budget RMSE."""
    model = _model(model_params, seed)
    model.fit(X_tr, y_tr, eval_set=[(X_tr,y_tr),(X_va,y_va)], verbose=False)
    hist = model.evals_result()
    tr = np.asarray(hist['validation_0']['rmse'])
    va = np.asarray(hist['validation_1']['rmse'])
    best = int(np.argmin(va)) + 1
    report = int(model_params.get('report_rounds', 10))
    if report > 0:
        for k in range(report, len(va)+1, report):
            print(f'  round {k}: train_rmse={tr[k-1]:.4f} val_rmse={va[k-1]:.4f}')
    # Use exact predictions at selected round; keep full-budget metric as comparison.
    metrics = dict(round=best, train_rmse=rmse(y_tr, model.predict(X_tr, iteration_range=(0,best))),
                   val_rmse=rmse(y_va, model.predict(X_va, iteration_range=(0,best))),
                   fixed_train_rmse=rmse(y_tr,model.predict(X_tr)),
                   fixed_val_rmse=rmse(y_va,model.predict(X_va)))
    return metrics, model


def cross_validate(windows, model_params, n_repeats=5, n_folds=2, base_seed=412,
                   seed_each_run=True, target_col=(TARGET,), id_col='id'):
    X,y,groups = windows_to_arrays(windows, model_params['seq_len'], target_col, id_col)
    results = []
    for repeat, fold, tr, va in make_5x2_splits(groups,n_repeats,n_folds,base_seed):
        run = repeat*n_folds+fold
        print(f'\n--- Repeat {repeat+1}/{n_repeats}, Fold {fold+1}/{n_folds} (run {run+1}/{n_repeats*n_folds}) ---')
        metrics,_ = train_one_fold(X.iloc[tr],y[tr],X.iloc[va],y[va],model_params,base_seed+run if seed_each_run else base_seed)
        metrics.update(repeat=repeat+1,fold=fold+1,run=run+1,n_train=len(tr),n_val=len(va),
                       n_train_ids=len(np.unique(groups[tr])),n_val_ids=len(np.unique(groups[va])))
        print(f"  {metrics['n_train_ids']} train ids / {metrics['n_val_ids']} val ids -> best round {metrics['round']}: val_rmse={metrics['val_rmse']:.4f}")
        results.append(metrics)
    return results


def summarize_cv_results(fold_results,n_folds=2):
    df = pd.DataFrame(fold_results)
    summary = {}
    print(f'\n=== Summary over {len(df)} runs ({len(df)//n_folds}x{n_folds} CV) ===')
    for key in ['train_rmse','val_rmse','fixed_train_rmse','fixed_val_rmse']:
        values = df[key].to_numpy(float)
        summary[key] = dict(mean=values.mean(),std=values.std(ddof=1),values=values)
        print(f'  {key:18s}: {values.mean():.4f} +/- {values.std(ddof=1):.4f}')
    means = df.groupby('repeat').val_rmse.mean()
    summary['repeat_val_rmse_means'] = means.to_numpy()
    print('  Per-repetition mean val_rmse:\n'+means.to_string())
    print(f'  Spread across repetitions (std): {means.std():.4f}')
    return summary


def _save_plot(fig, save_name, figures_dir, show=True):
    path = Path(figures_dir)/save_name
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(); fig.savefig(path,dpi=150,bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_cv_boxplots(fold_results,n_folds=2,save_name='xgb_5x2cv_boxplot.png',figures_dir=PROJECT_ROOT/'figures',show=True):
    df=pd.DataFrame(fold_results); fig,ax=plt.subplots(figsize=(6,5))
    vals=[df.train_rmse,df.val_rmse]
    ax.boxplot(vals); ax.set_xticks([1,2],['Train','Validation'])
    rng=np.random.default_rng(0)
    for col,values in enumerate(vals,1):
        xs=col+rng.uniform(-.08,.08,len(df)); ax.scatter(xs,values,s=18,color='darkorange',alpha=.7)
        for x,v,r in zip(xs,values,df.repeat):
            ax.annotate(str(r),(x,v),fontsize=6,xytext=(3,0),textcoords='offset points')
    ax.set(title=f'{len(df)//n_folds}x{n_folds} CV RMSE ({len(df)} runs)',ylabel='RMSE (target units)'); ax.grid(alpha=.3)
    return _save_plot(fig,save_name,figures_dir,show)


def train_final_model(train_df,test_df,feature_cols,weights_fpath,hip,model_params,
                      target_col=(TARGET,),id_col='id',seed=412,figures_dir=PROJECT_ROOT/'figures',show=True):
    """Refit full fixed budget as in LSTM; test curve is display only, never selects trees."""
    seq=model_params['seq_len']
    X_tr,y_tr,_=windows_to_arrays(make_windows(train_df,feature_cols,target_col,seq,id_col),seq,target_col,id_col)
    X_te,y_te,ids=windows_to_arrays(make_windows(test_df,feature_cols,target_col,seq,id_col),seq,target_col,id_col)
    model=_model(model_params,seed)
    model.fit(X_tr,y_tr,eval_set=[(X_tr,y_tr)],verbose=False)
    # Calculate holdout trajectory only after training has completed (no holdout-based tuning).
    tr=np.asarray(model.evals_result()['validation_0']['rmse']); rounds=np.arange(1,len(tr)+1)
    te=np.array([rmse(y_te,model.predict(X_te,iteration_range=(0,int(k)))) for k in rounds])
    fig,ax=plt.subplots(figsize=(8,5)); ax.plot(rounds,tr,label='training'); ax.plot(rounds,te,label='test'); ax.legend(loc='center right'); ax.set(xlabel='Boosting round',ylabel=f'RMSE ({hip} Hip)')
    _save_plot(fig,f'{hip.lower()}_hip_xgb_learning_curve.png',figures_dir,show)
    pred=model.predict(X_te); test_rmse=rmse(y_te,pred)
    path=Path(weights_fpath); path.parent.mkdir(parents=True,exist_ok=True); model.save_model(path)
    pd.DataFrame({'round':rounds,'train_rmse':tr,'test_rmse':te}).to_csv(path.parent/f'{hip.lower()}_hip_xgb_learning_curve.csv',index=False)
    pd.DataFrame({'id':ids,'true_angle':y_te,'prediction':pred}).to_csv(path.parent/f'{hip.lower()}_hip_xgb_predictions.csv',index=False)
    print(f'\nFinal model ({len(tr)} rounds): train RMSE = {tr[-1]:.4f}, test RMSE = {test_rmse:.4f} ({len(y_te)} windows from {len(np.unique(ids))} test ids)')
    return model,test_rmse


def summarize_gain(model,feature_cols,seq_len):
    """Aggregate total split gain over all lags into five sensor-level percentages."""
    scores=model.get_booster().get_score(importance_type='total_gain')
    s=pd.Series({f:sum(scores.get(f'{f}_t{k}',0.) for k in range(seq_len)) for f in feature_cols},name='total_gain_pct')
    if s.sum(): s=100*s/s.sum()
    return s.sort_values(ascending=False).rename_axis('feature').to_frame()


def plot_gain(gain,save_name='xgb_gain.png',figures_dir=PROJECT_ROOT/'figures',show=True):
    fig,ax=plt.subplots(figsize=(7,4)); gain.sort_values('total_gain_pct').plot.barh(ax=ax,legend=False); ax.set(xlabel='Total gain (%)',ylabel='',title='XGBoost sensor importance (all lags)')
    return _save_plot(fig,save_name,figures_dir,show)


def run_hip(hip,data_dir=PROJECT_ROOT/'data',out_dir=PROJECT_ROOT/'notebooks'/'model_weights',figures_dir=PROJECT_ROOT/'figures',model_params=None,feature_cols=None,remove_boundary=False,show=True):
    """Optional terminal orchestration; notebooks expose each step separately."""
    hip=hip.capitalize()
    if hip not in ('Left','Right'): raise ValueError('hip must be Left or Right')
    model_params={**PARAMS,**(model_params or {})}; feature_cols=list(FEATURES if feature_cols is None else feature_cols)
    set_seed(); train=clean_boundaries(read_df(find_data_file(data_dir,f'trainingData{hip}HipAngle.csv')),remove_boundary)
    test=clean_boundaries(read_df(find_data_file(data_dir,f'testingData{hip}HipAngle.csv')),remove_boundary)
    windows=make_windows(train,feature_cols,[TARGET],model_params['seq_len'])
    results=cross_validate(windows,model_params); summary=summarize_cv_results(results)
    prefix=f'{hip.lower()}_hip_xgb'; out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out_dir/f'{prefix}_cv.csv',index=False)
    plot_cv_boxplots(results,save_name=f'{prefix}_5x2cv_boxplots.png',figures_dir=figures_dir,show=show)
    model,test_rmse=train_final_model(train,test,feature_cols,out_dir/f'{prefix}.json',hip,model_params,figures_dir=figures_dir,show=show)
    gain=summarize_gain(model,feature_cols,model_params['seq_len']); gain.to_csv(out_dir/f'{prefix}_gain.csv'); plot_gain(gain,save_name=f'{prefix}_gain.png',figures_dir=figures_dir,show=show)
    pd.DataFrame([dict(hip=hip,cv_mean_rmse=summary['val_rmse']['mean'],cv_sd=summary['val_rmse']['std'],fixed_cv_mean_rmse=summary['fixed_val_rmse']['mean'],test_rmse=test_rmse)]).to_csv(out_dir/f'{prefix}_summary.csv',index=False)
    return model,summary,test_rmse,gain
