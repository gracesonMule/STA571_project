"""Functions for XGBoost hip angle estimation and original 5x2 CV."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
from .create_5x2_folds import read_train_df

FEATURES = ['Motor Angle','Combined FSR','Motor Torque','Delta Time','Percent Gait']
TARGET = 'True Hip Angle'
COLS = FEATURES + [TARGET]
SETS = {'all_5_offline': FEATURES, 'no_offline_gait': FEATURES[:-1]}
PARAMS = dict(objective='reg:squarederror', n_estimators=350, max_depth=4,
              learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
              min_child_weight=4, reg_lambda=2.0, tree_method='hist',
              importance_type='total_gain', random_state=571, n_jobs=2)


def load_data(path):
    """Use the original generator's separator removal and gait ID assignment."""
    df = read_train_df(path)
    if list(df.columns) != COLS + ['id'] or not np.isfinite(df[COLS].to_numpy()).all():
        raise ValueError(f'Unexpected schema or nonfinite values: {path}')
    return df

from pathlib import Path

def find_data_file(data_dir, filename):
    """
    Locate a dataset recursively within the data directory.
    """
    data_dir = Path(data_dir)

    matches = sorted(data_dir.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} inside {data_dir}"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Multiple files found for {filename}:\n"
            + "\n".join(str(path) for path in matches)
        )

    return matches[0]


def clean_boundaries(df, enabled=True):
    """Optional previous-cycle endpoint removal; never changes fold membership."""
    if not enabled:
        return df.copy().reset_index(drop=True)
    g = df.groupby('id', sort=False)
    mask = g.cumcount().eq(0) & df['Percent Gait'].eq(100) & g['Percent Gait'].shift(-1).eq(0)
    return df.loc[~mask].reset_index(drop=True)


def make_5x2_splits(df):
    """Replicate supplied KFold on unique gait IDs, seeds 412-416."""
    ids = df.id.unique()
    for repeat in range(5):
        kf = KFold(n_splits=2, shuffle=True, random_state=412+repeat)
        for fold, (_, va_g) in enumerate(kf.split(ids)):
            mask = df.id.isin(ids[va_g])
            yield repeat, fold, df.loc[~mask].reset_index(drop=True), df.loc[mask].reset_index(drop=True)


def fold_paths(root, repeat, fold):
    return [root / split / f'{kind}_{split}_fold_{repeat}_{fold}.csv'
            for split in ('train','val') for kind in ('X','y')]


def prepare_folds(df, folds_dir, side):
    """Read existing original-format folds or recreate and verify all 40 files per hip."""
    root = Path(folds_dir)
    root.mkdir(parents=True, exist_ok=True)
    matches = [p for p in root.iterdir() if p.is_dir() and p.name.lower() == side.lower()]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous fold directories for {side}')
    root = matches[0] if matches else root / side
    paths = [p for r in range(5) for f in range(2) for p in fold_paths(root,r,f)]
    present = sum(p.is_file() for p in paths)
    if present not in (0,len(paths)):
        raise ValueError(f'Incomplete fold directory: {root} ({present}/40 files)')
    source = 'existing CSV folds (verified)' if present else 'recreated from supplied fold logic'
    folds = []
    for r,f,tr,va in make_5x2_splits(df):
        expected = [tr[['id']+FEATURES],tr[['id',TARGET]],va[['id']+FEATURES],va[['id',TARGET]]]
        actual = []
        for path, frame in zip(fold_paths(root,r,f),expected):
            if not present:
                path.parent.mkdir(parents=True,exist_ok=True)
                frame.to_csv(path,index=False)
            a = pd.read_csv(path)
            pd.testing.assert_frame_equal(a,frame,check_dtype=False,rtol=1e-12,atol=1e-12)
            actual.append(a)
        train = actual[0].assign(**{TARGET:actual[1][TARGET]})[COLS+['id']]
        val = actual[2].assign(**{TARGET:actual[3][TARGET]})[COLS+['id']]
        if set(train.id) & set(val.id):
            raise ValueError('Gait ID overlap between training and validation')
        folds.append((r,f,train,val))
    return folds,source


def rmse(y,pred):
    y,pred = np.asarray(y),np.asarray(pred)
    if y.shape != pred.shape or not y.size:
        raise ValueError('RMSE requires nonempty matching arrays')
    return float(np.sqrt(np.mean((y-pred)**2)))


def fit_model(X,y,params=None):
    return XGBRegressor(**{**PARAMS,**(params or {})}).fit(X,y)


def gain(model,features):
    raw = model.get_booster().get_score(importance_type='total_gain')
    values = np.array([raw.get(f,0.) for f in features])
    return 100*values/values.sum() if values.sum() else values


def permutation_delta(model,X,y,seed,repeats=5):
    """Mean validation RMSE increase; ordinary row-wise permutation is descriptive."""
    if repeats < 1:
        raise ValueError('Permutation repeats must be positive')
    rng=np.random.default_rng(seed); base=rmse(y,model.predict(X)); output={}
    for f in X.columns:
        deltas=[]
        for _ in range(repeats):
            shuffled=X.copy(); shuffled[f]=rng.permutation(X[f].to_numpy())
            deltas.append(rmse(y,model.predict(shuffled))-base)
        output[f]=float(np.mean(deltas))
    return output


def exact_matches(train,test):
    return pd.MultiIndex.from_frame(test[COLS]).isin(pd.MultiIndex.from_frame(train[COLS]))


def run(data_dir,folds_dir,out_dir,feature_sets=None,params=None,remove_boundary=True,permutation_repeats=5):
    """Train 40 CV models and four final models under the default specifications."""
    data_dir,out_dir=Path(data_dir),Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    feature_sets=SETS if feature_sets is None else feature_sets
    cv,holdout,imp,final_imp,audit,predictions=[],[],[],[],[],[]
    for side in ['Left','Right']:
        raw_train=load_data(find_data_file(data_dir, f'trainingData{side}HipAngle.csv'))
        raw_test=load_data(find_data_file(data_dir,f'testingData{side}HipAngle.csv'))
        folds,source=prepare_folds(raw_train,folds_dir,side)
        train,test=clean_boundaries(raw_train,remove_boundary),clean_boundaries(raw_test,remove_boundary)
        match=exact_matches(train,test)
        for split,raw,clean in [('train',raw_train,train),('test',raw_test,test)]:
            audit.append(dict(side=side,split=split,rows_after_separator_removal=len(raw),boundary_rows_removed=len(raw)-len(clean),retained_rows=len(clean),gait_cycles=clean.id.nunique(),exact_test_rows_in_train=int(match.sum()) if split=='test' else None,fold_source=source))
        prepared=[]
        for rep,fold,tr,va in folds:
            tr,va=clean_boundaries(tr,remove_boundary),clean_boundaries(va,remove_boundary)
            prepared.append((rep,fold,tr,va,int(exact_matches(tr,va).sum())))
        for variant,features in feature_sets.items():
            for rep,fold,tr,va,overlap in prepared:
                X,y=tr[features],tr[TARGET]; Xv,yv=va[features],va[TARGET]
                m=fit_model(X,y,params)
                cv.append(dict(side=side,variant=variant,repeat=rep,fold=fold,n_train=len(tr),n_validation=len(va),rmse=rmse(yv,m.predict(Xv)),exact_validation_rows_in_train=overlap,fold_source=source))
                gains=gain(m,features); perm=permutation_delta(m,Xv,yv,571+rep*10+fold,permutation_repeats)
                imp.extend(dict(side=side,variant=variant,repeat=rep,fold=fold,feature=f,total_gain_pct=g,permutation_delta_rmse=perm[f]) for f,g in zip(features,gains))
            m=fit_model(train[features],train[TARGET],params); pred=m.predict(test[features])
            holdout.append(dict(side=side,variant=variant,n_test=len(test),test_rmse=rmse(test[TARGET],pred),test_rmse_excluding_exact_matches=rmse(test.loc[~match,TARGET],pred[~match]) if (~match).any() else np.nan))
            p=test[['id','Percent Gait',TARGET]].rename(columns={'id':'cycle_id'}).copy()
            predictions.append(p.assign(prediction=pred,side=side,variant=variant))
            m.save_model(out_dir/f'{side}_{variant}.json')
            final_imp.extend(dict(side=side,variant=variant,feature=f,final_gain_pct=g) for f,g in zip(features,gain(m,features)))
            print(f'{side} | {variant}: completed ({source})',flush=True)
    cv,h,imp,final_imp,audit=map(pd.DataFrame,(cv,holdout,imp,final_imp,audit))
    pred=pd.concat(predictions,ignore_index=True); keys=['side','variant']
    summary=cv.groupby(keys).rmse.agg(cv_rmse_mean='mean',cv_rmse_sd='std').reset_index().merge(h,on=keys)
    fi=imp.groupby(keys+['feature']).agg(cv_gain_mean_pct=('total_gain_pct','mean'),cv_gain_sd_pct=('total_gain_pct','std'),cv_permutation_mean_delta_rmse=('permutation_delta_rmse','mean'),cv_permutation_sd_delta_rmse=('permutation_delta_rmse','std')).reset_index().merge(final_imp,on=keys+['feature'])
    for name,frame in [('data_audit',audit),('cv_fold_rmse',cv),('rmse_summary',summary),('feature_importance_by_fold',imp),('feature_importance_summary',fi),('holdout_predictions',pred)]:
        frame.to_csv(out_dir/f'{name}.csv',index=False)
    return summary,fi,pred,audit


def plots(summary,fi,pred,out_dir):
    """Save RMSE, gain, permutation importance and observed/predicted plots."""
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True); paths=[]
    for row in summary.itertuples(index=False):
        side,variant=row.side,row.variant; tag=f'{side}_{variant}'
        fig,ax=plt.subplots(figsize=(7,4)); bars=ax.bar(['Mean 5×2 CV','Holdout'],[row.cv_rmse_mean,row.test_rmse]); ax.bar_label(bars,fmt='%.3f'); ax.margins(y=.15)
        ax.set(ylabel='RMSE (target units)',title=tag)
        path=out_dir/f'{tag}_rmse.png'; fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig); paths.append(path)
        f=fi[(fi.side==side)&(fi.variant==variant)]
        for metric,sd,suffix,label in [('cv_gain_mean_pct','cv_gain_sd_pct','gain','Normalized total gain (%) ± fold SD'),('cv_permutation_mean_delta_rmse','cv_permutation_sd_delta_rmse','permutation','Validation RMSE increase ± fold SD')]:
            ax=f.sort_values(metric).plot.barh(x='feature',y=metric,xerr=sd,legend=False,figsize=(8,4)); ax.set(xlabel=label,ylabel='',title=tag)
            path=out_dir/f'{tag}_{suffix}.png'; ax.figure.tight_layout(); ax.figure.savefig(path,dpi=150); plt.close(ax.figure); paths.append(path)
        d=pred[(pred.side==side)&(pred.variant==variant)]; cycle=d.groupby('cycle_id').size().idxmax(); d=d[d.cycle_id==cycle]
        fig,ax=plt.subplots(figsize=(8,4)); ax.plot(d['Percent Gait'],d[TARGET],label='Motion capture',linewidth=2); ax.plot(d['Percent Gait'],d.prediction,label='XGBoost')
        ax.set(xlabel='Offline gait percentage (plot coordinate)',ylabel='Hip angle (target units)',title=f'{tag} | holdout cycle {cycle}'); ax.legend()
        path=out_dir/f'{tag}_gait.png'; fig.tight_layout(); fig.savefig(path,dpi=150); plt.close(fig); paths.append(path)
    return paths
