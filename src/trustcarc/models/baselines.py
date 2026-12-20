import numpy as np
import optuna
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

FAMILIES={"RandomForest":RandomForestRegressor,"GradientBoosting":GradientBoostingRegressor,"XGBoost":XGBRegressor}

def fit_heads(family,params,seed,x,y):
    kwargs={"random_state":seed,**params}
    if family!="GradientBoosting":
        kwargs["n_jobs"]=1
    models=[]
    for col in y.T:
        observed=np.isfinite(col)
        model=FAMILIES[family](**kwargs).fit(x[observed],col[observed]) if observed.any() else None
        models.append(model)
    return models

def predict(models,x):
    return np.column_stack([m.predict(x) if m is not None else np.full(len(x),np.nan) for m in models])

def tune(family,batches,cfg,seed):
    """Each family sees the identical preprocessed inner folds and validation budget."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    def objective(trial):
        params={}
        for k,(lo,hi) in cfg["space"][family].items():
            params[k]=trial.suggest_int(k,lo,hi) if isinstance(lo,int) else trial.suggest_float(k,lo,hi,log=True)
        losses=[]
        for x,y,v,z in batches:
            pred=predict(fit_heads(family,params,seed,x,y),v)
            for j in range(z.shape[1]):
                ok=np.isfinite(z[:,j]+pred[:,j])
                if ok.any():
                    losses.append(np.sqrt(np.mean((pred[ok,j]-z[ok,j])**2)))
        return np.mean(losses) if losses else float("inf")
    study.optimize(objective,n_trials=cfg["trials"])
    return study.best_params,[{"params":t.params,"validation_rmse":t.value} for t in study.trials]
