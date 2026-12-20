def variants(cfg):
    off={k:0. for k in ["lambda_nonnegative","lambda_monotone","lambda_mass"]}
    return {"TRUST":{}, "single_task":{}, "physics_off":{"features":False,**off},
            "features_only":off,"constraints_only":{"features":False},
            "homoscedastic":{"heteroscedastic":False},
            **{"without_"+k:{k:0.} for k in off},
            **{f"learn_{n}pct":{"fraction":n/100} for n in [25,50,75]}}
