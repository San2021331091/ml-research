"""Soft domain priors. Power/temperature trends can reverse with device and regime.
See Talih et al., doi:10.1021/acs.chemrestox.0c00196 and doi:10.1080/02786826.2016.1257853.
"""
import numpy as np
import torch

def hinge(base,up):
    return (base-up).relu()

def prior_inputs(frame,prep,steps):
    f=prep.physics.transform(frame)
    pert=[]
    for name,step in steps.items():
        if step<=0 or name not in {"power_w","temp_est_c"}:
            raise ValueError("Use positive power/temperature finite differences")
        ok=f[name].notna().to_numpy() & ~frame.device_type.eq("pouch").to_numpy()
        if not ok.any():
            continue
        alt=frame.copy()
        alt["coil_temp_c" if name=="temp_est_c" else name]=f[name]+step
        pert.append((torch.from_numpy(prep.transform(alt)[0]),torch.from_numpy(ok)))
    mass=f.mass_est_mg.copy()
    if "aerosol_mass_mg_puff" in f:
        mass=f.aerosol_mass_mg_puff.combine_first(mass)
    return pert,torch.as_tensor(mass.to_numpy(),dtype=torch.float32)

def terms(model,x,c,priors,task_ids,cfg):
    # Common deterministic forward for both ends of a difference (dropout noise would bias the hinge).
    training=model.training
    model.eval()
    mu,_=model(x,c)
    orig=torch.expm1(mu)
    values={"nonnegative":(-orig).relu().flatten()}
    pert,mass=priors
    carbon=[i for i,t in enumerate(task_ids) if t>=2]
    changes=[hinge(mu[ok][:,carbon],model(up[ok],c[ok])[0][:,carbon]).flatten()
             for up,ok in pert] if carbon else []
    values["monotone"]=torch.cat(changes) if changes else orig.new_empty(0)
    # Sum of selected constituent masses <= configured share of collected mass; Talih et al. (2017).
    # Phase mismatch and collection losses motivate reporting this as a sanity check.
    valid=torch.isfinite(mass) & (mass>0)
    cap=1000*cfg["mass_fraction"]*mass[valid]
    values["mass"]=(orig[valid].sum(1)/cap-1).relu()
    model.train(training)
    return values

def violation_rates(values):
    return {k:((a>0).float().mean().item() if a.numel() else np.nan,a.numel()) for k,a in values.items()}
