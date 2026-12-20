from ..uncertainty.heteroscedastic import masked_nll

def objective(model,x,c,ys,cfg,prior):
    mu,lv=model(x,c)
    loss=masked_nll(mu,lv,*ys,model.task_weights if cfg["task_weighting"] else None)
    for k,v in prior.items():
        if v.numel():
            loss=loss+cfg["lambda_"+k]*v.mean()
    return loss
