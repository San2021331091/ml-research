"""Development-only evaluation of classifier heads on a pretrained yield encoder."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from trustcarc.evaluation import transfer as cv
from trustcarc.models.transfer import TransferNet, covariance_blocks, marginal_loss


def fit_scores(train, test, targets, seed):
    """Pretrain the encoder on yields, then fit a multitask classification head."""
    cv.check_separation(train, test)
    prep = cv.prepare(train)
    x, query = [torch.from_numpy(cv.design(prep, f)) for f in (train, test)]
    y = cv.outcomes(train)
    scale = np.maximum(np.sqrt(np.nanmean(y ** 2, axis=0)), 1e-4)
    normalized = torch.tensor(y / scale, dtype=torch.float32)
    torch.manual_seed(seed)
    model = TransferNet(x.shape[1], len(targets), 32, hierarchical=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    blocks = covariance_blocks(train)
    for _ in range(25):
        mu, noise = model(x)
        loss = marginal_loss(mu, noise, normalized, blocks, model.effects())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
    model.eval()
    cut = train[targets].median().to_numpy()
    observed = train[targets].to_numpy()
    mask = torch.from_numpy(np.isfinite(observed))
    binary = torch.tensor(observed > cut, dtype=torch.float32)
    with torch.no_grad():
        initial = np.expm1(model(query)[0].numpy() * scale)
    head = torch.nn.Linear(32, len(targets))
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": .0005},
        {"params": head.parameters(), "lr": .005}], weight_decay=.01)
    for _ in range(30):
        model.train()
        logits = head(model.encoder(x))
        losses = F.binary_cross_entropy_with_logits(logits, binary, reduction="none")
        loss = (losses.mul(mask).sum(0) / mask.sum(0).clamp_min(1)).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.encoder.parameters()) + list(head.parameters()), 5.)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        probability = head(model.encoder(query)).sigmoid().numpy()
    return cut, probability, initial


def evaluate(seed):
    cfg = cv.config("configs/transfer.yaml")
    frame = cv.read_cohort(cfg, "development")
    targets = cfg["targets"]
    group = cv.groups(frame, "group_source")
    rows = []
    thresholds = np.array([.5, .35, .65])  # Prefer 0.5 on a tie.
    for fold, name in enumerate(sorted(set(group))):
        train, test = frame[group != name], frame[group == name]
        inner = []
        for a, b in cv.splits(train, seed, 3):
            cut, prob, _ = fit_scores(a, b, targets, seed)
            for lab in b.lab.unique():
                select = b.lab.eq(lab).to_numpy()
                actual = b.loc[select, targets].to_numpy()
                correct = (prob[select, :, None] >= thresholds) == (actual > cut)[:, :, None]
                count = np.isfinite(actual).sum(0)[:, None]
                inner.append((correct * np.isfinite(actual)[:, :, None]).sum(0) / np.where(count, count, np.nan))
        chosen = thresholds[np.nanmean(inner, axis=0).argmax(1)]
        cut, prob, initial = fit_scores(train, test, targets, seed)
        saved = pd.read_csv(Path("results/transfer") / f"fold_{fold:02d}" / "predictions.csv")
        saved = saved[(saved.model == "Hierarchical") & (saved.seed == seed)]
        original = saved.pivot(index="measurement_id", columns="target", values="log_pred").loc[test.measurement_id, targets]
        for j, target in enumerate(targets):
            keep = test[target].notna().to_numpy()
            if not keep.any():
                continue
            truth = test.loc[keep, target].to_numpy() > cut[j]
            majority = (train[target].dropna() > cut[j]).mean() > .5
            for method, pred in {
                "Training majority": np.full(len(test), majority),
                "Benchmark hierarchical": np.expm1(original.iloc[:, j].to_numpy()) > cut[j],
                "Before fine-tuning": initial[:, j] > cut[j],
                "Fine-tuned, 0.5": prob[:, j] >= .5,
                "Fine-tuned, selected cutoff": prob[:, j] >= chosen[j],
            }.items():
                pred = pred[keep]
                tp, fp, fn = (int(v.sum()) for v in (pred & truth, pred & ~truth, ~pred & truth))
                rows.append(dict(seed=seed, lab=test.lab.iloc[0], target=target, model=method,
                    n=len(truth), positive=int(truth.sum()), predicted_positive=int(pred.sum()),
                    yield_cutoff=cut[j], selected_probability=chosen[j] if method.endswith("selected cutoff") else np.nan,
                    accuracy=(pred == truth).mean(), precision=tp/(tp+fp) if tp+fp else np.nan,
                    recall=tp/(tp+fn) if tp+fn else np.nan, f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path("results/classification")
    out.mkdir(parents=True, exist_ok=True)
    rows = [row for seed in range(args.seed, 5) for row in evaluate(seed)]
    pd.DataFrame(rows).to_csv(out / "grouped_finetuning.csv", index=False)
