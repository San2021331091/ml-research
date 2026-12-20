"""Nested lab-group validation of classifiers for the existing above-median task."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from trustcarc.evaluation import transfer as cv


def candidates(seed):
    return {
        "logistic C=0.1": LogisticRegression(C=.1, max_iter=500),
        "logistic C=1": LogisticRegression(C=1, max_iter=500),
        "RBF SVM C=1": SVC(C=1),
        "RBF SVM C=10": SVC(C=10),
        "extra trees leaf=3": ExtraTreesClassifier(n_estimators=48, min_samples_leaf=3, random_state=seed),
        "extra trees leaf=8": ExtraTreesClassifier(n_estimators=48, min_samples_leaf=8, random_state=seed),
    }


def scores(train, test, targets, seed, selected=None):
    cv.check_separation(train, test)
    prep = cv.prepare(train)
    x, query = cv.design(prep, train), cv.design(prep, test)
    out = []
    for target in targets:
        cutoff = train[target].median()
        observed = train[target].notna()
        binary = (train.loc[observed, target] > cutoff).to_numpy()
        for name, model in candidates(seed).items():
            if selected is not None and selected[target] != name:
                continue
            pred = (model.fit(x[observed], binary).predict(query) if len(np.unique(binary)) > 1
                    else np.full(len(test), binary[0]))
            for lab in test.lab.unique():
                mask = test.lab.eq(lab) & test[target].notna()
                if mask.any():
                    truth = test.loc[mask, target].to_numpy() > cutoff
                    guess = pred[mask]
                    out.append(dict(target=target, lab=lab, seed=seed, model=name,
                                    cutoff=cutoff, n=len(truth), tp=int((truth & guess).sum()),
                                    tn=int((~truth & ~guess).sum()), fp=int((~truth & guess).sum()),
                                    fn=int((truth & ~guess).sum()), accuracy=np.mean(truth == guess)))
    return out


def run(seed):
    cfg = cv.config("configs/transfer.yaml")
    frame = cv.read_cohort(cfg, "development")
    targets = cfg["targets"]
    group = cv.groups(frame, "group_source")
    rows = []
    for lab in sorted(set(group)):
        train, test = frame[group != lab], frame[group == lab]
        inner = [row for a, b in cv.splits(train, seed, 3) for row in scores(a, b, targets, seed)]
        table = pd.DataFrame(inner).groupby(["target", "model"]).accuracy.mean().unstack()
        selected = table.reindex(columns=list(candidates(seed))).idxmax(axis=1)
        rows.extend(scores(train, test, targets, seed, selected))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="First of five seeds")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = pd.DataFrame([r for s in range(args.seed, args.seed+5) for r in run(s)])
    path = Path("results/classification/nested_classifiers.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    accuracy = result.groupby(["lab", "target"]).accuracy.mean().groupby("target").mean()
    print(accuracy, "Macro average", accuracy.mean())
