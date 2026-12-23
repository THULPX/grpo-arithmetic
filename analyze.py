from pathlib import Path
import os, numpy as np, pandas as pd

os.chdir(Path(__file__).resolve().parent)
out = Path("results_v2")


def read(name="runs"):
    return pd.read_csv(out / (name + ".csv"))


def save(df, name):
    print(name, df.to_string())
    df.to_csv(out / (name + ".csv"))


rows = []
group = {}
for seed in [42, 43, 44]:
    for stage, folder in [
        ("old", Path("results") / ("" if seed == 42 else f"seed{seed}")),
        ("new", out / str(seed)),
    ]:
        x = pd.read_csv(folder / "predictions.csv")
        if not rows:
            ref = x[["question", "truth"]]
        assert ref.equals(x[["question", "truth"]]) and len(x) == 80
        for r in pd.read_csv(folder / "runs.csv").itertuples():
            if stage == "new" and r.mode == "base":
                continue
            err = abs(x[r.mode] - x.truth)
            assert r.correct == (err == 0).sum() and np.isclose(err.mean(), r.mae)
            rows.append(
                dict(
                    seed=seed,
                    mode=r.mode,
                    correct=r.correct,
                    n=80,
                    accuracy=r.correct / 80,
                    mae=r.mae,
                    seconds=r.seconds,
                )
            )
            group.setdefault(r.mode, []).append(x[r.mode].to_numpy())
a = pd.DataFrame(rows)
a.to_csv(out / "runs.csv", index=False)
s = a.groupby("mode").agg(
    correct=("correct", "sum"),
    accuracy=("accuracy", "mean"),
    mae=("mae", "mean"),
    std=("accuracy", "std"),
)
for name, p in group.items():
    ref[name] = np.median(p, axis=0).astype(int)
    s.loc[name, "median_vote_correct"] = int((ref[name] == ref.truth).sum())
ref.to_csv(out / "median_vote.csv", index=False)
save(s, "summary")
