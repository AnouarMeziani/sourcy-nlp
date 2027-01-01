"""Repeated grouped holdouts with fixed model settings."""
from statistics import mean, stdev
from .core import score
from .experiment import split
from .models import Rules, CRF


def repeated_evaluation(records, seeds):
    if len(set(seeds)) != len(seeds) or len(seeds) < 2:
        raise ValueError("Provide at least two distinct seeds")
    runs = []
    for seed in seeds:
        parts = split(records, seed)
        test = parts["test"]
        texts = [r["text"] for r in test]
        run = {"seed": seed, "test_records": len(test), "models": {}}
        for cls in (Rules, CRF):
            pred = cls().fit(parts["train"]).predict(texts)
            run["models"][cls.__name__] = score(test, pred)["micro"]
        runs.append(run)
    summary = {}
    for model in ("Rules", "CRF"):
        values = [r["models"][model]["f1"] for r in runs]
        summary[model] = {"mean_f1": round(mean(values), 4),
                          "sample_sd_f1": round(stdev(values), 4),
                          "min_f1": min(values), "max_f1": max(values)}
    return {"runs": runs, "summary": summary,
            "note": "Overlapping grouped holdouts are dependent. Standard deviation is descriptive, not a confidence interval."}
