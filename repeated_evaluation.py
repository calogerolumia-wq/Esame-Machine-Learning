"""Tre hold-out prestabiliti per soggetto; ogni modello riparte da zero.

Avvio: python repeated_evaluation.py
I risultati sono salvati in results/full_sequences, accanto a questo script.
"""

from pathlib import Path

import pandas as pd

from config import Settings
from main import main


SEEDS = (42, 43, 44)  # Fissati prima di osservare le prestazioni sul test.


def run_repeated():
    """Esegue tutti gli split e ne riassume la variabilita' descrittiva."""
    output = Path(__file__).resolve().parent / "results" / "full_sequences"
    results = []
    for seed in SEEDS:
        print(f"\nConfronto con seed {seed}", flush=True)
        metrics = main(Settings(seed=seed), output_dir=output / f"seed_{seed}")
        results.append(metrics.assign(seed=seed))

    combined = pd.concat(results, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    details = output / "dettagli"
    details.mkdir(exist_ok=True)
    combined.to_csv(details / "repeated_metrics.csv", index=False)

    aggregate = combined.groupby(["model", "level"])[
        ["accuracy", "precision", "recall", "f1"]
    ].agg(["mean", "std"])
    aggregate.columns = [
        f"{metric}_{stat}" for metric, stat in aggregate.columns
    ]
    aggregate.to_csv(output / "repeated_summary.csv")

    print("\nMedia e deviazione standard descrittiva sui tre hold-out:")
    print(aggregate.to_string())
    print("Gli split condividono soggetti e non sono indipendenti.")
    print("Non si tratta di k-fold; la deviazione standard non e' un intervallo di confidenza.")
    return combined, aggregate


if __name__ == "__main__":
    run_repeated()
