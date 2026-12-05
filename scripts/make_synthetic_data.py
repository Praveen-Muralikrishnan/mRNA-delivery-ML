"""Regenerate fictional fixtures into a new directory, never experimental data."""
import argparse
import csv
from pathlib import Path
import random


def generate(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    rng = random.Random(42)
    for a in range(6):
        for c, corona in enumerate(["Short", "Medium"]):
            for ratio in [5, 10]:
                for _ in range(2):
                    transfection = 0.12 + 0.045*a + 0.03*c + 0.006*ratio + rng.uniform(-0.01, 0.01)
                    viability = 0.95 - 0.025*a - 0.004*ratio + rng.uniform(-0.01, 0.01)
                    rows.append({"row_id": f"synthetic:{len(rows)}", "corona": corona,
                                 "amine": f"demo_{a}", "payload_ug": 0.5, "np_ratio": ratio,
                                 "clogp": -2+0.4*a, "molecular_volume": 60+10*a, "pka": 7+0.2*a,
                                 "micelle_size": 70+5*a, "micelleplex_size": 180+10*a+3*ratio,
                                 "binding_strength": 0.3+0.07*a, "transfection": transfection,
                                 "viability": viability})
    candidates = []
    for a in range(6):
        row = dict(rows[a*8])
        for key in ["row_id", "transfection", "viability"]:
            row.pop(key)
        row.update(candidate_id=f"candidate_{a}", np_ratio=15)
        candidates.append(row)
    tasks = []
    for row in rows:
        for task, response in [("task_a", row["transfection"]),
                               ("task_b", 3+2*row["transfection"]+0.1*row["viability"])]:
            item = dict(row)
            item.update(row_id=row["row_id"]+":"+task, task=task, response=response)
            tasks.append(item)
    for name, records in [("formulations", rows), ("candidates", candidates), ("tasks", tasks)]:
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    generate(parser.parse_args().output)
