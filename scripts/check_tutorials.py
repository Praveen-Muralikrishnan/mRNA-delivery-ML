"""Execute tutorial code cells without adding a notebook runtime dependency."""
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
for path in sorted((root / "notebooks").glob("*.ipynb")):
    print(f"Checking {path.name}", flush=True)
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
print("All tutorial code cells passed.")
