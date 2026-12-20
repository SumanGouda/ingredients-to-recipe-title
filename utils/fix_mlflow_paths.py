"""Point a copied-down mlflow.db at the local mlruns folder instead of the Colab one."""
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB = PROJECT_ROOT / "mlflow.db"
OLD = "file:///content/ingredients-to-recipe-title/mlruns"   # where Colab wrote the artifacts
NEW = (PROJECT_ROOT / "mlruns").as_uri()

if not DB.exists():
    raise SystemExit(f"{DB} not found. Copy mlflow.db from Drive into the project root first.")

con = sqlite3.connect(DB)
n_exp = con.execute(
    "UPDATE experiments SET artifact_location = replace(artifact_location, ?, ?)", (OLD, NEW)
).rowcount
n_runs = con.execute(
    "UPDATE runs SET artifact_uri = replace(artifact_uri, ?, ?)", (OLD, NEW)
).rowcount
con.commit()
con.close()
print(f"Updated {n_exp} experiment(s) and {n_runs} run(s) to {NEW}")
