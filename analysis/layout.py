from pathlib import Path

project = Path(__file__).resolve().parents[1]
root = project / "results" / "replication"
reference = project / "results" / "reference"
report = project / "report"
figures = report / "figures"
