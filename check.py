"""Format check for the Task 6 submission. Usage: python check.py [STUDENT_ID]"""
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

errors = []
if len(sys.argv) > 1:
    variant = int(sys.argv[1]) % 4
    Path(".variant").write_text(str(variant))
elif Path(".variant").exists():
    variant = int(Path(".variant").read_text())
else:
    sys.exit("Run once with your student ID: python check.py 12345")
data = Path(f"data/variant_{variant}")


def check(name, columns, source=None, key=None, rows=None):
    if not Path(name).exists():
        print(f"MISSING  {name}")
        return None
    df = pd.read_csv(name)
    before = len(errors)
    if list(df.columns) != columns:
        errors.append(f"{name}: columns {list(df.columns)}, expected {columns}")
    else:
        ids = pd.read_csv(data / source)[key]
        if df.isna().any().any():
            errors.append(f"{name}: empty values")
        if df[key].duplicated().any():
            errors.append(f"{name}: duplicate ids")
        if not set(df[key]) <= set(ids):
            errors.append(f"{name}: ids not from variant {variant}")
        if len(df) != (rows or len(ids)):
            errors.append(f"{name}: {len(df)} rows, expected {rows or len(ids)}")
    if len(errors) == before:
        print(f"OK       {name}")
        return df
    return None


a = check("churn_scores.csv", ["customer_id", "score"], "churn_test.csv", "customer_id")
if a is not None and not pd.api.types.is_numeric_dtype(a.score):
    errors.append("churn_scores.csv: score is not numeric")
b = check("segments.csv", ["customer_id", "segment"], "usage.csv", "customer_id")
if b is not None and not 2 <= b.segment.nunique() <= 8:
    errors.append("segments.csv: need 2 to 8 groups")
check("unusual.csv", ["customer_id"], "usage.csv", "customer_id", rows=40)
c = check("topics.csv", ["message_id", "topic"], "messages_test.csv", "message_id")
if c is not None and not set(c.topic) <= {"billing", "network", "device", "account"}:
    errors.append("topics.csv: unknown topic")

report = Path("REPORT.md").read_text(encoding="utf-8")
if not re.search(r"Student ID:\s*\d+", report):
    errors.append("REPORT.md: student ID is empty")
for part in re.split(r"^## ", report, flags=re.M)[1:]:
    title, *body = part.strip().splitlines()
    n = sum(1 for line in body if line.strip())
    print(f"REPORT   {title}: {n} lines")
    if n > 8:
        errors.append(f"REPORT.md: '{title}' has more than 8 lines")

tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout
if re.search(r"(^|/)\.?venv/", tracked, flags=re.M):
    errors.append("virtual environment is committed")

print("\n".join("ERROR    " + e for e in errors) or "No format errors in the files found.")
sys.exit(1 if errors else 0)
