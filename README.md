# Task 6 — Endterm Practical Task

Starter files for **Task 6** (graded, 50 points, written in class on Friday 4 December 2026) of
*Machine Learning (Python)*, MOP 3231, Narxoz University.

The task text, what to submit and the grading table are in the **Task 6** assignment in Canvas. This repository holds only
the files you start from.

## What is here

| File | What it is |
|---|---|
| `data/variant_0` … `data/variant_3` | Four versions of the data. Use only yours: your student ID modulo 4 |
| `REPORT.md` | The report template |
| `requirements.txt` | Library versions the task is checked against. You may add libraries |
| `.gitignore` | Keeps your virtual environment and notebook checkpoints out of git |

Each variant folder holds `churn_train.csv`, `churn_test.csv` (Part A), `usage.csv` (Part B), `messages_train.csv` and
`messages_test.csv` (Part C).

## Setup

You need Python 3.11, 3.12, 3.13 or 3.14.

```bash
cd lastname_ML_task_6
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then make your own repository (you do not push to this one):

```bash
git init
git add . && git commit -m "Starter files"
```

All data in this task is synthetic: it was generated for the exam and describes no real customer or company.
