from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"

TASK1 = RESULTS / "task1"
TASK2 = RESULTS / "task2"
TASK3 = RESULTS / "task3"

for folder in (TASK1, TASK2, TASK3):
    folder.mkdir(parents=True, exist_ok=True)

jobs = [
    ("exercise1A.py", TASK1 / "exercise1A_output.txt"),
    ("exercise1B.py", TASK1 / "exercise1B_output.txt"),
    ("exercise1C.py", TASK1 / "exercise1C_output.txt"),
    ("exercise1D.py", TASK1 / "exercise1D_output.txt"),
    ("task2_beetle.py", TASK2 / "task2_output.txt"),
    ("task3_nlp.py", TASK3 / "task3_output.txt"),
]

summary_lines = []
all_passed = True

print("=" * 64)
print("7042SCN RESIT - RUN ALL")
print("=" * 64)

for script_name, output_path in jobs:
    print(f"\nRunning {script_name} ...")

    process = subprocess.run(
        [sys.executable, str(BASE / script_name)],
        cwd=str(BASE),
        capture_output=True,
        text=True
    )

    output_text = process.stdout
    if process.stderr:
        if output_text and not output_text.endswith("\n"):
            output_text += "\n"
        output_text += "\n[stderr]\n" + process.stderr

    if not output_text.strip():
        output_text = "Program completed successfully with no printed output.\n"

    output_path.write_text(output_text, encoding="utf-8")

    status = "PASS" if process.returncode == 0 else "FAIL"
    summary_lines.append(f"{script_name}: {status}")
    print(f"{status} - saved to {output_path.relative_to(BASE)}")

    if process.returncode != 0:
        all_passed = False

summary_path = RESULTS / "RUN_SUMMARY.txt"
summary_path.write_text(
    "7042SCN RESIT RUN SUMMARY\n"
    "==========================\n"
    + "\n".join(summary_lines)
    + "\n\nOverall: "
    + ("ALL FILES PASSED\n" if all_passed else "ONE OR MORE FILES FAILED\n"),
    encoding="utf-8"
)

print("\n" + "=" * 64)
print("ALL FILES PASSED" if all_passed else "CHECK FAILED FILES")
print("Results saved automatically in:", RESULTS)
print("=" * 64)
