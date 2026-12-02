"""Runs the Python code cells of a notebook in one process (skips the pip-install cell).
Used to smoke-test notebooks 02 and 03 on the fake dataset:

    HEATNET_REPO=. HEATNET_DATA=/tmp/heatnet_fake HEATNET_OUT=/tmp/heatnet_out \\
    HEATNET_EPOCHS=2 HEATNET_SAMPLES=64 python tools/run_notebook_code.py notebooks/03_kaggle_stageA_unet.ipynb
"""
import sys

import matplotlib
import nbformat

matplotlib.use("Agg")

nb = nbformat.read(sys.argv[1], as_version=4)
scope = {"__name__": "__main__"}
for i, cell in enumerate(nb.cells):
    if cell.cell_type != "code" or "pip\", \"install" in cell.source:
        continue
    print(f"--- cell {i} ---")
    exec(compile(cell.source, f"cell{i}", "exec"), scope)
print("ALL CELLS OK")
