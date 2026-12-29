# Gaussian departure profiles for composite multivariate normality

Replication notebooks for the paper by Kisung You. Open any notebook on GitHub to see the code, tables and figures without running it.

| Notebook | Results |
| --- | --- |
| [01_simulations.ipynb](01_simulations.ipynb) | Tables 1–3. Gaussian calibration, power and sensitivity to the choice of degrees and scales. |
| [02_profiles.ipynb](02_profiles.ipynb) | Figures 1–3. Population order curves, a smoothed density and sample profiles. |
| [03_iris.ipynb](03_iris.ipynb) | Figure 4. Joint calibration of the degree energies and order curve for 150 iris observations. |

![Iris profile, degree energies and order curve with pointwise Gaussian reference ranges](figures/iris.png)

The largest raw energy in the pooled iris data occurs at degree eight. After joint calibration, only degree three, which measures skewness, exceeds the 95% threshold.

## Reproduce the results

From the repository root, use Python 3.11 and run

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
~~~

Choose a notebook and run all cells in order. The two figure notebooks regenerate their data and Gaussian references on a CPU. Iris is bundled with scikit-learn.

The simulation notebook defaults to `saved`. It reproduces one row of Table 1 from scratch and rebuilds all three tables from the [saved results](results/). To repeat the 269,994 simulated datasets, set `MODE = "full"` in the first cell and run all cells. This requires a C++17 compiler on macOS or Linux. The new files go to `runs/full/`. Changing `WORKERS` leaves the random streams unchanged.
