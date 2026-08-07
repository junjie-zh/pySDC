# Reproducibility scripts — SDC with IE for power systems

Code to reproduce results in paper *"Large Step Accurate Simulation
Method for Power Systems Using Spectral Deferred Correction"* 

## Quick start

```bash
python run_all.py --dry-run     # print the full plan (18 steps), run nothing
python run_all.py --skip-slow   # WSCC-09 only: MATLAB + Python data, then figures (minutes)
python run_all.py               # everything, incl. the slow German MATLAB/Python steps (hours)
```

`run_all.py` is the master runner: it regenerates every data file both test
cases need (MATLAB references/sweeps, then the Python IE/SDC-IE/EDIRK4 job
lists), then builds all 4 figures and the execution-time/error tables. Every
step it calls is skip-if-exists in the underlying script, so it's safe to
re-run or resume. See its own `--help` / docstring for phase-by-phase control
(`--only <phase>`, `--phases ...`).

```
.
├── run_all.py                    # master runner (see Quick start)
├── wscc09_loadstep.py            # WSCC-09 single case runner   
├── scigrid_loadstep.py           # German SciGrid-DE single case runner 
├── run_wscc09_ntol.py            # driver: full WSCC-09 job list  -> data/
├── run_wscc09_severity.py        # driver: WSCC-09 severity sweep (Fig. 4b) -> data/
├── run_scigrid_ntol.py           # driver: full German job list   -> data/
├── fig1_acc_stab.py              # Fig. 1 (self-contained, Dahlquist)
├── plot_combined_v1_ntol_2x3.py  # Fig. 2(a)
├── plot_wp_ntol.py               # Fig. 3
├── plot_wp_clean.py              # shared metrics/filtering/reference loader (imported by plot_wp_ntol.py)
├── plot_disturbance_postevent.py # Fig. 4
├── summarize.py                  # error/work/wall-time tables -> summary_*.{md,csv}
├── data/{wscc09_loadstep,scigrid_loadstep}/   # .npz produced by the run_* drivers
├── figs/                                      # .pdf + .png written by the plot_*/fig_*
└── matlab/                       # ode15s / ode45 references and sweeps
    ├── DAEs.m  IEEE9Bus.m  run_solver_sweep.m  ...
    └── implicit/                 # full-implicit (singular mass matrix) ode15s
```

## Which script makes which paper figure

| paper figure | script | output |
|---|---|---|
| Fig. 1 — order of accuracy + stability regions | `fig1_acc_stab.py` | `figs/fig1_acc_stab.{pdf,svg,png}` |
| Fig. 2(a) — Bus-1 voltage, 2×3 (system × method) | `plot_combined_v1_ntol_2x3.py` | `figs/wscc09_loadstep/combined_v1_ntol_2x3.{pdf,png}` |
| Fig. 3 — work-precision (WSCC \| German) | `plot_wp_ntol.py` | `figs/wscc09_loadstep/wp_combined_mre_lhs.{pdf,png}` |
| Fig. 4 — disturbance adaptation | `plot_disturbance_postevent.py` | `figs/wscc09_loadstep/disturbance_postevent.{pdf,png}` |
| execution-time numbers quoted in the text | `summarize.py`, `matlab/run_walltime_bench.m`, `matlab/bench_ode15s_scigrid_matched.m` | `summary_{wscc,scigrid}.{md,csv}`, console |

`summarize.py`'s table also carries one row per RelTol MATLAB's `ode15s` was
run at (`ode15s (RelTol=...)`, including the `1e-9` reference itself, at zero
error to itself), reading `wall`/`nfev`/`t`/`V1` straight out of
`matlab/implicit/data/implicit_rt1e-0?.mat` (WSCC) and
`matlab/implicit/data/scigrid_{rt1e-09,m_0.001,m_0.0001}.mat` (German) — so the
same table has both the Python solvers' and `ode15s`'s wall time side by side.
As with the execution-time paragraph, this crosses environments (compiled
MATLAB vs. the Python prototype), so read it as an indicative reference, not a
same-implementation comparison.

`plot_wp_ntol.py` writes the full matrix `wp_{wscc,scigrid,combined}_{rmse,mre}_{lhs,wall}`;
the paper uses `wp_combined_mre_lhs`. 

## Python side

- Any Python 3 with `numpy`, `scipy`, `matplotlib`, `scienceplots`.
- `pySDC` must be importable. Installed in development mode; if
  yours is not, add the checkout root (the directory containing `pySDC/`) to
  `PYTHONPATH`.
- MATLAB reference data is not bundled. The Python scripts look for it under
  `matlab/implicit/data/` (the ode15s `.mat` references) and `matlab/data/` (the
  sweep `.mat` and severity `.csv`). Generate it with the MATLAB scripts below,
  or point elsewhere:
  ```bash
  export SDC_MATLAB_ROOT=/path/to/matlab          # solver_sweep_*.mat, *.csv under $SDC_MATLAB_ROOT/data
  export SDC_MATLAB_DATA=/path/to/implicit/data   # implicit_rt1e-09.mat, scigrid_rt1e-09.mat, ...
  ```

`run_all.py` (see Quick start, above) runs all of this in the right order;
the commands below are the same steps run by hand:

```bash
python run_wscc09_ntol.py        # WSCC-09  (IE, SDC-IE M3/M2, EDIRK4)
python run_wscc09_severity.py    # WSCC-09  severity sweep (Fig. 4 panel b)
python run_scigrid_ntol.py       # German   (slow: SDC-IE M3 @ 1 ms ~19 min)
python fig1_acc_stab.py
python plot_combined_v1_ntol_2x3.py
python plot_wp_ntol.py
python plot_disturbance_postevent.py
python summarize.py --system both --window 4 9
```

All three drivers are skip-if-exists, so they are safe to re-run and to
resume; the German driver orders its jobs cheap-first and keeps going if one
baseline point fails (EDIRK4's stage Jacobian is exactly singular at
Δt = 50/75 ms on that system, so those points are omitted). `fig1_acc_stab.py`
is self-contained — it needs only pySDC, no case data and no MATLAB files.

Panel (b) of the disturbance figure reads the load-step severity sweep
(`SDC_*sevls_q*.npz`). `run_wscc09_severity.py` generates this locally (fast —
the WSCC-09 system is only 57 states); the plot script also still falls back
to the sibling `../data/wscc09_loadstep/` if the local copy is ever missing
(sweeps per step are independent of `newton_tol`, so an older sweep there is
still valid), but that fallback is no longer load-bearing for a self-contained
checkout of just this folder.

## MATLAB side

Stock MATLAB solver API only (no solver modification). Scripts use paths relative
to their own location, so they run in place once the input data is present.

| script | produces |
|---|---|
| `implicit/run_implicit_loadstep.m` | WSCC-09 ode15s references (`implicit_rt*.mat`); `run_all.py` calls it as `run_implicit_loadstep(1e-9)` for the base-case 1e-9 reference |
| `implicit/run_implicit_scigrid.m` | German ode15s references (`scigrid_rt*.mat`) |
| `implicit/sweep_tol.m` | ode15s tolerance sweep (`implicit_rt1e-0{3..7}.mat`) |
| `run_solver_sweep.m` | WSCC-09 ode15s + ode45 (semi-explicit) sweep (`solver_sweep_*_rt*.mat`) |
| `run_loadstep_severity.m`, `run_ode45_postevent.m` | disturbance-figure inputs (`loadstep_severity.csv`, `ode45_postevent.csv`) |
| `implicit/run_severity_matlab.m` | Q-ramp severity table (`severity_ode15s.csv`, `tab:solver_comparison`) |
| `run_walltime_bench.m`, `run_bench2.m` (+ warm-up cross-check) | full-implicit ode15s wall-clock table for the execution-time paragraph |
| `bench_ode15s_scigrid_matched.m` | German ode15s at matched accuracy (rmse over [4,9] s vs the 1e-9 reference) + wall time |

Note: delete `matlab/data` and `matlab/implicit/data` if you want fresh results. Otherwise the scripts will reuse them and skip running actual simulations.