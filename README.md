# Adaptive ECG noise cancellation

EEP55C36 Computational Methods and Algorithms · Clinto Jose

This project implements the causal least-mean-squares (LMS) reference-noise canceller motivated by [Thakor and Zhu (1991)](https://doi.org/10.1109/10.83591). The comparison uses normalized LMS (NLMS), following [Sayed (2008), Chapter 25](https://www.ee.iitm.ac.in/giri/pdfs/EE6110-2021/book3--Ali%20Sayed.pdf). All signals are synthetic. Arrhythmia detection and clinical validation are outside the project scope.

| Component | Location |
|---|---|
| LMS and NLMS | [src/baseline.py](src/baseline.py), [src/modified.py](src/modified.py) |
| Synthetic recordings | [src/data.py](src/data.py) |
| Case-level results and intervals | [cases.csv](results/final/cases.csv), [summary.csv](results/final/summary.csv) |
| Figures | [Comparison](results/final/comparison.png), [gain change](results/final/example.png), [ECG leakage](results/final/stress.png) |
| Report and interview | [PDF](report/ecg_report.pdf), [source](report/build_report.py), [interview notes](docs/interview.md) |

## Reproduce

Tested on Linux x86-64 with CPython 3.12.14, NumPy 2.3.5, Matplotlib 3.10.8 and ReportLab 4.4.9. Use Python 3.12 and run from the repository root. CPU only. No input downloads or credentials are needed after installing dependencies.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiments.py --config configs/smoke.json
python run_experiments.py --config configs/final.json --output results/reproduced
python report/build_report.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The smoke run takes about 3 seconds and writes to `results/smoke/`. The full run took about 11 seconds on an AMD EPYC 9V74 and writes to `results/reproduced/` with the command above. The full config defaults to `results/final/` when the output override is omitted. The report builder reads the submitted evidence in `results/final/`. The smoke run uses two test recordings per condition for a quick check. Use the full run for scientific results.

Each run saves validation scores, per-case metrics, paired summary, representative sample traces and execution metadata. Figures are drawn from those saved CSV files. Compare reproduced quality metrics with absolute tolerance 1e-6 for the tuned methods; very large ablation values may require relative tolerance. Timing depends on machine load and PNG rendering can differ across systems.

## Model and experiment

At sample n, the measured signal d is the clean ECG s plus interference v. The tap vector x contains the current and seven previous reference samples. Missing history is zero. With weights initially zero, the interference estimate is wᵀx and the cleaned output is e = d − wᵀx. LMS takes an instantaneous gradient step on half the squared residual. NLMS divides this update by ε + xᵀx. Under zero cross-correlation between s and both x and v, the expected residual energy is the clean-signal energy plus the remaining interference energy. Contaminating the reference with ECG breaks that argument.

Each 12-second recording has 3,000 samples at 250 Hz. Clean ECG-like beats sum five Gaussian pulses with shared per-beat amplitude uniform on [0.85, 1.15] and interbeat interval uniform on [0.72, 0.98] s. The interference source mixes a 50 Hz sinusoid with uniform phase and Gaussian noise of standard deviation 0.45 reference units. The source passes through the causal FIR [0.5, −0.25, 0.18] in the primary channel. Independent Gaussian noise with 0.035 mV standard deviation remains uncancellable. At 6 s the source gain stays constant, doubles or quadruples. The stress case keeps gain steady and adds twice the clean waveform to the reference. The gain change increases both reference energy and primary-channel interference.

Seed 42 checks the generator. Validation uses seeds 100–107 across the three clean-reference conditions and gives both methods six candidate steps. LMS candidates divide the relative grid by nominal reference energy 8 × (0.5 + 0.45²) = 5.62. NLMS uses the relative grid directly. Selection maximizes mean validation SNR gain over whole recordings. Final seeds are 1000–1023, 1100–1123, 1200–1223 and 1300–1323, respectively. Both filters see the same observed signals per test seed and adapt through the last sample. Clean truth is used for validation selection and test scoring. The ablation replaces the NLMS denominator with ε + 5.62 and keeps its selected numerator step. Epsilon is fixed at 0.01 squared reference units.

Primary metric is whole-recording SNR gain in dB, 10 log₁₀(sum((d−s)²)/sum((e−s)²)), where larger is better. RMSE and output SNR measure absolute residual quality. First-second and final-two-second SNR gains show transient and late response. The clean projection eᵀs/sᵀs measures how much of the clean waveform projects onto the output. It is a synthetic diagnostic, with unity ideal. Confidence intervals resample whole paired recordings 10,000 times and use the 2.5th and 97.5th percentiles. Timings include validation of filter input, tap-window preparation and filtering, with one warm-up and three timed trials per case. The summary reports the median of case medians. Both filters cost O(NM) arithmetic and O(N+M) stored samples over this batch API. NLMS adds a dot product and division each sample.

Under leakage, a positive aggregate SNR gain coexisted with substantial morphology loss. Under 4× gain, the fixed-energy ablation produced enormous finite errors, a practical divergence. The tuned LMS avoided this with a smaller step. The NLMS validation optimum was at the upper grid boundary, so its result is conditional on the declared grid. Stronger generalization requires experiments with different reference noise, paths and gain dynamics. These synthetic results carry no clinical safety implications.

## Attribution and release

Thakor and Zhu, *IEEE Transactions on Biomedical Engineering*, 38(8), 785–794 (1991), DOI 10.1109/10.83591. The indexed abstract and supplied mathematical guide established the reproduction scope. Full paper text was unavailable during preparation. Sayed, *Adaptive Filters*, Wiley (2008), Chapter 25, Eq. 25.1, is the source for the regularized NLMS update.
# AI assistance declaration

OpenAI ChatGPT (Codex) generated the initial Python implementation of LMS and NLMS, the synthetic signal generator, the automated checks, and the experiment runner. Codex also ran the initial experiments, generated the tables and figures, and drafted the README, technical report, presentation, and speaking notes. The project brief and mathematical guide supplied by Clinto Jose set the scope for this work.

## Release

Codex generated the implementation, checks, experiments, figures and documentation in this repository. The student should verify and understand the work and ensure the submitted declaration reflects their own contributions and course rules. The prepared release uses the local `v1.0-submission` tag. Run `git rev-parse v1.0-submission^{commit}` for the full release hash. The PDF identifies the underlying experiment evidence commit. The hosted repository URL and teaching-team access depend on the GitHub destination.
