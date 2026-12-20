"""Export a paper-ready supplement from verified aggregate metrics."""
from pathlib import Path
import pandas as pd

here=Path(__file__).parent
r=here/'results'
m=pd.read_csv(r/'metrics.csv').set_index(['interval','method'])
c=pd.read_csv(r/'calibration_fold_audit.csv')
s=m.loc['signed']
e=m.loc['expansion_only']
assert list(s.index[(s-e).abs().max(axis=1)>1e-9])==['GP']
assert len(c.query("scheme=='signed' and log_quantile<0"))==1
lines=[r"""\subsection{Matched point forecasts and calibration sensitivity}
\label{sec:fair-baselines}

All comparators use the same five patient folds and the same three-fit,
one-calibration, one-test rotation as the main analysis. Persistence
forecasts the second-scan volume. Damped log-linear extrapolation
forecasts third-scan log-volume as $y_1+\gamma(y_1-y_0)$, with $\gamma$
selected from $0,0.05,\ldots,1$ by pooled squared log error on the
fitting subset's grouped validation folds. The chosen value was 0.05
in four folds and 0.10 in one fold. The population-informed Gompertz
baseline estimates the two log-normal kinetic prior centers by
patient-weighted penalized marginal likelihood on the fitting
trajectories. Conditional on the first measurement, this fit integrates
the initial log-volume analytically and the kinetic parameters by
Gaussian quadrature. The penalty is half the sum of the squared
deviations from the fixed log-prior centers. The log-prior standard
deviations remain 0.5 and the log observation standard deviation
remains 0.2. Calibration and test trajectories use only their first
two scans to obtain the corresponding posterior forecasts.

In this comparison, we exponentiate each model's log point forecast for
volume-space MAE. The fixed-prior Gompertz MAE therefore differs from the
primary table's separate posterior mean volume estimate. Calibration
uses identical held-out patient folds and nominal 95\% coverage.
For point-only methods, the uncalibrated interval starts at the point
forecast and expands by the calibration quantile of absolute log
errors. Table~\ref{tab:fair-baselines} reports the expansion-only
rule with the same log-scale calibration scores for all models.

\begin{center}
\begin{minipage}{.98\linewidth}
\centering
\captionof{table}{Seven-method comparison on the same 300 held-out trajectories. MAE, mean interval width, and mean interval score are in cm$^3$.}
\label{tab:fair-baselines}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Method & Log RMSE & MAE & Coverage & Width & Score \\
\midrule"""]
names=['Persistence','Damped log-linear','Direct CT regression','Gompertz',
       'Population-prior Gompertz','GP','Gompertz + residual']
for name in names:
    a=e.loc[name]
    lines.append(f"{name} & {a.log_rmse:.3f} & {a.volume_mae_cm3:.3f} & {100*a.coverage:.1f}\\% & {a.mean_width_cm3:.2f} & {a.interval_score_cm3:.2f} "+r"\\")
lines.append(r"""\bottomrule
\end{tabular}
\end{minipage}
\end{center}

The residual correction had the lowest observed log RMSE, and
Persistence and damped log-linear extrapolation had lower observed
volume MAE. The nominal paired patient-bootstrap intervals for the
log RMSE and MAE differences against those two simple baselines
included zero. The population-informed prior alone reduced observed
point errors relative to the fixed-prior reference. These comparisons
use the same retrospective cohort as the primary evaluation and
are exploratory.

For calibration sensitivity, we use the signed nonconformity score
$\max(L_i-y_i,y_i-U_i)$ on the log scale and allow a negative
quantile to shrink both ends of an interval. The same rule and
calibration folds apply to every method. No resulting interval
required projection onto its midpoint. Only one GP fold had a
negative quantile. With the signed rule, GP coverage, mean width,
and interval score were 94.7\%, 7.90 cm$^3$, and 10.05 cm$^3$,
respectively. All other methods' intervals and all point predictions
were unchanged. The observed interval score remained lower for
Gompertz + residual than for GP, with a paired difference of
$-0.298$ cm$^3$ (nominal patient-bootstrap 95\% CI $-0.725$ to
$0.094$).""")
(here/'bspc_fair_baselines.tex').write_text('\n'.join(lines)+'\n')
