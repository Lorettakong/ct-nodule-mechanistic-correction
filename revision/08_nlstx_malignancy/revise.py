from pathlib import Path
import csv
p=Path('work/p1-sync/main.tex')
s=Path('work/p1-upload/main.tex').read_text()
s=s.replace('These retrospective results describe forecasting accuracy and marginal coverage.', 'In 319 NLSTx patients, the correction lowered mean absolute diameter error overall (1.643 to 1.445 mm) but increased it among 74 malignant cases (3.061 to 3.264 mm).')
s=s.replace('Malignant-subgroup comparisons appear','Pathology-subgroup comparisons appear')
a=s.index('The point-error ordering persisted')
s=s[:a]+r'''In fixed out-of-fold predictions from the 319-patient analysis, mean absolute diameter error decreased from 1.215 to 0.896 mm in the 245 selected benign cases. The paired change (correction minus Gompertz) was $-0.198$ mm overall (95\% CI $-0.274$ to $-0.117$), $-0.319$ mm in selected benign cases ($-0.393$ to $-0.247$), and $+0.202$ mm in malignant cases ($-0.001$ to $+0.430$). The overall change is the count-weighted mean of the two subgroup changes. In the restricted-cohort fit, the change among 24 malignant cases was $+0.327$ mm ($-0.262$ to $+0.913$). For each contrast we resampled patients with replacement 5,000 times, retaining paired errors and taking percentile limits. The intervals condition on the fitted predictions and exclude training variability. '''+s[a:]
s=s.replace(r'\subsection{Limitations}',r'''The selected benign cases accounted for 245 of 319 NLSTx patients and drove the aggregate MAE reduction. Both malignant-subgroup point estimates favored uncorrected Gompertz; the intervals include zero and also allow deterioration. Shrinkage toward patterns learned from the dominant case mix is one possible explanation, but the data do not identify the mechanism.

\subsection{Limitations}''')
s=s.replace('A spatial match to a tumor mask supplies imaging evidence only.', 'A spatial match to a tumor mask supplies imaging evidence only. In NLSTx, changes in the abnormality identifier limit confidence in lesion continuity, while the stable-identifier malignant subset is small. The selected benign/malignant mix does not estimate screening prevalence.')
p.write_text(s)
p=Path('work/p1-sync/bspc_revision_appendix.tex')
s=Path('work/p1-upload/bspc_revision_appendix.tex').read_text().replace('in the malignant subgroup.', 'by pathology subgroup.')
data=list(csv.DictReader(open('work/nlstx-paired/subgroup_metrics.csv')))
rows=[]
for d in data:
 if d['fit']=='319' and d['group']=='B':
  rows.append('{} & {:.3f} & {:.3f} & {:.1f}\\% & {:.2f} & {:.2f} \\\\'.format(d['method'].replace('Residual','Gompertz + residual'),*map(float,[d['log_RMSE'],d['MAE_mm']]),100*float(d['coverage']),float(d['width_mm']),float(d['interval_score_mm'])))
mark=r'\multicolumn{6}{l}{\textbf{Malignant subgroup (74 patients)}}'
s=s.replace(mark,r'\multicolumn{6}{l}{\textbf{Selected benign subgroup (245 patients)}} \\ ' + '\n'+'\n'.join(rows)+'\n'+r'\midrule'+'\n'+mark)
p.write_text(s)
