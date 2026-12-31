# Data quality log
| Issue | Count | Action |
|---|---|---|
| Duplicate rows | 66 | Removed |
| Text-formatted income | 766 | Parsed to numbers, no currency conversion |
| Negative income | 28 | Set missing, imputed |
| Income exactly 3000 | 180 | Kept and flagged |
| Date formats | 5 | Parsed one by one, 0 failures |
| Impossible age | 27 | Set missing, imputed |
| Impossible credit score | 8 | Set missing, imputed |
| Interest rate <=0 or >40 (our assumption) | 54 | Set missing, imputed |
| Marital status typos | 364 | Mapped |
| Casing and spaces (employment, region) | many | Trimmed and title-cased |
| Missing values | about 4-8% in 7 columns | Median (training rows) or mode |
