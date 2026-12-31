# Empirical inputs

Verified 2026-12-31 against the local source files. Counts exclude the header.

| File | Rows × columns | SHA-256 of committed bytes |
|---|---:|---|
| apiclus2.csv | 126 × 6 | 76b17b6deedbb50c7f0b0ef3fec001c58f6e987acc0315e80b5b13a7668cb78c |
| nhanes.csv | 8,591 × 7 | 336fe11c562020cd9be7008c524b284f5e4fb537457937167164456ab93dfaba |
| ff49.csv.gz | 6,748 × 50 | 4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33 |

## NHANES 2009–2010

Source is the [nhanes extract in R survey](https://search.r-project.org/CRAN/refmans/survey/html/nhanes.html), installed version 4.5, R 4.6.2. Exported without filtering via
`data(nhanes,package="survey"); write.csv(nhanes,"data/nhanes.csv",row.names=FALSE)`.
The analysis uses the supplied HI_CHOL indicator, WTMEC2YR exam weights and SDMVPSU nested in SDMVSTRA. Of the 8,591 records, 745 have missing HI_CHOL. All 31 nested PSUs in the 15 strata have observed responses.

## 49 industry portfolios

Exact source is the staged `/tmp/sota-data/ff49_daily_2000_2026.csv`, SHA-256
`b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` before `gzip -nc`.
The file covers 2000-01-03 through 2026-10-30. See [Kenneth French's series description](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html).
The upstream weighting variant and download date could not be confirmed from the staged CSV.
Each unique date has 49 decimal returns. Stacking all cells gives 330,652 observations with unit weights. Grouping by calendar year and date exercises the estimator under clustering. This is a computational workload, with no claim of probability sampling or independence across trading days.


## California Academic Performance Index, 2000

Source is the [two-stage apiclus2 school sample](https://search.r-project.org/CRAN/refmans/survey/html/api.html) in R survey 4.5.
Exported via `data(api,package="survey"); write.csv(apiclus2[c("dnum","snum","api00","pw","fpc1","fpc2")],"data/apiclus2.csv",row.names=FALSE)`.
Districts and schools are nested sampling units. The two population-size columns supply the finite population corrections. The benchmark uses the supplied pw and api00 fields.

## Runtime reference

The delayed-entry cross-check exports `survival::heart` with `write.csv(heart, path, row.names=FALSE)` into the temporary benchmark directory. The receipt records the installed R survival version and SHA-256 of this 172-row, eight-column reference. It is used only for verification.
