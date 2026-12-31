clear all
if c(SE)!=1 | c(MP)!=0 exit 198
set more off
import delimited using input.csv, clear asdouble
svyset psu [pweight=w], strata(h)
timer clear
timer on 1
quietly svy: mean y
timer off 1
scalar point = _b[y]
scalar stderr = _se[y]
timer list 1
file open receipt using stata.txt, write replace
file write receipt %24.17g (r(t1)*1000) " " %24.17g (point) " " %24.17g (stderr) _n
file write receipt "StataNow `c(stata_version)' SE `c(born_date)'" _n
file close receipt
