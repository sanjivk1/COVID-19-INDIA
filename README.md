# Fitting India

This is a python package to fit and forecast the COVID-19 infection dynamics based on the paper.
It is a multi-threaded program where the number of threads can be specified.
We recommend running it using multi-core machine. The model fitting currently available was done using
a 96 core machine.

## Fitting

Fitting is done by the python package scipy.optimize with randomized initial parameters and their ranges with
multiprocessing.

## Forecast

The forecast uses the best parameters acquired by the fitting, with assumptions on lockdown, reopening, and vaccination.

## How to use

Run fit_all_split() in main() of Fitting_India_split.py to fit the model for every state in India.
It is very computation heavy and takes a very long time to finish.

Please first read the comments in the code first.

Run compareVacRatesExtended() in main() of Fitting_India_split.py to get the forecast based on the model fitting for every state
in India.

More details on different parameters can be found in the code.