# Fitting India

This is a python package to fit and forecast the COVID-19 infection dynamics.

## Fitting

Fitting is done by the python package scipy.optimize with randomized initial parameters and their ranges with
multi-processing.

## Forecast

The forecast uses the best parameters acquired by the fitting, with assumptions on lockdown, reopening, and vaccination.

## How to use

Run fit_all_split() in Fitting_India_split2.py to fit the model for every state in India.

Run compareVacRatesExtended() in Fitting_India_split2.py to get the forecast based on the model fitting for every state
in India.

More details can be found in the code.