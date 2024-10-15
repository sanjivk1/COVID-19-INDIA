import traceback
import numpy as np
import pandas as pd
import time
import math
import concurrent.futures
import multiprocessing
from scipy.optimize import minimize
import matplotlib
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import sys
from sklearn.metrics import r2_score, mean_squared_error
from SIRfunctions import SEIARG, SEIARG_fixed, weighted_deviation, weighted_relative_deviation, computeBeta_combined
import datetime
from numpy.random import uniform as uni
import os
import warnings
from matplotlib.dates import DateFormatter
import matplotlib.dates as mdates

np.set_printoptions(threshold=sys.maxsize)

# common ratio in the geometric weighting
Geo = 0.98

# number of processes in multiprocessing
num_threads = 20

# initial number of infection to start the simulation
I_0 = 5
# initial number of Omicron variant
Om_Intital = 50

# ranges of each parameter for the optimizer
beta_range = (0.1, 25)  # --changes from 50 to 25
alpha_range = (0.1, 0.9)

# gammaE_range = (0.15, 0.55)
# gamma_range = (0.04, 0.2)
# gamma2_range = (0.04, 0.2)
# gamma3_range = (0.04, 0.2)

gammaE_range = (0.15, 0.4)
gamma_range = (0.08, 0.4)
gamma2_range = (0.08, 0.4)
gamma3_range = (0.08, 0.4)

a1_range = (0.01, 0.5)
a2_range = (0.001, 0.2)
a3_range = (0.01, 0.2)
eta_range = (0.001, 0.95)
c1_fixed = (0.9, 0.9)
c1_range = (0.8, 1)
h1_range = (1 / 30, 1 / 14)
Hiding_init1_range = (0, 10)
h2_range = (1 / 75, 1 / 7)
Hiding_init2_range = (0, 10)
k_range = (0.1, 2)
k2_range = (0.1, 2)
E_initial_range = (0, 1)
I_initial_range = (0, 1)

# starting date of the data used for fitting
start_date = '2021-02-01'

# government announced reopen dates
reopen_date1 = '2021-03-15'
reopen_date2 = '2021-06-10'

# ending date of the fitting
fitting_enddate = '2021-12-15'

# ending date of the initial fitting
init_enddate = '2021-04-28'

# the new reopening date in the forecast. this should not be earlier than the fitting ending date
reopen_date3 = '2021-12-16'

# starting date of the Omicron variant
Om_start_date = '2021-12-15'

# starting date and speed of the 1st vaccination period
vac_date1 = '2021-02-01'
daily_vspeed1 = 0.0015

# starting date and speed of the 2nd vaccination period
vac_date2 = '2021-06-15'
daily_vspeed2 = 0.00225

# if there is a 3rd vaccination period
vac3_On = True

# starting date and speed of the 3rd vaccination period
vac_date3 = '2021-08-16'
daily_vspeed3 = 0.0036

# boosted vaccination speed in the forecast
daily_vspeed4 = 0.004

# time for the 1st shot to take effect, and its efficacy
v_period1 = 14
v_eff1 = 0.65

# time for the vaccine to fully take effect, and its efficacy. this includes the wait between the 2 shots.
v_period2 = 7 * 12
v_eff2 = 0.8

# time for the vaccine to wear off, and its efficacy
v_period3 = 120
v_eff3 = 0.4

# Lockdown parameter: 3 values used  0.15, 0.2 and 0.25  and 0 for no lockdown
HIDING_FRACTION = 0

# vaccine efficacy on Omicron
VAC_EFF_OM = 0.5  # Two values to be used 0.5 and 0.75

# average of the reported antibody ratio during the initial phase (ICMR survey reported 22% (urban areas-January) in
# first wave
# and 69% in July 2021 (second phase). Interpolated and averaged over fitting period in June (Feb-June: range of
# 20-60%).
# Confirmed in following article: Nuzrath Jahan, Adarsha Brahma, Muthusamy Santhosh Kumar, Bhavani Shankara
# Bagepally, Manickam Ponnaiah, Tarun Bhatnagar, Manoj V Murhekar,
# Seroprevalence of IgG antibodies against SARS-CoV-2 in India, March 2020 to August 2021: a systematic review and
# meta-analysis,
# International Journal of Infectious Diseases, Volume 116, 2022, Pages 59-67, ISSN 1201-9712,
# https://doi.org/10.1016/j.ijid.2021.12.353.
ANTIBODY_RATIO = 0.40

# Multiplier on beta for Omicron variant-obtained from fitting the two different variants in South Africa
beta_om_fac = 1.7

# state list in abbreviations
states = ['kl', 'dl', 'tg', 'rj', 'hr', 'jk', 'ka', 'la', 'mh', 'pb', 'tn', 'up', 'ap', 'ut', 'or', 'wb', 'py', 'ch',
          'ct', 'gj', 'hp', 'mp', 'br', 'mn', 'mz', 'ga', 'an', 'as', 'jh', 'ar', 'tr', 'nl', 'ml', 'sk', 'dn_dd', 'ld']

# full state names
state_dict = {'up': 'Uttar Pradesh',
              'mh': 'Maharastra',
              'br': 'Bihar',
              'wb': 'West Bengal',
              'mp': 'Madhya Pradesh',
              'tn': 'Tamil Nadu',
              'rj': 'Rajesthan',
              'ka': 'Karnataka',
              'gj': 'Gujarat',
              'ap': 'Andhra Pradesh',
              'or': 'Odisha',
              'tg': 'Telangana',
              'kl': 'Kerala',
              'jh': 'Jharkhand',
              'as': 'Assam',
              'pb': 'Punjab',
              'ct': 'Chhattisgarh',
              'hr': 'Haryana',
              'dl': 'Delhi',
              'jk': 'Jammu and Kashmir',
              'ut': 'Uttarakhand',
              'hp': 'Himachal Pradesh',
              'tr': 'Tripura',
              'ml': 'Meghalaya',
              'mn': 'Manipur',
              'nl': 'Nagaland',
              'ga': 'Goa',
              'ar': 'Arunachal Pradesh',
              'py': 'Puducherry',
              'mz': 'Mizoram',
              'ch': 'Chandigarh',
              'sk': 'Sikkim',
              'dn_dd': 'Daman and Diu',
              'an': 'Andaman and Nicobar',
              'ld': 'Ladakh',
              'la': 'Lakshdweep',
              'India': 'India'
              }

# number of days to forecast
size_ext = 150

fig_row = 5
fig_col = 3

# not used in the paper
num_para = 14
start_dev = 0
HIDING_DELAY = 360  # Set it to 360 to remove lockdown. Not used in the paper


def simulate_vac(size, S, E, I, A, IH, IN, D, R, G, H, beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta, c1,
                 n_0, vaccine_speeds, vac_period1, vac_period2, vac_eff1, vac_eff2, releases):
    """
    Simulate the infection
    """
    result = True

    # no dose
    S0 = S.copy()
    E0 = E.copy()
    I0 = I.copy()
    A0 = A.copy()
    IH0 = IH.copy()
    IN0 = IN.copy()
    D0 = D.copy()
    R0 = R.copy()
    G0 = G.copy()
    H0 = H.copy()
    betas = [beta]

    # 1st dose
    S1 = [0]
    E1 = [0]
    I1 = [0]
    A1 = [0]
    IH1 = [0]
    IN1 = [0]
    D1 = [0]
    R1 = [0]
    G1 = [0]
    H1 = [0]

    # 2nd dose (or 2 weeks after 1st dose for it to take effect)
    S2 = [0]
    E2 = [0]
    I2 = [0]
    A2 = [0]
    IH2 = [0]
    IN2 = [0]
    D2 = [0]
    R2 = [0]
    G2 = [0]
    H2 = [0]

    # fully vaccinated
    S3 = [0]
    E3 = [0]
    I3 = [0]
    A3 = [0]
    IH3 = [0]
    IN3 = [0]
    D3 = [0]
    R3 = [0]
    G3 = [0]
    H3 = [0]

    # total initial population under lockdown
    Hiding0 = H0[0] + H1[0] + H2[0] + H3[0]

    # daily simulation
    for i in range(1, size):

        vaccine_speed = vaccine_speeds[i]

        # daily beta
        beta_t = computeBeta_combined(beta, eta, n_0,
                                      S0[-1] + S1[-1] + S2[-1] + S3[-1],
                                      0,
                                      H0[-1] + H1[-1] + H2[-1] + H3[-1],
                                      c1, Hiding0)

        # calculate the daily changes from the infection in every compartment
        dS0 = -beta_t * S0[-1] * (I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0
        dE0 = (beta_t * S0[-1] * (I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0 -
               gammaE * \
               E0[-1])
        dI0 = (1 - alpha) * gammaE * E0[-1] - (gamma + gamma2) * I0[-1]
        dA0 = alpha * gammaE * E0[-1] - gamma3 * A0[-1]
        dIH0 = gamma * I0[-1] - (a1 + a2) * IH0[-1]
        dIN0 = gamma2 * I0[-1] - a3 * IN0[-1]
        dD0 = a2 * IH0[-1]
        dR0 = a1 * IH0[-1] + a3 * IN0[-1] + gamma3 * A0[-1]
        dG0 = (1 - alpha) * gammaE * E0[-1]

        dS1 = -beta_t * S1[-1] * (I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0
        dE1 = (beta_t * S1[-1] * (I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0 -
               gammaE * \
               E1[-1])
        dI1 = (1 - alpha) * gammaE * E1[-1] - (gamma + gamma2) * I1[-1]
        dA1 = alpha * gammaE * E1[-1] - gamma3 * A1[-1]
        dIH1 = gamma * I1[-1] - (a1 + a2) * IH1[-1]
        dIN1 = gamma2 * I1[-1] - a3 * IN1[-1]
        dD1 = a2 * IH1[-1]
        dR1 = a1 * IH1[-1] + a3 * IN1[-1] + gamma3 * A1[-1]
        dG1 = (1 - alpha) * gammaE * E1[-1]

        dS2 = -beta_t * (1 - vac_eff1) * S2[-1] * (
                I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0
        dE2 = beta_t * (1 - vac_eff1) * S2[-1] * (
                I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0 - gammaE * E2[-1]
        dI2 = (1 - alpha) * gammaE * E2[-1] - (gamma + gamma2) * I2[-1]
        dA2 = alpha * gammaE * E2[-1] - gamma3 * A2[-1]
        dIH2 = gamma * I2[-1] - (a1 + a2) * IH2[-1]
        dIN2 = gamma2 * I2[-1] - a3 * IN2[-1]
        dD2 = a2 * IH2[-1]
        dR2 = a1 * IH2[-1] + a3 * IN2[-1] + gamma3 * A2[-1]
        dG2 = (1 - alpha) * gammaE * E2[-1]

        dS3 = -beta_t * (1 - vac_eff2) * S3[-1] * (
                I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0
        dE3 = beta_t * (1 - vac_eff2) * S3[-1] * (
                I0[-1] + I1[-1] + I2[-1] + I3[-1] + A0[-1] + A1[-1] + A2[-1] + A3[-1]) / n_0 - gammaE * E3[-1]
        dI3 = (1 - alpha) * gammaE * E3[-1] - (gamma + gamma2) * I3[-1]
        dA3 = alpha * gammaE * E3[-1] - gamma3 * A3[-1]
        dIH3 = gamma * I3[-1] - (a1 + a2) * IH3[-1]
        dIN3 = gamma2 * I3[-1] - a3 * IN3[-1]
        dD3 = a2 * IH3[-1]
        dR3 = a1 * IH3[-1] + a3 * IN3[-1] + gamma3 * A3[-1]
        dG3 = (1 - alpha) * gammaE * E3[-1]

        # update every compartment of the change from infection
        S0.append(S0[-1] + dS0)
        E0.append(E0[-1] + dE0)
        I0.append(I0[-1] + dI0)
        A0.append(A0[-1] + dA0)
        IH0.append(IH0[-1] + dIH0)
        IN0.append(IN0[-1] + dIN0)
        D0.append(D0[-1] + dD0)
        R0.append(R0[-1] + dR0)
        G0.append(G0[-1] + dG0)

        S1.append(S1[-1] + dS1)
        E1.append(E1[-1] + dE1)
        I1.append(I1[-1] + dI1)
        A1.append(A1[-1] + dA1)
        IH1.append(IH1[-1] + dIH1)
        IN1.append(IN1[-1] + dIN1)
        D1.append(D1[-1] + dD1)
        R1.append(R1[-1] + dR1)
        G1.append(G1[-1] + dG1)

        S2.append(S2[-1] + dS2)
        E2.append(E2[-1] + dE2)
        I2.append(I2[-1] + dI2)
        A2.append(A2[-1] + dA2)
        IH2.append(IH2[-1] + dIH2)
        IN2.append(IN2[-1] + dIN2)
        D2.append(D2[-1] + dD2)
        R2.append(R2[-1] + dR2)
        G2.append(G2[-1] + dG2)

        S3.append(S3[-1] + dS3)
        E3.append(E3[-1] + dE3)
        I3.append(I3[-1] + dI3)
        A3.append(A3[-1] + dA3)
        IH3.append(IH3[-1] + dIH3)
        IN3.append(IN3[-1] + dIN3)
        D3.append(D3[-1] + dD3)
        R3.append(R3[-1] + dR3)
        G3.append(G3[-1] + dG3)

        H0.append(H0[-1])
        H1.append(H1[-1])
        H2.append(H2[-1])
        H3.append(H3[-1])

        betas.append(beta_t)

        # calculate the transitions of vaccinated population
        dS12 = S1[i] / vac_period1
        dS23 = S2[i] / vac_period2
        S1[i] -= dS12
        S2[i] = S2[i] - dS23 + dS12
        S3[i] += dS23

        dH12 = H1[i] / vac_period1
        dH23 = H2[i] / vac_period2
        H1[i] -= dH12
        H2[i] = H2[i] - dH23 + dH12
        H3[i] += dH23

        # release the population from lockdown if required
        total_H = H0[-1] + H1[-1] + H2[-1] + H3[-1]
        if total_H > 0:
            release = min(releases[i], total_H)
            frac0 = H0[-1] / total_H
            frac1 = H1[-1] / total_H
            frac2 = H2[-1] / total_H
            frac3 = H3[-1] / total_H
            S0[-1] += release * frac0
            S1[-1] += release * frac1
            S2[-1] += release * frac2
            S3[-1] += release * frac3
            H0[-1] -= release * frac0
            H1[-1] -= release * frac1
            H2[-1] -= release * frac2
            H3[-1] -= release * frac3

        # new vaccinations
        S1[-1] += S0[-1] * vaccine_speed
        S0[-1] -= S0[-1] * vaccine_speed
        H1[-1] += H0[-1] * vaccine_speed
        H0[-1] -= H0[-1] * vaccine_speed

    # aggregate vaccination groups
    if result:
        S = [S0[i] + S1[i] + S2[i] + S3[i] for i in range(size)]
        E = [E0[i] + E1[i] + E2[i] + E3[i] for i in range(size)]
        I = [I0[i] + I1[i] + I2[i] + I3[i] for i in range(size)]
        A = [A0[i] + A1[i] + A2[i] + A3[i] for i in range(size)]
        IH = [IH0[i] + IH1[i] + IH2[i] + IH3[i] for i in range(size)]
        IN = [IN0[i] + IN1[i] + IN2[i] + IN3[i] for i in range(size)]
        D = [D0[i] + D1[i] + D2[i] + D3[i] for i in range(size)]
        R = [R0[i] + R1[i] + R2[i] + R3[i] for i in range(size)]
        G = [G0[i] + G1[i] + G2[i] + G3[i] for i in range(size)]
        H = [H0[i] + H1[i] + H2[i] + H3[i] for i in range(size)]

    return result, [S, E, I, A, IH, IN, D, R, G, H,
                    S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0,
                    S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
                    S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2,
                    S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
                    betas]


def para_bound_error(paraI, para_range):
    """
    percentage error for both ends 15%
    """
    w_error = 1
    range_lower = para_range[0]
    range_upper = para_range[1]
    para_span = range_upper - range_lower
    para_error = abs(paraI - (range_upper + range_lower) / 2) - para_span * 0.35
    return w_error * para_error / para_span if para_error > 0 else 0


def para_bound_error_inv(paraI, para_range):
    """
    inverse percentage error for both ends 15%
    """
    w_error = 1
    paraI = 1 / paraI
    range_lower = 1 / para_range[1]
    range_upper = 1 / para_range[0]
    para_span = range_upper - range_lower
    para_error = abs(paraI - (range_upper + range_lower) / 2) - para_span * 0.35
    return w_error * para_error / para_span if para_error > 0 else 0


def bound_range(point):
    """
    parameter regularization errors for initial fitting
    """
    beta = point[0]
    gammaE = point[1]
    # alpha = point[2]
    gamma = point[3]
    gamma2 = point[4]
    gamma3 = point[5]
    # a1 = point[6]
    # a2 = point[7]
    # a3 = point[8]
    eta = point[9]
    # E_initial = point[10]
    # I_initial = point[11]
    # h1 = point[12]
    Hiding_init1 = point[13]
    para_error = (
                         para_bound_error(beta, beta_range)
                         + para_bound_error_inv(gammaE, gammaE_range)
                         + para_bound_error(eta, eta_range)
                         + para_bound_error_inv(gamma, gamma_range)
                         + para_bound_error_inv(gamma2, gamma2_range)
                         + para_bound_error_inv(gamma3, gamma3_range)
                         + para_bound_error(Hiding_init1, Hiding_init1_range)
                 ) / 7
    hiding_error = 10 if (Hiding_init1 + 1) * eta >= 1 else 0
    return para_error + hiding_error


def bound_range2(point):
    """
    parameter regularization errors for reopen fitting
    """
    h2 = point[0]
    # Hiding_init2 = point[1]
    para_error = (para_bound_error_inv(h2, h2_range))
    return para_error


def loss_init(point, c1, confirmed, death, n_0, vaccine_speeds, reopen_day1):
    """
    Loss function for the initial fitting
    """
    # unpack the parameters
    size = len(confirmed)
    beta = point[0]
    gammaE = point[1]
    alpha = point[2]
    gamma = point[3]
    gamma2 = point[4]
    gamma3 = point[5]
    a1 = point[6]
    a2 = point[7]
    a3 = point[8]
    eta = point[9]
    E_initial = point[10]
    I_initial = point[11]
    h1 = point[12]
    Hiding_init1 = point[13]
    if eta * (1 + Hiding_init1) > 1:
        return 10

    # prepare the initial conditions
    S = [n_0 * eta]
    E = [n_0 * eta * E_initial]
    I = [n_0 * eta * I_initial * (1 - alpha)]
    A = [n_0 * eta * I_initial * alpha]
    IH = [0]
    IN = [I[-1] * gamma2]
    D = [death[0]]
    R = [0]
    G = [confirmed[0]]
    H = [n_0 * eta * Hiding_init1]

    # prepare the release speeds
    releases = [0] * size
    H1_left = n_0 * eta * Hiding_init1
    r = h1 * H1_left
    release_days1 = math.ceil(1 / h1)
    release1 = []
    for i in range(release_days1):
        release1.append(min(r, H1_left))
        H1_left -= min(r, H1_left)
    for i in range(len(release1)):
        releases[reopen_day1 + i] = release1[i]

    # simulate the infection
    result, [S, E, I, A, IH, IN, D, R, G, H,
             S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0, S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
             S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2, S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
             betas] = simulate_vac(size, S, E, I, A, IH, IN, D, R, G, H, beta, gammaE, alpha, gamma, gamma2, gamma3, a1,
                                   a2, a3, eta, c1, n_0, vaccine_speeds, v_period1, v_period2, v_eff1,
                                   v_eff2, releases)

    if not result:
        return 1000

    # prepare the geometric weightings
    size1 = reopen_day1
    size2 = size - size1
    weights1 = [Geo ** n for n in range(size1)]
    weights1.reverse()
    weights2 = [Geo ** n for n in range(size2)]
    weights2.reverse()
    weights = weights1
    weights.extend(weights2)

    # prepare the daily numbers
    dG = [G[i] - G[i - 1] for i in range(1, len(G))]
    dG.insert(0, 0)
    dD = [D[i] - D[i - 1] for i in range(1, len(D))]
    dD.insert(0, 0)
    d_confirmed = [confirmed[i] - confirmed[i - 1] for i in range(1, len(confirmed))]
    d_confirmed.insert(0, 0)
    d_death = [death[i] - death[i - 1] for i in range(1, len(death))]
    d_death.insert(0, 0)

    # weight the series
    weighted_d_confirmed = [d_confirmed[i] * weights[i] for i in range(size)]
    weighted_d_G = [dG[i] * weights[i] for i in range(size)]
    weighted_d_death = [d_death[i] * weights[i] for i in range(size)]
    weighted_d_D = [dD[i] * weights[i] for i in range(size)]

    weighted_confirmed = [confirmed[i] * weights[i] for i in range(size)]
    weighted_G = [G[i] * weights[i] for i in range(size)]
    weighted_death = [death[i] * weights[i] for i in range(size)]
    weighted_D = [D[i] * weights[i] for i in range(size)]

    # calculate the error metrics
    metric0 = r2_score(weighted_confirmed, weighted_G)
    metric1 = r2_score(weighted_death, weighted_D)

    metricd0 = r2_score(weighted_d_confirmed, weighted_d_G)
    metricd1 = r2_score(weighted_d_death, weighted_d_D)

    metricf0 = 0.50 * metric0 + 0.50 * metricd0
    metricf1 = 0.50 * metric1 + 0.50 * metricd1

    # calculate the proportion of population carrying antibodies in the simulated results
    sim_antibody_ratio = (R[-1] + S2[-1] + S3[-1] + H2[-1] + H3[-1]) / (S[0] + H[0])
    metric_antibody = 1 - (sim_antibody_ratio / ANTIBODY_RATIO - 1) ** 2
    para_er = 0
    para_er = bound_range(point)
    # final value of the loss function
    return -(0.8 * metricf0 + 0.1 * metricf1 + 0.10 * metric_antibody) + para_er


def loss_reopen(point, confirmed, death, n_0, vaccine_speeds, reopen_day2, reopen_day2_gov, para_init):
    """
    Loss function for the reopen fitting
    """
    # unpack the parameters
    size = len(confirmed)
    h2 = point[0]
    Hiding_init2 = point[1]
    [beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta, c1, E_initial, I_initial, h1, Hiding_init1,
     reopen_day1, metric_antibody] = para_init

    if eta * (1 + Hiding_init1 + Hiding_init2) > 1:
        return 10

    # prepare the initial conditions
    S = [n_0 * eta]
    E = [n_0 * eta * E_initial]
    I = [n_0 * eta * I_initial * (1 - alpha)]
    A = [n_0 * eta * I_initial * alpha]
    IH = [0]
    IN = [I[-1] * gamma2]
    D = [death[0]]
    R = [0]
    G = [confirmed[0]]
    H = [n_0 * eta * (Hiding_init1 + Hiding_init2)]

    # prepare the release speeds
    releases = [0] * size
    H1_left = n_0 * eta * Hiding_init1
    r = h1 * H1_left
    release_days1 = math.ceil(1 / h1)
    release1 = []
    for i in range(release_days1):
        release1.append(min(r, H1_left))
        H1_left -= min(r, H1_left)
    for i in range(len(release1)):
        releases[reopen_day1 + i] = release1[i]
    H2_left = n_0 * eta * Hiding_init2
    r = h2 * H2_left
    release_days2 = math.ceil(1 / h2)
    release2 = []
    for i in range(release_days2):
        release2.append(min(r, H2_left))
        H2_left -= min(r, H2_left)
    for i in range(len(release2)):
        if reopen_day2 + i < size:
            releases[reopen_day2 + i] = release2[i]

    # simulate the infection
    result, [S, E, I, A, IH, IN, D, R, G, H,
             S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0, S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
             S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2, S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3, betas] = \
        simulate_vac(size, S, E, I, A, IH, IN, D, R, G, H, beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta,
                     c1, n_0, vaccine_speeds, v_period1, v_period2, v_eff1, v_eff2, releases)

    if not result:
        return 1000

    # prepare the geometric weightings
    size1 = reopen_day2_gov
    size2 = size - size1
    weights1 = [Geo ** n for n in range(size1)]
    weights1.reverse()
    weights2 = [Geo ** n for n in range(size2)]
    weights2.reverse()
    weights = weights1
    weights.extend(weights2)

    # prepare the daily numbers
    dG = [G[i] - G[i - 1] for i in range(1, len(G))]
    dG.insert(0, 0)
    dD = [D[i] - D[i - 1] for i in range(1, len(D))]
    dD.insert(0, 0)
    d_confirmed = [confirmed[i] - confirmed[i - 1] for i in range(1, len(confirmed))]
    d_confirmed.insert(0, 0)
    d_death = [death[i] - death[i - 1] for i in range(1, len(death))]
    d_death.insert(0, 0)

    # weight the series
    weighted_d_confirmed = [d_confirmed[i] * weights[i] for i in range(size)]
    weighted_d_G = [dG[i] * weights[i] for i in range(size)]
    weighted_d_death = [d_death[i] * weights[i] for i in range(size)]
    weighted_d_D = [dD[i] * weights[i] for i in range(size)]

    weighted_confirmed = [confirmed[i] * weights[i] for i in range(size)]
    weighted_G = [G[i] * weights[i] for i in range(size)]
    weighted_death = [death[i] * weights[i] for i in range(size)]
    weighted_D = [D[i] * weights[i] for i in range(size)]

    weighted_confirmed = weighted_confirmed[-size2:]
    weighted_G = weighted_G[-size2:]
    weighted_death = weighted_death[-size2:]
    weighted_D = weighted_D[-size2:]

    weighted_d_confirmed = weighted_d_confirmed[-size2:]
    weighted_d_G = weighted_d_G[-size2:]
    weighted_d_death = weighted_d_death[-size2:]
    weighted_d_D = weighted_d_D[-size2:]

    # calculate the error metrics
    metric0 = r2_score(weighted_confirmed, weighted_G)
    metric1 = r2_score(weighted_death, weighted_D)

    metricd0 = r2_score(weighted_d_confirmed, weighted_d_G)
    metricd1 = r2_score(weighted_d_death, weighted_d_D)
    metricf0 = 0.50 * metric0 + 0.50 * metricd0
    metricf1 = 0.50 * metric1 + 0.50 * metricd1

    # para_er = 0
    para_er = bound_range2(point)
    # final value of the loss function
    return -(0.9 * metricf0 + 0.1 * metricf1) + para_er


def fit_init(state, thread, confirmed0, death0, vaccine_speeds, reopen_day1_gov, n_0):
    """
    Initial fitting
    """
    print('fit init #', thread, state)
    np.random.seed()
    confirmed = confirmed0.copy()
    death = death0.copy()
    size = len(confirmed)
    c_max = 0
    min_loss = 10000

    # reopen_day1_gov is the government announced reopening date. we try all dates within one week after it to start the
    # actual reopening process
    for reopen_day1 in range(reopen_day1_gov, reopen_day1_gov + 8):

        # try different c1 values within the range
        for c1 in np.arange(c1_range[0], c1_range[1], 0.01):

            # minimize the loss function with a randomized initial value for all parameters
            optimal = minimize(loss_init, [uni(beta_range[0], beta_range[1]),
                                           uni(gammaE_range[0], gammaE_range[1]),
                                           uni(alpha_range[0], alpha_range[1]),
                                           uni(gamma_range[0], gamma_range[1]),
                                           uni(gamma2_range[0], gamma2_range[1]),
                                           uni(gamma3_range[0], gamma3_range[1]),
                                           uni(a1_range[0], a1_range[1]),
                                           uni(a2_range[0], a2_range[1]),
                                           uni(a3_range[0], a3_range[1]),
                                           uni(eta_range[0], eta_range[1]),
                                           uni(E_initial_range[0], E_initial_range[1]),
                                           uni(I_initial_range[0], I_initial_range[1]),
                                           uni(h1_range[0], h1_range[1]),
                                           uni(Hiding_init1_range[0], Hiding_init1_range[1])],
                               args=(c1, confirmed, death, n_0, vaccine_speeds, reopen_day1),
                               method='L-BFGS-B',
                               bounds=[beta_range,
                                       gammaE_range,
                                       alpha_range,
                                       gamma_range,
                                       gamma2_range,
                                       gamma3_range,
                                       a1_range,
                                       a2_range,
                                       a3_range,
                                       eta_range,
                                       E_initial_range,
                                       I_initial_range,
                                       h1_range,
                                       Hiding_init1_range])
            current_loss = loss_init(optimal.x, c1, confirmed, death, n_0, vaccine_speeds, reopen_day1)

            # record the parameters if the loss function is better
            if current_loss < min_loss:
                min_loss = current_loss
                c_max = c1
                reopen_day1_best = reopen_day1
                beta = optimal.x[0]
                gammaE = optimal.x[1]
                alpha = optimal.x[2]
                gamma = optimal.x[3]
                gamma2 = optimal.x[4]
                gamma3 = optimal.x[5]
                a1 = optimal.x[6]
                a2 = optimal.x[7]
                a3 = optimal.x[8]
                eta = optimal.x[9]
                E_initial = optimal.x[10]
                I_initial = optimal.x[11]
                h1 = optimal.x[12]
                Hiding_init1 = optimal.x[13]

    # prepare the initial conditions
    c1 = c_max
    reopen_day1 = reopen_day1_best
    S = [n_0 * eta]
    E = [n_0 * eta * E_initial]
    I = [n_0 * eta * I_initial * (1 - alpha)]
    A = [n_0 * eta * I_initial * alpha]
    IH = [0]
    IN = [I[-1] * gamma2]
    D = [death[0]]
    R = [0]
    G = [confirmed[0]]
    H = [n_0 * eta * Hiding_init1]
    releases = [0] * size
    H1_left = n_0 * eta * Hiding_init1
    r = h1 * H1_left
    release_days1 = math.ceil(1 / h1)
    release1 = []
    for i in range(release_days1):
        release1.append(min(r, H1_left))
        H1_left -= min(r, H1_left)
    for i in range(len(release1)):
        releases[reopen_day1 + i] = release1[i]

    # reproduce the time series
    result, [S, E, I, A, IH, IN, D, R, G, H,
             S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0, S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
             S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2, S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3, betas] = \
        simulate_vac(size, S, E, I, A, IH, IN, D, R, G, H, beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta,
                     c1, n_0, vaccine_speeds, v_period1, v_period2, v_eff1, v_eff2, releases)

    # calculate the proportion of population carrying antibodies in the simulated results
    sim_antibody_ratio = (R[-1] + S2[-1] + S3[-1] + H2[-1] + H3[-1]) / (S[0] + H[0])

    return [beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta, c1, E_initial, I_initial, h1, Hiding_init1,
            reopen_day1, sim_antibody_ratio], min_loss


def fit_reopen(state, thread, confirmed0, death0, vaccine_speeds, reopen_day2_gov, n_0, para_init):
    """
    Reopen fitting
    """
    print('fit reopen #', thread, state)
    np.random.seed()
    confirmed = confirmed0.copy()
    death = death0.copy()
    size = len(confirmed)

    # unpack the parameters from the initial fitting
    [beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta, c1, E_initial, I_initial, h1, Hiding_init1,
     reopen_day1, metric_antibody] = para_init
    min_loss = 10000

    # reopen_day1_gov is the government announced second reopening date. we try all dates starting from one week after
    # it to start the actual reopening process
    for reopen_day2 in range(reopen_day2_gov + 8, size - 14):  # min(reopen_day2_gov + 22, size + 1)):
        # for reopen_day2 in range(reopen_day2_gov+1,  size - 1 ):

        # minimize the loss function with a randomized initial value for all parameters
        optimal = minimize(loss_reopen, [uni(h2_range[0], h2_range[1]),
                                         # uni(Hiding_init_range[0], Hiding_init_range[1])],
                                         Hiding_init2_range[0]],
                           args=(confirmed, death, n_0, vaccine_speeds, reopen_day2, reopen_day2_gov, para_init),
                           method='L-BFGS-B',
                           bounds=[h2_range, Hiding_init2_range])
        current_loss = loss_reopen(optimal.x, confirmed, death, n_0, vaccine_speeds, reopen_day2, reopen_day2_gov,
                                   para_init)

        # record the parameters if the loss function is better
        if current_loss < min_loss:
            min_loss = current_loss
            h2 = optimal.x[0]
            Hiding_init2 = optimal.x[1]
            reopen_day2_best = reopen_day2

    # prepare the initial conditions
    reopen_day2 = reopen_day2_best
    S = [n_0 * eta]
    E = [n_0 * eta * E_initial]
    I = [n_0 * eta * I_initial * (1 - alpha)]
    A = [n_0 * eta * I_initial * alpha]
    IH = [0]
    IN = [I[-1] * gamma2]
    D = [death[0]]
    R = [0]
    G = [confirmed[0]]
    H = [n_0 * eta * (Hiding_init1 + Hiding_init2)]
    releases = [0] * size
    H1_left = n_0 * eta * Hiding_init1
    r = h1 * H1_left
    release_days1 = math.ceil(1 / h1)
    release1 = []
    for i in range(release_days1):
        release1.append(min(r, H1_left))
        H1_left -= min(r, H1_left)
    for i in range(len(release1)):
        releases[reopen_day1 + i] = release1[i]
    H2_left = n_0 * eta * Hiding_init2
    r = h2 * H2_left
    release_days2 = math.ceil(1 / h2)
    release2 = []
    for i in range(release_days2):
        release2.append(min(r, H2_left))
        H2_left -= min(r, H2_left)
    for i in range(len(release2)):
        if reopen_day2 + i < size:
            releases[reopen_day2 + i] = release2[i]

    # reproduce the time series
    result, [S, E, I, A, IH, IN, D, R, G, H,
             S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0, S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
             S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2, S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3, betas] = \
        simulate_vac(size, S, E, I, A, IH, IN, D, R, G, H, beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta,
                     c1, n_0, vaccine_speeds, v_period1, v_period2, v_eff1, v_eff2, releases)

    # calculate error metrics
    size1 = reopen_day1
    size2 = reopen_day2 - size1
    size3 = size - size1 - size2
    weights1 = [Geo ** n for n in range(size1)]
    weights1.reverse()
    weights2 = [Geo ** n for n in range(size2)]
    weights2.reverse()
    weights3 = [Geo ** n for n in range(size3)]
    weights3.reverse()
    weights = weights1
    weights.extend(weights2)
    weights.extend(weights3)

    metric1 = weighted_relative_deviation(weights, confirmed, G, start_dev, num_para)
    metric2 = weighted_relative_deviation(weights, death, D, start_dev, num_para)

    r1 = r2_score(confirmed, G)
    r2 = r2_score(death, D)

    return [h2, Hiding_init2, reopen_day2, metric1, metric2, r1, r2], min_loss


def MT_fitting_init(state, confirmed, death, n_0, vaccine_speeds, reopen_day1_gov):
    """
    record the parameters producing the least loss function value among all processes
    """
    print('MT fitting init', state)
    para_best = []
    min_loss = 10000
    with concurrent.futures.ProcessPoolExecutor() as executor:

        # each process starts an optimization with randomized initial values of all parameters
        results = [executor.submit(fit_init, state, i, confirmed, death, vaccine_speeds, reopen_day1_gov, n_0) for i in
                   range(num_threads)]

        threads = 0
        try:
            for f in concurrent.futures.as_completed(results):
                para, current_loss = f.result()
                threads += 1

                # update the best parameters if the current process returns a better loss function value
                if current_loss < min_loss:
                    min_loss = current_loss
                    para_best = para
                    print(f'{state} initial #{threads} loss={min_loss}')
                else:
                    print(f'{state} initial #{threads}')
        except:
            print('init crash in', state)
            traceback.print_exception(*sys.exc_info())
    return para_best


def MT_fitting_reopen(state, confirmed, death, n_0, vaccine_speeds, reopen_day_gov, para_init):
    """
    record the parameters producing the least loss function value among all processes
    """
    print('MT fitting reopen', state)
    para_best = []
    min_loss = 10000
    with concurrent.futures.ProcessPoolExecutor() as executor:

        # each process starts an optimization with randomized initial values of all parameters
        results = [
            executor.submit(fit_reopen, state, i, confirmed, death, vaccine_speeds, reopen_day_gov, n_0, para_init)
            for i in range(num_threads)]

        threads = 0
        try:
            for f in concurrent.futures.as_completed(results):
                para, current_loss = f.result()
                threads += 1

                # update the best parameters if the current process returns a better loss function value
                if current_loss < min_loss:
                    min_loss = current_loss
                    para_best = para
                    print(f'{state} reopen #{threads} loss={min_loss}')
                else:
                    print(f'{state} reopen #{threads}')
        except:
            print('reopen crash in', state)
            traceback.print_exception(*sys.exc_info())
    return para_best


def fit_state_split(state, ConfirmFile, DeathFile, PopFile, end_date, path):
    """
    fit the model parameters for a state up to end_date
    the fitting is split into 2 phases. the first phase fits the parameters related to the infection. the second phase
    uses parameters obtained in phase 1 to fit parameters related to reopening
    """
    t1 = time.perf_counter()

    # make the folder
    state_path = f'{path}/{state}'
    if not os.path.exists(state_path):
        os.makedirs(state_path)

    print(state)
    print()

    # read population
    df = pd.read_csv(PopFile)
    n_0 = df[df.iloc[:, 0] == state].iloc[0]['POP']

    # select confirmed and death data
    df = pd.read_csv(ConfirmFile)
    confirmed = df[df.iloc[:, 0] == state]
    df2 = pd.read_csv(DeathFile)
    death = df2[df2.iloc[:, 0] == state]

    # make the date lists for the plots
    days = list(confirmed.columns)
    days_full = days[days.index(start_date):days.index(end_date) + 1]
    days_init = days[days.index(start_date):days.index(reopen_date2) + 1]
    days_full = [datetime.datetime.strptime(d, '%Y-%m-%d') for d in days_full]
    days_init = [datetime.datetime.strptime(d, '%Y-%m-%d') for d in days_init]

    # select the confirmed data within the date range
    confirmed_full = confirmed.iloc[0].loc[start_date: end_date]
    death_full = death.iloc[0].loc[start_date: end_date]

    # change death from 0 to 0.01 in the initial period
    for i in range(len(death)):
        if death_full.iloc[i] == 0:
            death_full.iloc[i] = 0.01
    death_full = death_full.tolist()
    confirmed_init = confirmed.iloc[0].loc[start_date: reopen_date2]
    death_init = death.iloc[0].loc[start_date: reopen_date2]
    for i in range(len(death)):
        if death_init.iloc[i] == 0:
            death_init.iloc[i] = 0.01
    death_init = death_init.tolist()

    # get the indices for specific dates
    reopen_day1_gov = days_full.index(datetime.datetime.strptime(reopen_date1, '%Y-%m-%d'))
    reopen_day2_gov = days_full.index(datetime.datetime.strptime(reopen_date2, '%Y-%m-%d'))
    vaccine_day1 = days_full.index(datetime.datetime.strptime(vac_date1, '%Y-%m-%d'))
    vaccine_day2 = days_full.index(datetime.datetime.strptime(vac_date2, '%Y-%m-%d'))

    # prepare a list of vaccination speeds for each vaccination period
    vaccine_speeds = [0] * len(days_full)
    for i in range(vaccine_day1, vaccine_day2):
        vaccine_speeds[i] = daily_vspeed1
    if vac3_On:
        vaccine_day3 = days_full.index(datetime.datetime.strptime(vac_date3, '%Y-%m-%d'))
        for i in range(vaccine_day2, vaccine_day3):
            vaccine_speeds[i] = daily_vspeed2
        for i in range(vaccine_day3, len(days_full)):
            vaccine_speeds[i] = daily_vspeed3
    else:
        for i in range(vaccine_day2, len(days_full)):
            vaccine_speeds[i] = daily_vspeed2

    # initial fitting with multiprocessing. the return parameters contain
    # [beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta, c1, E_initial, I_initial, h1, Hiding_init1,
    # reopen_day1, sim_antibody_ratio] which are related to the infection
    para_init = MT_fitting_init(state, confirmed_init, death_init, n_0, vaccine_speeds, reopen_day1_gov)

    # reopen fitting with multiprocessing. the return parameters contain
    # [h2, Hiding_init2, reopen_day2, metric1, metric2, r1, r2] which are related to the reopening and error metrics
    para_reopen = MT_fitting_reopen(state, confirmed_full, death_full, n_0, vaccine_speeds, reopen_day2_gov, para_init)

    # combine the parameters
    para = para_init + para_reopen

    # make different plots of the fitting results and return the time series
    [S, E, I, A, IH, IN, D, R, G, H,
     S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0,
     S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
     S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2,
     S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
     betas] = plot_full(state, confirmed_full, death_full, days_full, n_0, para, state_path, vaccine_speeds)

    # save the time series
    save_sim_vac([S, E, I, A, IH, IN, D, R, G, H,
                  S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0,
                  S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
                  S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2,
                  S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
                  betas], days_full, state_path)

    # extract the dates of reopen day 1 and 2
    para[-5] = days_full[para[-5]]
    para[-9] = days_full[para[-9]]

    # save all fitting parameters
    save_para_vac([para], state_path)
    t2 = time.perf_counter()
    print(f'{round((t2 - t1) / 60, 1)} minutes in total for {state}\n')

    return


def fit_state_init(state, ConfirmFile, DeathFile, PopFile, end_date, path):
    """
    fit the model parameters for a state up to end_date
    the fitting is split into 2 phases. the first phase fits the parameters related to the infection. the second phase
    uses parameters obtained in phase 1 to fit parameters related to reopening
    """
    t1 = time.perf_counter()

    # make the folder
    state_path = f'{path}/{state}'
    if not os.path.exists(state_path):
        os.makedirs(state_path)

    print(state)
    print()

    # read population
    df = pd.read_csv(PopFile)
    n_0 = df[df.iloc[:, 0] == state].iloc[0]['POP']

    # select confirmed and death data
    df = pd.read_csv(ConfirmFile)
    confirmed = df[df.iloc[:, 0] == state]
    df2 = pd.read_csv(DeathFile)
    death = df2[df2.iloc[:, 0] == state]

    # make the date lists for the plots
    days = list(confirmed.columns)
    days_full = days[days.index(start_date):days.index(end_date) + 1]
    days_full = [datetime.datetime.strptime(d, '%Y-%m-%d') for d in days_full]

    # select the confirmed data within the date range
    confirmed_full = confirmed.iloc[0].loc[start_date: end_date]
    death_full = death.iloc[0].loc[start_date: end_date]

    # change death from 0 to 0.01 in the initial period
    for i in range(len(death)):
        if death_full.iloc[i] == 0:
            death_full.iloc[i] = 0.01
    death_full = death_full.tolist()
    confirmed_init = confirmed.iloc[0].loc[start_date: reopen_date2]
    death_init = death.iloc[0].loc[start_date: reopen_date2]
    for i in range(len(death)):
        if death_init.iloc[i] == 0:
            death_init.iloc[i] = 0.01
    death_init = death_init.tolist()

    # get the indices for specific dates
    reopen_day1_gov = days_full.index(datetime.datetime.strptime(reopen_date1, '%Y-%m-%d'))
    reopen_day2_gov = days_full.index(datetime.datetime.strptime(reopen_date2, '%Y-%m-%d'))
    vaccine_day1 = days_full.index(datetime.datetime.strptime(vac_date1, '%Y-%m-%d'))
    vaccine_day2 = days_full.index(datetime.datetime.strptime(vac_date2, '%Y-%m-%d'))

    # prepare a list of vaccination speeds for each vaccination period
    vaccine_speeds = [0] * len(days_full)
    for i in range(vaccine_day1, vaccine_day2):
        vaccine_speeds[i] = daily_vspeed1
    if vac3_On:
        vaccine_day3 = days_full.index(datetime.datetime.strptime(vac_date3, '%Y-%m-%d'))
        for i in range(vaccine_day2, vaccine_day3):
            vaccine_speeds[i] = daily_vspeed2
        for i in range(vaccine_day3, len(days_full)):
            vaccine_speeds[i] = daily_vspeed3
    else:
        for i in range(vaccine_day2, len(days_full)):
            vaccine_speeds[i] = daily_vspeed2

    # initial fitting with multiprocessing. the return parameters contain
    # [beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta, c1, E_initial, I_initial, h1, Hiding_init1,
    # reopen_day1, sim_antibody_ratio] which are related to the infection
    para_init = MT_fitting_init(state, confirmed_init, death_init, n_0, vaccine_speeds, reopen_day1_gov)

    # reopen fitting with multiprocessing. the return parameters contain
    # [h2, Hiding_init2, reopen_day2, metric1, metric2, r1, r2] which are related to the reopening and error metrics
    para_reopen = MT_fitting_reopen(state, confirmed_full, death_full, n_0, vaccine_speeds, reopen_day2_gov, para_init)

    # combine the parameters
    para = para_init + para_reopen

    # make different plots of the fitting results and return the time series
    [S, E, I, A, IH, IN, D, R, G, H,
     S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0,
     S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
     S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2,
     S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
     betas] = plot_full(state, confirmed_full, death_full, days_full, n_0, para, state_path, vaccine_speeds)

    # save the time series
    save_sim_vac([S, E, I, A, IH, IN, D, R, G, H,
                  S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0,
                  S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
                  S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2,
                  S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
                  betas], days_full, state_path)

    # extract the dates of reopen day 1 and 2
    para[-5] = days_full[para[-5]]
    para[-9] = days_full[para[-9]]

    # save all fitting parameters
    save_para_vac([para], state_path)
    t2 = time.perf_counter()
    print(f'{round((t2 - t1) / 60, 1)} minutes in total for {state}\n')

    return


def save_para_vac(paras, state_path):
    para_label = ['beta', 'gammaE', 'alpha', 'gamma', 'gamma2', 'gamma3', 'a1', 'a2', 'a3', 'eta', 'c1', 'E_initial',
                  'I_initial', 'h1', 'Hiding_init1', 'reopen1', 'antibody ratio', 'h2', 'Hiding_init2', 'reopen2',
                  'metric1', 'metric2', 'r1', 'r2']
    df = pd.DataFrame(paras, columns=para_label)
    df.to_csv(f'{state_path}/para.csv', index=False, header=True)

    # print('parameters saved\n')

    return


def save_sim_vac(data, days, state_path):
    days = [day.strftime('%Y-%m-%d') for day in days]
    c0 = ['S', 'E', 'I', 'A', 'IH', 'IN', 'D', 'R', 'G', 'H',
          'S0', 'E0', 'I0', 'A0', 'IH0', 'IN0', 'D0', 'R0', 'G0', 'H0',
          'S1', 'E1', 'I1', 'A1', 'IH1', 'IN1', 'D1', 'R1', 'G1', 'H1',
          'S2', 'E2', 'I2', 'A2', 'IH2', 'IN2', 'D2', 'R2', 'G2', 'H2',
          'S3', 'E3', 'I3', 'A3', 'IH3', 'IN3', 'D3', 'R3', 'G3', 'H3',
          'beta']
    df = pd.DataFrame(data, columns=days)
    df.insert(0, 'series', c0)
    df.to_csv(f'{state_path}/sim.csv', index=False)
    # print('simulation saved\n')

    return


def plot_full(state, confirmed, death, days, n_0, para, state_path, vaccine_speeds):
    # print('inside plot1\n')  # SK-12-24
    [beta, gammaE, alpha, gamma, gamma2, gamma3, a1, a2, a3, eta, c1, E_initial, I_initial, h1, Hiding_init1,
     reopen_day1, metric_antibody, h2, Hiding_init2, reopen_day2, metric1, metric2, r1, r2] = para
    print(f'inside plot state = {state}\n')  # SK-12-24
    size = len(days)
    S = [n_0 * eta]
    E = [n_0 * eta * E_initial]
    I = [n_0 * eta * I_initial * (1 - alpha)]
    A = [n_0 * eta * I_initial * alpha]
    IH = [0]
    IN = [I[-1] * gamma2]
    D = [death[0]]
    R = [0]
    G = [confirmed[0]]
    H = [n_0 * eta * Hiding_init1]
    H = [n_0 * eta * (Hiding_init1 + Hiding_init2)]
    releases = [0] * size
    H1_left = n_0 * eta * Hiding_init1
    r = h1 * H1_left
    release_days1 = math.ceil(1 / h1)
    release1 = []
    for i in range(release_days1):
        release1.append(min(r, H1_left))
        H1_left -= min(r, H1_left)
    for i in range(len(release1)):
        releases[reopen_day1 + i] = release1[i]
    H2_left = n_0 * eta * Hiding_init2
    r = h2 * H2_left
    release_days2 = math.ceil(1 / h2)
    release2 = []
    for i in range(release_days2):
        release2.append(min(r, H2_left))
        H2_left -= min(r, H2_left)
    for i in range(len(release2)):
        if reopen_day2 + i < size:
            releases[reopen_day2 + i] = release2[i]
    # H = [0]
    result, [S, E, I, A, IH, IN, D, R, G, H,
             S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0,
             S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
             S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2,
             S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
             betas] = simulate_vac(size, S, E, I, A, IH, IN, D, R, G, H, beta, gammaE, alpha, gamma, gamma2, gamma3, a1,
                                   a2, a3, eta, c1, n_0, vaccine_speeds, v_period1, v_period2, v_eff1, v_eff2, releases)

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(state)
    ax = fig.add_subplot(421)
    # ax.set_title(state)
    ax2 = fig.add_subplot(422)
    ax3 = fig.add_subplot(423)
    ax4 = fig.add_subplot(424)
    ax5 = fig.add_subplot(425)
    ax6 = fig.add_subplot(426)
    ax7 = fig.add_subplot(427)
    ax.axvline(days[reopen_day1], linestyle='dashed', color='tab:grey')
    ax2.axvline(days[reopen_day1], linestyle='dashed', color='tab:grey')
    ax3.axvline(days[reopen_day1], linestyle='dashed', color='tab:grey')
    ax4.axvline(days[reopen_day1], linestyle='dashed', color='tab:grey')
    ax5.axvline(days[reopen_day1], linestyle='dashed', color='tab:grey', label=days[reopen_day1].strftime('%Y-%m-%d'))
    ax6.axvline(days[reopen_day1], linestyle='dashed', color='tab:grey')
    ax7.axvline(days[reopen_day1], linestyle='dashed', color='tab:grey')

    ax.axvline(days[reopen_day2], linestyle='dashed', color='tab:grey')
    ax2.axvline(days[reopen_day2], linestyle='dashed', color='tab:grey')
    ax3.axvline(days[reopen_day2], linestyle='dashed', color='tab:grey')
    ax4.axvline(days[reopen_day2], linestyle='dashed', color='tab:grey')
    ax5.axvline(days[reopen_day2], linestyle='dashed', color='tab:grey', label=days[reopen_day2].strftime('%Y-%m-%d'))
    ax6.axvline(days[reopen_day2], linestyle='dashed', color='tab:grey')
    ax7.axvline(days[reopen_day2], linestyle='dashed', color='tab:grey')

    ax.plot(days, [i / 1000 for i in confirmed], linewidth=5, linestyle=':', label="Cumulative\nCases")
    ax2.plot(days, [i / 1000 for i in death], linewidth=5, linestyle=':', label="Cumulative\nDeaths")
    ax.plot(days, [i / 1000 for i in G], label='G')
    ax2.plot(days, [i / 1000 for i in D], label='D')

    ax3.plot(days, [i / 1000 for i in S0], label='S0')
    ax3.plot(days, [i / 1000 for i in S1], label='S1')
    ax3.plot(days, [i / 1000 for i in S2], label='S2')
    ax3.plot(days, [i / 1000 for i in S3], label='S3')

    ax4.plot(days, [i / 1000 for i in H0], label='H0')
    ax4.plot(days, [i / 1000 for i in H1], label='H1')
    ax4.plot(days, [i / 1000 for i in H2], label='H2')
    ax4.plot(days, [i / 1000 for i in H3], label='H3')

    ax5.plot(days, betas, label='beta')

    ax7.plot(days, [i / 1000 for i in S], label='S')
    ax7.plot(days, [i / 1000 for i in H], label='H')

    diff_G = pd.Series(np.diff(G))
    diff_confirmed = pd.Series(np.diff(confirmed))
    ax6.plot(days[-len(diff_confirmed):], [i / 1000 for i in diff_confirmed], label='daily new cases')
    ax6.plot(days[-len(diff_G):], [i / 1000 for i in diff_G], label='dG')

    ax.legend()
    ax2.legend()
    ax3.legend()
    ax4.legend()
    ax5.legend()
    ax6.legend()
    ax7.legend()
    fig.autofmt_xdate()
    fig.savefig(f'{state_path}/sim.png', bbox_inches="tight")
    # fig.savefig(f'init_only_{end_date}/{state}/sim.png', bbox_inches="tight")
    plt.close(fig)
    return [S, E, I, A, IH, IN, D, R, G, H,
            S0, E0, I0, A0, IH0, IN0, D0, R0, G0, H0,
            S1, E1, I1, A1, IH1, IN1, D1, R1, G1, H1,
            S2, E2, I2, A2, IH2, IN2, D2, R2, G2, H2,
            S3, E3, I3, A3, IH3, IN3, D3, R3, G3, H3,
            betas]


def fit_all_split(end_date):
    """
    fit the model for all states in India with multiprocessing

    end_date: Last date of confirmed data for the fitting
    reopen_date1: Date of the 1st reopening
    reopen_date2: Date of the 2nd reopening
    States are stored by abbreviation in the list "states"

    Confirmed cases, confirmed deaths, population of each state are store in csv files under folder "/india/"
    The reported numbers are up to 2022-02-28. If you want to add the latest data to the csv file, please make sure the
    numbers are complete and consecutive and the dates in the first row follow the format "YYYY-mm-dd"

    More parameters are defined as global variables at the beginning of the code. Be aware that the fitting will spawn
    multiple processes for each state at the same time

    The fitting results will be saved in separate folders for each state under the path specified by "path"
    """

    # the output path for the fitting results
    path = f'india/T{num_threads}_fitting_split2C_{end_date}_{reopen_date1}_{reopen_date2}'
    t1 = time.perf_counter()
    matplotlib.use('Agg')

    # multiprocessing for each state's fitting
    with concurrent.futures.ProcessPoolExecutor() as executor:
        [executor.submit(fit_state_split, state, 'india/indian_cases_confirmed_cases.csv',
                         'india/indian_cases_confirmed_deaths.csv', 'india/state_population.csv', end_date, path) for
         state in states]

    t2 = time.perf_counter()
    print(f'{round((t2 - t1) / 60, 3)} minutes for all states ending on {end_date}')

    # combine the fitting results of each state into one file
    save_para_all_vac(path)
    return


def fit_all_init(end_date):
    """
    fit the model for all states for the initial phase only in India with multiprocessing

    end_date: Last date of confirmed data for the fitting
    reopen_date1: Date of the 1st reopening
    States are stored by abbreviation in the list "states"

    Confirmed cases, confirmed deaths, population of each state are store in csv files under folder "/india/"
    The reported numbers are up to 2022-02-28. If you want to add the latest data to the csv file, please make sure the
    numbers are complete and consecutive and the dates in the first row follow the format "YYYY-mm-dd"

    More parameters are defined as global variables at the beginning of the code. Be aware that the fitting will spawn
    multiple processes for each state at the same time

    The fitting results will be saved in separate folders for each state under the path specified by "path"
    """

    # the output path for the fitting results
    path = f'india/T{num_threads}_fitting_init_{end_date}_{reopen_date1}_{reopen_date2}'
    t1 = time.perf_counter()
    matplotlib.use('Agg')

    # multiprocessing for each state's fitting
    with concurrent.futures.ProcessPoolExecutor() as executor:
        [executor.submit(fit_state_init, state, 'india/indian_cases_confirmed_cases.csv',
                         'india/indian_cases_confirmed_deaths.csv', 'india/state_population.csv', end_date, path) for
         state in states]

    t2 = time.perf_counter()
    print(f'{round((t2 - t1) / 60, 3)} minutes for all states ending on {end_date}')

    # combine the fitting results of each state into one file
    save_para_all_vac(path)
    return


def save_para_all_vac(fitting_folder):
    # fitting_folder = f'india/ab_fitting_split2C_{end_date}_{reopen_date1}_{reopen_date2}'
    out_table = []
    for state in states:
        df = pd.read_csv(f'{fitting_folder}/{state}/para.csv')
        cols = df.columns
        row = list(df.iloc[0])
        row.insert(0, state)
        row.insert(1, state_dict[state])
        out_table.append(row)
    cols = list(cols)
    cols.insert(0, 'state')
    cols.insert(1, 'state full')
    out_df = pd.DataFrame(out_table, columns=cols)
    out_df.to_csv(f'{fitting_folder}/paras.csv', index=False)
    return


def RMSE_all():
    def measure_stat(func, confirmed, G):
        return func(confirmed, G)

    sim_date = fitting_enddate
    sim_folder = f'india/T{num_threads}_fitting_split2C_{sim_date}_{reopen_date1}_{reopen_date2}'
    reopen_day2 = 0
    ConfirmFile = 'india/indian_cases_confirmed_cases.csv'
    DeathFile = 'india/indian_cases_confirmed_deaths.csv'
    PopFile = 'india/state_population.csv'

    out_table = []
    India_confirmed = []
    India_death = []
    India_G = []
    India_D = []

    for state in states:
        out_table.append([state_dict[state]])
        df = pd.read_csv(ConfirmFile)
        confirmed = df[df['state'] == state]
        df2 = pd.read_csv(DeathFile)
        death = df2[df2['state'] == state]
        dates = list(df.columns)
        dates = dates[dates.index(start_date): dates.index(sim_date) + 1]
        reopen_day2 = dates.index(reopen_date2)
        confirmed = list(confirmed.iloc[0].loc[start_date: sim_date])
        death = list(death.iloc[0].loc[start_date: sim_date])
        df3 = pd.read_csv(f'{sim_folder}/{state}/sim.csv')
        G = list(df3[df3['series'] == 'G'].iloc[0, 1:])
        D = list(df3[df3['series'] == 'D'].iloc[0, 1:])
        size = len(confirmed)

        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, confirmed, G)))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, confirmed[:reopen_day2], G[:reopen_day2])))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, confirmed[reopen_day2:], G[reopen_day2:])))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, death, D)))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, death[:reopen_day2], D[:reopen_day2])))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, death[reopen_day2:], D[reopen_day2:])))

        out_table[-1].append(measure_stat(r2_score, confirmed, G))
        out_table[-1].append(measure_stat(r2_score, confirmed[:reopen_day2], G[:reopen_day2]))
        out_table[-1].append(measure_stat(r2_score, confirmed[reopen_day2:], G[reopen_day2:]))
        out_table[-1].append(measure_stat(r2_score, death, D))
        out_table[-1].append(measure_stat(r2_score, death[:reopen_day2], D[:reopen_day2]))
        out_table[-1].append(measure_stat(r2_score, death[reopen_day2:], D[reopen_day2:]))

        if not len(India_confirmed):
            India_confirmed = confirmed.copy()
            India_death = death.copy()
            India_G = G.copy()
            India_D = D.copy()
        else:
            India_confirmed = [India_confirmed[i] + confirmed[i] for i in range(size)]
            India_death = [India_death[i] + death[i] for i in range(size)]
            India_G = [India_G[i] + G[i] for i in range(size)]
            India_D = [India_D[i] + D[i] for i in range(size)]

    out_table.append(['India'])
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_confirmed, India_G)))
    out_table[-1].append(
        math.sqrt(measure_stat(mean_squared_error, India_confirmed[:reopen_day2], India_G[:reopen_day2])))
    out_table[-1].append(
        math.sqrt(measure_stat(mean_squared_error, India_confirmed[reopen_day2:], India_G[reopen_day2:])))
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_death, India_D)))
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_death[:reopen_day2], India_D[:reopen_day2])))
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_death[reopen_day2:], India_D[reopen_day2:])))

    out_table[-1].append(measure_stat(r2_score, India_confirmed, India_G))
    out_table[-1].append(measure_stat(r2_score, India_confirmed[:reopen_day2], India_G[:reopen_day2]))
    out_table[-1].append(measure_stat(r2_score, India_confirmed[reopen_day2:], India_G[reopen_day2:]))
    out_table[-1].append(measure_stat(r2_score, India_death, India_D))
    out_table[-1].append(measure_stat(r2_score, India_death[:reopen_day2], India_D[:reopen_day2]))
    out_table[-1].append(measure_stat(r2_score, India_death[reopen_day2:], India_D[reopen_day2:]))

    cols = ['state', 'RMSE_confirmed', 'RMSE_confirmed_phase1', 'RMSE_confirmed_phase2', 'RMSE_death',
            'RMSE_death_phase1', 'RMSE_death_phase2', 'R2_confirmed', 'R2_confirmed_phase1', 'R2_confirmed_phase2',
            'R2_death', 'R2_death_phase1', 'R2_death_phase2']
    out_df = pd.DataFrame(out_table, columns=cols)
    out_df.to_csv(f'{sim_folder}/RMSE.csv', index=False)

    fig = plt.figure(figsize=(12, 8))
    fig.suptitle('Fitting for India')
    ax1 = fig.add_subplot(221)
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)
    ax1.set_title('Cumulative Cases (Thousand)')
    ax2.set_title('Cumulative Deaths (Thousand)')
    ax3.set_title('Daily Cases (Thousand)')
    ax4.set_title('Daily Deaths (Thousand)')
    dates = [datetime.datetime.strptime(date, '%Y-%m-%d') for date in dates]

    ax1.scatter(dates, [i / 1000 for i in India_confirmed], label='Reported', marker='.', linewidths=0)
    ax1.plot(dates, [i / 1000 for i in India_G], label='Simulated', c='orange')
    ax2.scatter(dates, [i / 1000 for i in India_death], label='Reported', marker='.', linewidths=0)
    ax2.plot(dates, [i / 1000 for i in India_D], label='Simulated', c='orange')
    # ax1.set_ylabel('Cases (Thousand)')
    # ax2.set_ylabel('Cases (Thousand)')
    ax1.legend()
    ax2.legend()

    India_dG = [India_G[i] - India_G[i - 1] for i in range(1, size)]
    India_dConfirmed = [India_confirmed[i] - India_confirmed[i - 1] for i in range(1, size)]
    India_dD = [India_D[i] - India_D[i - 1] for i in range(1, size)]
    India_dDeath = [India_death[i] - India_death[i - 1] for i in range(1, size)]
    ax3.scatter(dates[1:], [i / 1000 for i in India_dConfirmed], label='Reported', marker='.', linewidths=0)
    ax3.plot(dates[1:], [i / 1000 for i in India_dG], label='Simulated', c='orange')
    ax4.scatter(dates[1:], [i / 1000 for i in India_dDeath], label='Reported', marker='.', linewidths=0)
    ax4.plot(dates[1:], [i / 1000 for i in India_dD], label='Simulated', c='orange')
    ax3.set_ylim(bottom=0)
    ax4.set_ylim(bottom=0)
    # ax3.set_ylabel('Cases (Thousand)')
    # ax4.set_ylabel('Cases (Thousand)')
    ax3.legend()
    ax4.legend()

    fig.autofmt_xdate()
    fig.savefig(f'{sim_folder}/IndiaFitting.png', bbox_inches="tight")
    plt.close(fig)
    return


def RMSE_all_init():
    def measure_stat(func, confirmed, G):
        return func(confirmed, G)

    sim_date = fitting_enddate
    sim_folder = f'india/T{num_threads}_fitting_split2C_{sim_date}_{reopen_date1}_{reopen_date2}'
    reopen_day2 = 0
    ConfirmFile = 'india/indian_cases_confirmed_cases.csv'
    DeathFile = 'india/indian_cases_confirmed_deaths.csv'
    PopFile = 'india/state_population.csv'

    out_table = []
    India_confirmed = []
    India_death = []
    India_G = []
    India_D = []

    for state in states:
        out_table.append([state_dict[state]])
        df = pd.read_csv(ConfirmFile)
        confirmed = df[df['state'] == state]
        df2 = pd.read_csv(DeathFile)
        death = df2[df2['state'] == state]
        dates = list(df.columns)
        dates = dates[dates.index(start_date): dates.index(sim_date) + 1]
        reopen_day2 = dates.index(reopen_date2)
        confirmed = list(confirmed.iloc[0].loc[start_date: sim_date])
        death = list(death.iloc[0].loc[start_date: sim_date])
        df3 = pd.read_csv(f'{sim_folder}/{state}/sim.csv')
        G = list(df3[df3['series'] == 'G'].iloc[0, 1:])
        D = list(df3[df3['series'] == 'D'].iloc[0, 1:])
        size = len(confirmed)

        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, confirmed, G)))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, confirmed[:reopen_day2], G[:reopen_day2])))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, confirmed[reopen_day2:], G[reopen_day2:])))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, death, D)))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, death[:reopen_day2], D[:reopen_day2])))
        out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, death[reopen_day2:], D[reopen_day2:])))

        out_table[-1].append(measure_stat(r2_score, confirmed, G))
        out_table[-1].append(measure_stat(r2_score, confirmed[:reopen_day2], G[:reopen_day2]))
        out_table[-1].append(measure_stat(r2_score, confirmed[reopen_day2:], G[reopen_day2:]))
        out_table[-1].append(measure_stat(r2_score, death, D))
        out_table[-1].append(measure_stat(r2_score, death[:reopen_day2], D[:reopen_day2]))
        out_table[-1].append(measure_stat(r2_score, death[reopen_day2:], D[reopen_day2:]))

        if not len(India_confirmed):
            India_confirmed = confirmed.copy()
            India_death = death.copy()
            India_G = G.copy()
            India_D = D.copy()
        else:
            India_confirmed = [India_confirmed[i] + confirmed[i] for i in range(size)]
            India_death = [India_death[i] + death[i] for i in range(size)]
            India_G = [India_G[i] + G[i] for i in range(size)]
            India_D = [India_D[i] + D[i] for i in range(size)]

    out_table.append(['India'])
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_confirmed, India_G)))
    out_table[-1].append(
        math.sqrt(measure_stat(mean_squared_error, India_confirmed[:reopen_day2], India_G[:reopen_day2])))
    out_table[-1].append(
        math.sqrt(measure_stat(mean_squared_error, India_confirmed[reopen_day2:], India_G[reopen_day2:])))
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_death, India_D)))
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_death[:reopen_day2], India_D[:reopen_day2])))
    out_table[-1].append(math.sqrt(measure_stat(mean_squared_error, India_death[reopen_day2:], India_D[reopen_day2:])))

    out_table[-1].append(measure_stat(r2_score, India_confirmed, India_G))
    out_table[-1].append(measure_stat(r2_score, India_confirmed[:reopen_day2], India_G[:reopen_day2]))
    out_table[-1].append(measure_stat(r2_score, India_confirmed[reopen_day2:], India_G[reopen_day2:]))
    out_table[-1].append(measure_stat(r2_score, India_death, India_D))
    out_table[-1].append(measure_stat(r2_score, India_death[:reopen_day2], India_D[:reopen_day2]))
    out_table[-1].append(measure_stat(r2_score, India_death[reopen_day2:], India_D[reopen_day2:]))

    cols = ['state', 'RMSE_confirmed', 'RMSE_confirmed_phase1', 'RMSE_confirmed_phase2', 'RMSE_death',
            'RMSE_death_phase1', 'RMSE_death_phase2', 'R2_confirmed', 'R2_confirmed_phase1', 'R2_confirmed_phase2',
            'R2_death', 'R2_death_phase1', 'R2_death_phase2']
    out_df = pd.DataFrame(out_table, columns=cols)
    out_df.to_csv(f'{sim_folder}/RMSE.csv', index=False)

    fig = plt.figure(figsize=(12, 8))
    fig.suptitle('Fitting for India')
    ax1 = fig.add_subplot(221)
    ax2 = fig.add_subplot(222)
    ax3 = fig.add_subplot(223)
    ax4 = fig.add_subplot(224)
    ax1.set_title('Cumulative Cases (Thousand)')
    ax2.set_title('Cumulative Deaths (Thousand)')
    ax3.set_title('Daily Cases (Thousand)')
    ax4.set_title('Daily Deaths (Thousand)')
    dates = [datetime.datetime.strptime(date, '%Y-%m-%d') for date in dates]

    ax1.scatter(dates, [i / 1000 for i in India_confirmed], label='Reported', marker='.', linewidths=0)
    ax1.plot(dates, [i / 1000 for i in India_G], label='Simulated', c='orange')
    ax2.scatter(dates, [i / 1000 for i in India_death], label='Reported', marker='.', linewidths=0)
    ax2.plot(dates, [i / 1000 for i in India_D], label='Simulated', c='orange')
    # ax1.set_ylabel('Cases (Thousand)')
    # ax2.set_ylabel('Cases (Thousand)')
    ax1.legend()
    ax2.legend()

    India_dG = [India_G[i] - India_G[i - 1] for i in range(1, size)]
    India_dConfirmed = [India_confirmed[i] - India_confirmed[i - 1] for i in range(1, size)]
    India_dD = [India_D[i] - India_D[i - 1] for i in range(1, size)]
    India_dDeath = [India_death[i] - India_death[i - 1] for i in range(1, size)]
    ax3.scatter(dates[1:], [i / 1000 for i in India_dConfirmed], label='Reported', marker='.', linewidths=0)
    ax3.plot(dates[1:], [i / 1000 for i in India_dG], label='Simulated', c='orange')
    ax4.scatter(dates[1:], [i / 1000 for i in India_dDeath], label='Reported', marker='.', linewidths=0)
    ax4.plot(dates[1:], [i / 1000 for i in India_dD], label='Simulated', c='orange')
    ax3.set_ylim(bottom=0)
    ax4.set_ylim(bottom=0)
    # ax3.set_ylabel('Cases (Thousand)')
    # ax4.set_ylabel('Cases (Thousand)')
    ax3.legend()
    ax4.legend()

    fig.autofmt_xdate()
    fig.savefig(f'{sim_folder}/IndiaFitting.png', bbox_inches="tight")
    plt.close(fig)
    return


def main():
    # tmp()

    # fit_all_split(fitting_enddate)
    # RMSE_all()

    fit_all_init(init_enddate)
    RMSE_all_init()
    return


def tmp():
    lower, upper = 1 / 100, 1000
    para_range = [lower, upper]
    para = 1 / 95

    # start = time.time()
    # for _ in range(100000):
    #     para_bound_error(para, para_range)
    # end = time.time()
    # print((end - start) * 1000)
    # print(para_bound_error(para, para_range))
    print(para_bound_error_inv(para, para_range))

    return


if __name__ == '__main__':
    main()
