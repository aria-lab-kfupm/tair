# SPDX-License-Identifier: GPL-3.0-only
"""
AIRCRAFT PERFORMANCE CORE LIBRARY
==================================
All calculation functions (by flight phase) and all plotting functions live here.
Engine types supported everywhere an "engine_type" argument appears:
  'turbojet' , 'turbofan' , 'turboprop' , 'propeller' , 'electric'
Units: SI throughout (N, kg, m, s, W) unless stated otherwise in a docstring.
"""
import sys as _scs
from pathlib import Path as _scp
_scs.path.insert(0, str(_scp(__file__).resolve().parent.parent / 'common'))
from TAIR import load as _sc_load
_SC = _sc_load()

import numpy as np
import matplotlib.pyplot as plt
import csv, os
from pathlib import Path

G = 9.80665                     # gravity (m/s^2)
RHO0 = 1.225                    # sea level density (kg/m^3)

# ======================================================================
# ATMOSPHERE (ISA, two-layer: troposphere + lower stratosphere)
# ======================================================================
def isa_atmosphere(h):
    h = np.asarray(h, dtype=float)
    T0, P0, L, R = _SC.get('T0', 288.15), _SC.get('p0', 101325.0), _SC.get('lapse', 0.0065), _SC.get('R_air', 287.05)
    T_trop = T0 - L*np.minimum(h, 11000.0)
    P_trop = P0*(T_trop/T0)**(G/(L*R))
    T11 = T0 - L*11000.0
    P11 = P0*(T11/T0)**(G/(L*R))
    P_strat = P11*np.exp(-G*(h-11000.0)/(R*T11))
    T = np.where(h <= 11000.0, T_trop, T11)
    P = np.where(h <= 11000.0, P_trop, P_strat)
    rho = P/(R*T)
    a = np.sqrt(1.4*R*T)
    sigma = rho/RHO0
    return rho, T, P, a, sigma

# ======================================================================
# AERODYNAMICS
# ======================================================================
def drag_polar_CD(CL, CD0, K):
    return CD0 + K*CL**2

def drag_force(W, rho, V, S, CD0, K):
    CL = 2.0*W/(rho*np.maximum(V, 1e-3)**2*S)
    CD = drag_polar_CD(CL, CD0, K)
    D = 0.5*rho*V**2*S*CD
    return D, CL, CD

def best_LD(CD0, K):
    CL_star = np.sqrt(CD0/K)
    LD_max = 1.0/(2.0*np.sqrt(CD0*K))
    return CL_star, LD_max

def stall_speed(W, rho, S, CLmax):
    return np.sqrt(2.0*W/(rho*S*CLmax))

# ======================================================================
# PROPULSION (engine-type dependent -> if/elif selection)
# ======================================================================
def thrust_available(engine_type, V, rho, T0_SL, P0_SL, eta_p):
    Veff = np.maximum(V, 1.0)
    sigma = rho/RHO0
    if engine_type == 'turbojet' or engine_type == 'turbofan':
        T = (T0_SL*sigma**0.7)*np.ones_like(Veff)  # thrust lapse, jet engines (const wrt V)
    elif engine_type == 'turboprop':
        T = (P0_SL*sigma**0.7)*eta_p/Veff          # shaft power lapses, then converted by prop
    elif engine_type == 'propeller':
        T = (P0_SL*sigma)*eta_p/Veff               # naturally aspirated piston power lapse ~ sigma
    elif engine_type == 'electric':
        T = (P0_SL)*eta_p/Veff                      # motor power ~ independent of air density
    else:
        raise ValueError('unknown engine_type: '+str(engine_type))
    return T

def power_available(engine_type, V, rho, T0_SL, P0_SL, eta_p):
    sigma = rho/RHO0
    ones_V = np.ones_like(np.asarray(V, dtype=float))
    if engine_type == 'turbojet' or engine_type == 'turbofan':
        P = (T0_SL*sigma**0.7)*V
    elif engine_type == 'turboprop':
        P = (P0_SL*sigma**0.7)*eta_p*ones_V
    elif engine_type == 'propeller':
        P = (P0_SL*sigma)*eta_p*ones_V
    elif engine_type == 'electric':
        P = P0_SL*eta_p*ones_V
    else:
        raise ValueError('unknown engine_type: '+str(engine_type))
    return P

def fuel_flow_jet_Nphr(ct, T):
    return ct*T                                    # weight-flow of fuel, N per hour

def fuel_flow_prop_kgps(cp_SI, P):
    return cp_SI*P                                 # mass-flow of fuel, kg per second

# ======================================================================
# TAKEOFF
# ======================================================================
def takeoff_speeds(Vs):
    VR = 1.05*Vs
    VLOF = 1.10*Vs
    V2 = 1.20*Vs
    return VR, VLOF, V2

def ground_roll_takeoff(engine_type, W, S, rho, CD0, K, CLmax, CL_ground, mu, T0_SL, P0_SL, eta_p):
    Vs = stall_speed(W, rho, S, CLmax)
    VR, VLOF, V2 = takeoff_speeds(Vs)
    V_avg = 0.7*VLOF
    T = thrust_available(engine_type, V_avg, rho, T0_SL, P0_SL, eta_p)
    CD_g = drag_polar_CD(CL_ground, CD0, K)
    D = 0.5*rho*V_avg**2*S*CD_g
    L = 0.5*rho*V_avg**2*S*CL_ground
    a_avg = (T - D - mu*(W-L))*G/W
    with np.errstate(divide='ignore', invalid='ignore'):
        Sg = np.where(a_avg > 0.0, VLOF**2/(2.0*a_avg), np.nan)
    return Sg, Vs, VR, VLOF, V2, a_avg, T

def transition_obstacle_distance(engine_type, W, S, rho, CD0, K, T0_SL, P0_SL, eta_p, Vs, h_obs):
    V_TR = 1.15*Vs
    T = thrust_available(engine_type, V_TR, rho, T0_SL, P0_SL, eta_p)
    D, CL, CD = drag_force(W, rho, V_TR, S, CD0, K)
    gamma = np.arcsin(np.clip((T-D)/W, -1.0, 1.0))
    R = V_TR**2/(0.2*G)
    h_tr = R*(1.0-np.cos(gamma))
    with np.errstate(divide='ignore', invalid='ignore'):
        Sa_hi = R*np.sin(gamma) + (h_obs-h_tr)/np.tan(gamma)
    Sa_lo = np.sqrt(np.maximum(R**2-(R-h_obs)**2, 0.0))
    Sa = np.where(gamma > 0.0, np.where(h_tr <= h_obs, Sa_hi, Sa_lo), np.nan)
    if np.ndim(Sa) == 0:
        Sa = float(Sa)
    return Sa, V_TR, gamma, h_tr

# ======================================================================
# CLIMB
# ======================================================================
def rate_of_climb(engine_type, W, S, rho, CD0, K, V, T0_SL, P0_SL, eta_p):
    T = thrust_available(engine_type, V, rho, T0_SL, P0_SL, eta_p)
    D, CL, CD = drag_force(W, rho, V, S, CD0, K)
    ROC = (T-D)*V/W
    return ROC, T, D

def climb_angle_gradient(ROC, V):
    gamma_deg = np.degrees(np.arcsin(np.clip(ROC/V, -1.0, 1.0)))
    gradient_pct = (ROC/V)*100.0
    return gamma_deg, gradient_pct

def time_to_climb(h1, h2, ROC1, ROC2):
    ROC_avg = 0.5*(ROC1+ROC2)
    return (h2-h1)/ROC_avg

def find_Vx_Vy(engine_type, W, S, rho, CD0, K, T0_SL, P0_SL, eta_p, V_array):
    ROC_arr, _, _ = rate_of_climb(engine_type, W, S, rho, CD0, K, V_array, T0_SL, P0_SL, eta_p)
    gamma_arr, _ = climb_angle_gradient(ROC_arr, V_array)
    iy, ix = int(np.argmax(ROC_arr)), int(np.argmax(gamma_arr))
    return V_array[ix], V_array[iy], ROC_arr[iy], gamma_arr[ix]

_CEILING_MODEL_TOP_M = 20000.0  # end of the lower-stratosphere ISA layer implemented here
_SERVICE_ROC_MS = 0.508
_SPEED_LOW_FACTOR = 0.8
_ENVELOPE_UPPER_FACTOR = 1.2


def _bisect_crossing(fn, lo, hi):
    """Positive/zero at lo, negative at hi. Return the crossing, not a bound."""
    for _ in range(64):
        mid = lo + (hi - lo) * 0.5
        if mid == lo or mid == hi:
            break
        if fn(mid) >= 0:
            lo = mid
        else:
            hi = mid
    return lo + (hi - lo) * 0.5


def _level_speed_limits(case, rho):
    """Low/high level-flight limits at this density, restricted to unstalled speeds."""
    eng, w, area, cd0, k = (case[name] for name in ('engine_type', 'W_TO', 'S', 'CD0', 'K_induced'))
    thrust, power, eta = (case.get(name, 0.0) for name in ('T0_SL', 'P0_SL', 'eta_p'))
    vs = float(stall_speed(w, rho, area, case['CLmax_clean']))
    a = 0.5 * rho * area * cd0
    b = 2.0 * k * w * w / (rho * area)
    # Available thrust is constant for jets (and for the prop model below 1 m/s).
    # Above 1 m/s the prop model's available power is constant instead.
    def margin(v):
        return float(thrust_available(eng, v, rho, thrust, power, eta)) - (a * v * v + b / (v * v))
    drag_min = (b / a) ** 0.25
    def minimum(peak):
        return vs if margin(vs) >= 0 else _bisect_crossing(lambda v: -margin(v), vs, peak)
    if eng in _JET_TYPES:
        peak = max(vs, drag_min)
    else:
        peak = max(vs, 1.0, (b / (3 * a)) ** 0.25)
        if vs < 1.0 and margin(peak) < 0:
            low_peak = max(vs, min(1.0, drag_min))
            if margin(low_peak) >= 0 and margin(1.0) < 0:
                return minimum(low_peak), _bisect_crossing(margin, low_peak, 1.0)
    if not math.isfinite(peak) or margin(peak) < 0:
        return float('nan'), float('nan')
    # The parasitic term alone supplies a drag-dominated upper bracket. Do not
    # report it as the limit, and do not require a user-provided search seed.
    avail = float(thrust_available(eng, peak, rho, thrust, power, eta))
    hi = 2.0 * max(peak, math.sqrt(avail / a))
    if not math.isfinite(hi) or not margin(hi) < 0:
        return float('nan'), float('nan')
    low_peak = max(vs, min(1.0, drag_min))
    if eng not in _JET_TYPES and vs < 1.0 and margin(1.0) >= 0 and margin(low_peak) >= 0:
        return minimum(low_peak), _bisect_crossing(margin, peak, hi)
    # If V < 1 cannot sustain flight, bracket in the monotone power segment.
    lo = vs if eng in _JET_TYPES else max(vs, 1.0)
    return (lo if margin(lo) >= 0 else _bisect_crossing(lambda v: -margin(v), lo, peak)), _bisect_crossing(margin, peak, hi)


def _best_roc(case, h, *, speed=False):
    """Exact max of the existing excess-power model, constrained to V >= stall."""
    eng, w, area, cd0, k = (case[name] for name in ('engine_type', 'W_TO', 'S', 'CD0', 'K_induced'))
    thrust, power, eta = (case.get(name, 0.0) for name in ('T0_SL', 'P0_SL', 'eta_p'))
    rho = isa_atmosphere(h)[0]
    vs = stall_speed(w, rho, area, case['CLmax_clean'])
    a = 0.5 * rho * area * cd0
    b = 2.0 * k * w * w / (rho * area)
    t = thrust_available(eng, 1.0, rho, thrust, power, eta)
    v_const_thrust = np.sqrt((t + np.hypot(t, np.sqrt(12.0 * a * b))) / (6.0 * a))
    if eng in _JET_TYPES:
        v = np.maximum(vs, v_const_thrust)
        return v if speed else (t * v - a * v ** 3 - b / v) / w
    v = np.maximum(np.maximum(vs, 1.0), (b / (3.0 * a)) ** 0.25)
    roc = (t - a * v ** 3 - b / v) / w
    v_low = np.maximum(vs, np.minimum(v_const_thrust, 1.0))
    roc_low = (t * v_low - a * v_low ** 3 - b / v_low) / w
    use_low = (vs < 1.0) & (roc_low > roc)
    return np.where(use_low, v_low, v) if speed else np.where(use_low, roc_low, roc)


def _ceiling_crossings(case):
    """Highest descending service/absolute ROC crossing within the ISA model."""
    h = np.linspace(0, _CEILING_MODEL_TOP_M, 101)
    roc = _best_roc(case, h)
    def ceiling(target):
        delta = roc - target
        if not np.all(np.isfinite(delta)) or delta[-1] >= 0:
            return float('nan')
        candidates = np.flatnonzero((delta[:-1] >= 0) & (delta[1:] < 0))
        if not candidates.size:
            return float('nan')
        i = candidates[-1]
        return _bisect_crossing(lambda x: _best_roc(case, x) - target, h[i], h[i + 1])
    return ceiling(_SERVICE_ROC_MS), ceiling(0.0)


def find_ceilings(engine_type, W, S, CD0, K, T0_SL, P0_SL, eta_p, h_array, V_array):
    """Legacy API for explicit grids: interpolate crossings, never nearest endpoints.

    The module's main run uses its clean-lift limit and an independent altitude
    bracket; this helper cannot infer stall without that additional input.
    """
    h_array = np.asarray(h_array, dtype=float)
    V_array = np.asarray(V_array, dtype=float)
    rho_grid, _, _, _, _ = isa_atmosphere(h_array)
    ROC_grid, _, _ = rate_of_climb(engine_type, W, S, rho_grid[:, None], CD0, K, V_array[None, :], T0_SL, P0_SL, eta_p)
    ROC_max_h = np.max(ROC_grid, axis=1)
    def crossing(target):
        delta = ROC_max_h - target
        ix = np.flatnonzero((delta[:-1] >= 0) & (delta[1:] < 0))
        if not ix.size or delta[-1] >= 0:
            return float('nan')
        i = ix[-1]
        return float(h_array[i] + (h_array[i + 1] - h_array[i]) * delta[i] / (delta[i] - delta[i + 1]))
    return crossing(_SERVICE_ROC_MS), crossing(0.0), ROC_max_h

# ======================================================================
# CRUISE  (Breguet: thrust-based for jets, power-based for prop, energy-based for electric)
# ======================================================================
def breguet_range(engine_type, Wi, Wf, V, L_D, ct, cp_SI, eta_p, E_batt=0.0, W_avg=0.0):
    if engine_type == 'turbojet' or engine_type == 'turbofan':
        t_hr = (L_D/ct)*np.log(Wi/Wf)
        R = V*3600.0*t_hr
    elif engine_type == 'turboprop' or engine_type == 'propeller':
        R = (eta_p/(cp_SI*G))*L_D*np.log(Wi/Wf)
    elif engine_type == 'electric':
        R = (eta_p*E_batt/W_avg)*L_D
    else:
        raise ValueError('unknown engine_type: '+str(engine_type))
    return R

def endurance_calc(engine_type, Wi, Wf, V, L_D, ct, cp_SI, eta_p, D_avg=0.0, E_batt=0.0):
    if engine_type == 'turbojet' or engine_type == 'turbofan':
        E = (L_D/ct)*np.log(Wi/Wf)*3600.0
    elif engine_type == 'turboprop' or engine_type == 'propeller':
        E = (eta_p/(cp_SI*G*V))*L_D*np.log(Wi/Wf)
    elif engine_type == 'electric':
        E = (eta_p*E_batt)/(D_avg*V)
    else:
        raise ValueError('unknown engine_type: '+str(engine_type))
    return E

# ======================================================================
# ELECTRIC: optional solar / avionics / discharge terms (all default to "off": results are then identical to the battery-only formulas)
# ======================================================================
SOLAR_FIELDS = (('solar_power_W', 'Mean PV power delivered to the DC bus (0 = no PV)', 'W'),
                ('solar_window_h', 'Hours the PV power is available from takeoff (0 = whole flight)', 'h'),
                ('avionics_power_W', 'Constant avionics/hotel load on the bus', 'W'),
                ('battery_discharge_eff', 'Battery discharge efficiency (1 = lossless)', '-'),
                ('usable_battery_Wh', 'Usable stored battery energy override (0 = battery_mass x specific energy x DoD)', 'Wh'))
SOLAR_DEFAULTS = {'usable_battery_Wh': 0.0, 'solar_power_W': 0.0, 'solar_window_h': 0.0, 'avionics_power_W': 0.0, 'battery_discharge_eff': 1.0}

def electric_solar_endurance(E_batt, P_elec, P_solar, window_s, eta_dis):
    """Battery-plus-PV endurance in seconds (np.inf when PV covers the demand for the whole flight).
    P_elec is the bus demand [W] (propulsion + avionics), P_solar the PV power at the bus [W], E_batt the usable stored energy [J],
    eta_dis the battery discharge efficiency. Energy bookkeeping only: PV above demand is not credited back to the battery (no charging).
    PV is available for window_s seconds from takeoff (window_s = 0: the whole flight). Without PV, avionics and losses this equals E_batt/P_elec."""
    E_batt, P_elec, P_solar, window_s, eta_dis = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in (E_batt, P_elec, P_solar, window_s, eta_dis)])
    net = np.maximum(P_elec - P_solar, 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_all = np.where(net > 0, E_batt * eta_dis / net, np.inf)                       # PV for the whole flight
        E_win = net * window_s / eta_dis                                                # stored energy used inside the PV window
        t_after = window_s + (E_batt - E_win) * eta_dis / P_elec                        # then battery only
        t_in = np.where(net > 0, E_batt * eta_dis / net, np.inf)
        t_win = np.where(E_batt <= E_win, t_in, t_after)
    return np.where(window_s > 0, t_win, t_all)

def electric_solar_case(case, E_batt, Dcr, V_cr, Dopt, Vopt, eta_p):
    """Returns (endurance_s at V_cr, range_m at the best-L/D speed) with the optional terms; None when all terms are off."""
    ps = float(case.get('solar_power_W', 0.0)); win = float(case.get('solar_window_h', 0.0)) * 3600.0
    av = float(case.get('avionics_power_W', 0.0)); ed = float(case.get('battery_discharge_eff', 1.0))
    if ps == 0.0 and av == 0.0 and ed == 1.0:
        return None
    t_cr = float(electric_solar_endurance(E_batt, Dcr * V_cr / eta_p + av, ps, win, ed))
    t_opt = float(electric_solar_endurance(E_batt, Dopt * Vopt / eta_p + av, ps, win, ed))
    return t_cr, Vopt * t_opt


def specific_air_range(engine_type, V, D, eta_p, ct, cp_SI):
    if engine_type == 'turbojet' or engine_type == 'turbofan':
        fuel_kg_hr = ct*D/G                         # thrust required = drag
        SAR = (V*3.6)/fuel_kg_hr                    # km per kg fuel
    elif engine_type == 'turboprop' or engine_type == 'propeller':
        P_shaft = D*V/eta_p                         # shaft power required
        fuel_kg_hr = cp_SI*P_shaft*3600.0
        SAR = (V*3.6)/fuel_kg_hr                    # km per kg fuel
    elif engine_type == 'electric':
        P_elec = D*V/eta_p                          # electrical power drawn from battery
        SAR = (V*3.6)/(P_elec/1000.0)               # km per kWh
    else:
        raise ValueError('unknown engine_type: '+str(engine_type))
    return SAR

def optimal_cruise(CD0, K, W, S, rho):
    CL_star, LD_max = best_LD(CD0, K)
    V_opt = np.sqrt(2.0*W/(rho*S*CL_star))
    return CL_star, LD_max, V_opt

# ======================================================================
# LEVEL TURN
# ======================================================================
def turn_rate(V, phi_rad):
    return G*np.tan(phi_rad)/V

def turn_radius(V, phi_rad):
    return V**2/(G*np.tan(phi_rad))

def load_factor_bank(phi_rad):
    return 1.0/np.cos(phi_rad)

def corner_speed(W, S, CLmax, nmax, rho):
    return np.sqrt(2.0*W*nmax/(rho*S*CLmax))

# ======================================================================
# PULL-UP AND MANEUVERING
# ======================================================================
def pullup_radius(V, n):
    return V**2/(G*(n-1.0))

def load_factor_pullup(V, R):
    return 1.0 + V**2/(G*R)

def specific_excess_power(engine_type, W, S, rho, CD0, K, V, T0_SL, P0_SL, eta_p):
    T = thrust_available(engine_type, V, rho, T0_SL, P0_SL, eta_p)
    D, CL, CD = drag_force(W, rho, V, S, CD0, K)
    return (T-D)*V/W

# ======================================================================
# DESCENT AND LANDING
# ======================================================================
def glide_angle_unpowered(L_D):
    return np.arctan(1.0/L_D)

def rate_of_descent(V, gamma):
    return V*np.sin(gamma)

def approach_speed(Vs):
    return 1.3*Vs

def landing_airborne_distance(h_obs, gamma_app):
    return h_obs/np.tan(gamma_app)

def landing_ground_roll(W, S, rho, CD0, K, CL_ground, mu_brake, reverse_thrust, VTD):
    V_avg = 0.7*VTD
    CD_g = drag_polar_CD(CL_ground, CD0, K)
    D = 0.5*rho*V_avg**2*S*CD_g
    L = 0.5*rho*V_avg**2*S*CL_ground
    decel = (mu_brake*(W-L) + D + reverse_thrust)*G/W
    Sland = VTD**2/(2.0*decel)
    return Sland, decel

# ======================================================================
# V-n DIAGRAM
# ======================================================================
def vn_limits(V_array, W, S, rho, CLmax, CLmin, nmax, nmin):
    n_pos = np.minimum(0.5*rho*V_array**2*S*CLmax/W, nmax)
    n_neg = np.maximum(0.5*rho*V_array**2*S*CLmin/W, nmin)
    return n_pos, n_neg

# ======================================================================
# PAYLOAD - RANGE
# ======================================================================

# ======================================================================
# CSV / TEXT REPORT HELPERS
# ======================================================================
def write_summary_csv(fname, header, rows):
    with open(fname, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(r)

def write_text_report(fname, text):
    with open(fname, 'w') as f:
        f.write(text)

# ======================================================================
# PLOTTING  (all figures saved into ./plots , also shown non-blocking)
# ======================================================================
PLOT_DIR = 'plots'  # module output folder, set by run(); plot helpers save only (no interactive show)
PLOT_FILES = []     # files written in the current plotting batch

def _save_and_show(fig, fname):
    path = Path(PLOT_DIR) / Path(fname).name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    PLOT_FILES.append(str(path.resolve()))
    return str(path.resolve())

def plot_drag_polar(CL_arr, CD0, K, tag):
    CD_arr = drag_polar_CD(CL_arr, CD0, K)
    fig, ax = plt.subplots()
    ax.plot(CD_arr, CL_arr, 'b-')
    ax.set_xlabel('Drag Coefficient, CD'); ax.set_ylabel('Lift Coefficient, CL')
    ax.set_title('Drag Polar'); ax.grid(True)
    _save_and_show(fig, 'plots/'+tag+'_01_drag_polar.png')

def plot_drag_vs_V(V_arr, D_arr, tag):
    fig, ax = plt.subplots()
    ax.plot(V_arr, D_arr, 'r-')
    ax.set_xlabel('True airspeed, V (m/s)'); ax.set_ylabel('Total Drag, D (N)')
    ax.set_title('Total Drag vs Airspeed'); ax.grid(True)
    _save_and_show(fig, 'plots/'+tag+'_02_drag_vs_V.png')

def plot_thrust_vs_V(V_arr, T_avail_arr, D_arr, tag):
    fig, ax = plt.subplots()
    ax.plot(V_arr, T_avail_arr, label='Thrust Available')
    ax.plot(V_arr, D_arr, label='Thrust Required (=Drag)')
    ax.set_xlabel('True airspeed, V (m/s)'); ax.set_ylabel('Thrust (N)')
    ax.set_title('Thrust Required & Available'); ax.legend(); ax.grid(True)
    _save_and_show(fig, 'plots/'+tag+'_03_thrust_vs_V.png')

def plot_power_vs_V(V_arr, P_avail_arr, P_req_arr, tag):
    fig, ax = plt.subplots()
    ax.plot(V_arr, P_avail_arr/1000.0, label='Power Available')
    ax.plot(V_arr, P_req_arr/1000.0, label='Power Required')
    ax.set_xlabel('True airspeed, V (m/s)'); ax.set_ylabel('Power (kW)')
    ax.set_title('Power Required & Available'); ax.legend(); ax.grid(True)
    _save_and_show(fig, 'plots/'+tag+'_04_power_vs_V.png')

def plot_ROC_vs_V_alt(V_arr, ROC_list, alt_labels, tag):
    fig, ax = plt.subplots()
    for i in range(len(ROC_list)):
        ax.plot(V_arr, ROC_list[i], label=alt_labels[i])
    ax.set_xlabel('True airspeed, V (m/s)'); ax.set_ylabel('Rate of Climb (m/s)')
    ax.set_title('ROC vs Airspeed & Altitude'); ax.legend(); ax.grid(True)
    _save_and_show(fig, 'plots/'+tag+'_05_ROC_vs_V_alt.png')

def plot_vn_diagram(V_arr, n_pos, n_neg, nmax, nmin, tag):
    fig, ax = plt.subplots()
    ax.plot(V_arr, n_pos, 'b', label='Positive Stall Limit')
    ax.plot(V_arr, n_neg, 'r', label='Negative Stall Limit')
    ax.axhline(nmax, color='b', linestyle='--', label='+n Structural Limit')
    ax.axhline(nmin, color='r', linestyle='--', label='-n Structural Limit')
    ax.set_xlabel('True airspeed, V (m/s)'); ax.set_ylabel('Load Factor, n')
    ax.set_title('V-n Diagram'); ax.legend(); ax.grid(True)
    _save_and_show(fig, 'plots/'+tag+'_06_Vn_diagram.png')

def plot_turn_performance(V_arr, rate_list, radius_list, bank_labels, tag):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for i in range(len(rate_list)):
        ax1.plot(V_arr, np.degrees(rate_list[i]), label=bank_labels[i])
        ax2.plot(V_arr, radius_list[i], label=bank_labels[i])
    ax1.set_xlabel('Airspeed (m/s)'); ax1.set_ylabel('Turn Rate (deg/s)'); ax1.legend(); ax1.grid(True)
    ax2.set_xlabel('Airspeed (m/s)'); ax2.set_ylabel('Turn Radius (m)'); ax2.legend(); ax2.grid(True)
    fig.suptitle('Steady level turn')
    _save_and_show(fig, 'plots/'+tag+'_08_turn_performance.png')

def plot_hodograph_Ps(Vh_arr, ROC_arr, V_grid, h_grid, Ps_grid, tag):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(Vh_arr, ROC_arr, 'k-')
    ax1.set_xlabel('Horizontal Speed (m/s)'); ax1.set_ylabel('Vertical Speed, ROC (m/s)')
    ax1.set_title('Velocity Hodograph'); ax1.grid(True)
    cs = ax2.contourf(V_grid, h_grid, Ps_grid, levels=20, cmap='viridis')
    fig.colorbar(cs, ax=ax2, label='Ps (m/s)')
    ax2.set_xlabel('Airspeed (m/s)'); ax2.set_ylabel('Altitude (m)'); ax2.set_title('Specific Excess Power, Ps')
    fig.suptitle('Velocity hodograph and specific excess power')
    _save_and_show(fig, 'plots/'+tag+'_09_hodograph_Ps.png')

def plot_SAR_vs_V(V_arr, SAR_arr, tag):
    fig, ax = plt.subplots()
    ax.plot(V_arr, SAR_arr, 'm-')
    ax.set_xlabel('True airspeed, V (m/s)'); ax.set_ylabel('SAR (km per kg fuel, or km per kWh)')
    ax.set_title('Specific Air Range vs Airspeed'); ax.grid(True)
    _save_and_show(fig, 'plots/'+tag+'_10_SAR_vs_V.png')

def plot_takeoff_landing_vs_W_alt(W_arr, TO_arr_W, LD_arr_W, h_arr, TO_arr_h, LD_arr_h, tag):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(W_arr, TO_arr_W, label='Takeoff Ground Roll')
    ax1.plot(W_arr, LD_arr_W, label='Landing Ground Roll')
    ax1.set_xlabel('Weight (N)'); ax1.set_ylabel('Distance (m)'); ax1.legend(); ax1.grid(True)
    ax2.plot(h_arr, TO_arr_h, label='Takeoff Ground Roll')
    ax2.plot(h_arr, LD_arr_h, label='Landing Ground Roll')
    ax2.set_xlabel('Density Altitude (m)'); ax2.set_ylabel('Distance (m)'); ax2.legend(); ax2.grid(True)
    fig.suptitle('Takeoff/Landing Distance vs Weight & Altitude')
    _save_and_show(fig, 'plots/'+tag+'_11_TO_LD_vs_W_alt.png')


# ======================================================================
# WORKBENCH CONTRACT LAYER (module integration)
# ======================================================================
from dataclasses import dataclass, field
import copy as _copy
import math
from TAIR import dataclass_inputs, ReportPayload, ReportSection, ReportTable, ReportAsset, ReportAlert

MODULE_ID = 'aircraft_performance'
META = {'id': MODULE_ID, 'name': 'Aircraft Performance', 'version': '0.5.0', 'capability': 'point-performance', 'status': 'experimental', 'priority': 0}
DESCRIPTION = 'Point performance for five engine types: takeoff, climb, cruise (Breguet), turn, pull-up, descent and landing, with V-n, hodograph and sweep charts.'
METHODOLOGY = 'ISA atmosphere, parabolic drag polar, engine-type thrust/power lapse, ground roll, obstacle takeoff, climb, Breguet range and endurance, turn, pull-up, unpowered glide and landing. The automatic true-airspeed range brackets level-flight force balance above stall. Ceilings come from descending max-ROC threshold crossings independent of the display grid.'
LIMITATIONS = ['Syntax/software integration review, not scientific validation.', 'The two-layer ISA model and automatic ceiling search stop at 20,000 m. An unbracketed ceiling is unavailable, never assigned to the scan edge.', 'Speed sweeps and force balances use true airspeed. Extended plot curves are not an operating envelope.', 'The saved grid point counts are retained; saved manual sweep bounds and stall fraction are archival and do not drive automatic sweeps.', 'The shipped aircraft_case.json turboprop example remains invalid (zero shaft power).', 'Canonical mappings, axes and datum TO BE CONFIRMED.']
ASSUMPTIONS = ['ISA standard atmosphere.', 'Weight schedule: selected loadings retain 10% of the initial fuel at landing and for range estimates. Capacity-only cases retain the legacy weight schedule; electric weight constant, landing weight W_TO.', 'Obstacle height is in feet (new-study default 35 ft; saved and demo inputs are retained).', 'Source default parameters and preset cases retained.']
REFERENCES = ['Source claims no references. Breguet and ISA names are methodology labels, not verified citations.']
DEPENDENCIES = ['numpy', 'matplotlib']
ALIASES = {}
REPORT_SPEC = {'sections': ['Performance summary', 'Case details', 'Mission segments', 'Inputs', 'Plots', 'Report files', 'Method and limitations'], 'renderer': 'shared rep_core'}


FT2M = 0.3048
ENGINE_TYPES = ['turbojet', 'turbofan', 'turboprop', 'propeller', 'electric']
_JET_TYPES = ('turbojet', 'turbofan')
_PROP_TYPES = ('turboprop', 'propeller')

CASE_FIELDS = [
    ('ac_name', 'Aircraft name', '-'), ('engine_type', 'Engine type', '-'),
    ('W_TO', 'Takeoff weight W_TO', 'N'), ('OEW', 'Operating empty weight', 'N'), ('PLmax', 'Max payload weight', 'N'), ('FUELmax', 'Max fuel weight', 'N'),
    ('W_payload', 'Loaded payload weight', 'N'), ('W_fuel_initial', 'Initial fuel weight', 'N'), ('W_TO_limit', 'Design takeoff weight limit', 'N'), ('S', 'Wing area S', 'm^2'), ('CD0', 'Zero-lift drag CD0', '-'), ('K_induced', 'Induced drag factor K', '-'),
    ('CLmax_clean', 'CLmax clean', '-'), ('CLmax_TO', 'CLmax takeoff', '-'), ('CLmax_LD', 'CLmax landing', '-'), ('CLmin', 'CLmin (negative)', '-'),
    ('CL_ground_TO', 'CL ground takeoff', '-'), ('CL_ground_LD', 'CL ground landing', '-'),
    ('nmax', 'Max load factor n+', '-'), ('nmin', 'Min load factor n-', '-'),
    ('T0_SL', 'Sea-level static thrust', 'N'), ('P0_SL', 'Sea-level shaft/motor power', 'W'), ('eta_p', 'Prop/drive efficiency', '-'),
    ('ct', 'Thrust SFC ct (weight-specific, per hour: N fuel weight per N thrust per hour)', '1/h'), ('cp_SI', 'Power SFC cp', 'kg/(W*s)'),
    ('battery_mass', 'Battery mass', 'kg'), ('specific_energy_Whkg', 'Battery specific energy', 'Wh/kg'), ('DoD_usable', 'Usable depth of discharge', '-'),
    ('solar_power_W', 'Mean PV power on bus (electric, 0=none)', 'W'), ('solar_window_h', 'PV window from takeoff (0=whole flight)', 'h'), ('avionics_power_W', 'Avionics load (electric)', 'W'), ('battery_discharge_eff', 'Battery discharge efficiency (electric)', '-'), ('usable_battery_Wh', 'Usable battery energy override (electric, 0=derive)', 'Wh'),
    ('mu_ground', 'Rolling friction', '-'), ('mu_brake', 'Braking friction', '-'), ('reverse_thrust', 'Reverse thrust', 'N'),
    ('h_cr', 'Cruise altitude', 'm'), ('V_cr_ms', 'Cruise speed (true airspeed; Mach is derived internally)', 'm/s'),
    ('h_ceilmax', 'Max ceiling scan altitude', 'm'), ('n_pullup', 'Pull-up load factor', '-'),
    ('h_obs_ft', 'Obstacle height', 'ft'), ('gamma_app_deg', 'Approach slope', 'deg'), ('phi_rep_deg', 'Representative bank angle', 'deg'),
    ('V_min', 'Min speed (explicit grid mode)', 'm/s'), ('V_max', 'Max speed', 'm/s'),
    ('segments', 'Mission segments', '-'),
]
_LABEL_FIX = {'W_TO': 'Takeoff weight', 'S': 'Wing area', 'CD0': 'Zero-lift drag coefficient', 'K_induced': 'Induced drag factor', 'CLmax_clean': 'Maximum lift coefficient, clean', 'CLmax_TO': 'Maximum lift coefficient, takeoff', 'CLmax_LD': 'Maximum lift coefficient, landing', 'CLmin': 'Minimum lift coefficient (negative)', 'CL_ground_TO': 'Ground lift coefficient, takeoff', 'CL_ground_LD': 'Ground lift coefficient, landing', 'nmax': 'Maximum load factor', 'nmin': 'Minimum load factor', 'ct': 'Thrust specific fuel consumption', 'cp_SI': 'Power specific fuel consumption', 'eta_p': 'Propeller or drive efficiency', 'solar_power_W': 'Mean solar power on bus (0 = none)', 'solar_window_h': 'Solar window from takeoff (0 = whole flight)', 'V_min': 'Minimum speed', 'V_max': 'Maximum speed', 'h_cr': 'Cruise altitude', 'V_cr_ms': 'Cruise speed', 'PLmax': 'Maximum payload weight', 'FUELmax': 'Maximum fuel weight', 'segments': 'Mission segments', 'battery_discharge_eff': 'Battery discharge efficiency', 'avionics_power_W': 'Avionics load', 'OEW': 'Operating empty weight'}
CASE_FIELDS = [(k, _LABEL_FIX.get(k, label), unit) for k, label, unit in CASE_FIELDS]
_OPTIONAL_CASE_FIELDS = ('solar_power_W', 'solar_window_h', 'avionics_power_W', 'battery_discharge_eff', 'usable_battery_Wh')

# Analysis selection: each case carries five checkboxes an_takeoff, an_steady, an_unsteady,
# an_landing, an_mission. An unchecked group's inputs are NOT required and its computed
# quantities come back null; a field the user did fill keeps its value and is still used.
# Fields not listed here (aircraft, weights, drag polar, engine, obstacle height, speed-grid
# bounds) are always required. h_obs_ft serves both takeoff and landing.
ANALYSIS_GROUPS = {
    'takeoff': ('Takeoff', ['CLmax_TO', 'CL_ground_TO', 'mu_ground']),
    'landing': ('Landing', ['CLmax_LD', 'CL_ground_LD', 'mu_brake', 'reverse_thrust', 'gamma_app_deg']),
    'steady': ('Steady flight (climb, ceilings, cruise, turn, glide)', ['h_cr', 'V_cr_ms', 'phi_rep_deg']),
    'unsteady': ('Unsteady manoeuvre (pull-up, V-n envelope)', ['n_pullup', 'nmax', 'nmin', 'CLmin']),
    'mission': ('Mission segments', ['segments']),
}
_FIELD_ENGINES = {
    **dict.fromkeys(('T0_SL', 'ct'), _JET_TYPES),
    **dict.fromkeys(('P0_SL', 'eta_p'), _PROP_TYPES + ('electric',)),
    'cp_SI': _PROP_TYPES,
    'FUELmax': _JET_TYPES + _PROP_TYPES,
    **dict.fromkeys(('battery_mass', 'specific_energy_Whkg', 'DoD_usable') + _OPTIONAL_CASE_FIELDS, ('electric',)),
}
_OBSTACLE_HEIGHT_DEFAULT_FT = 35.0
_LEGACY_SWEEP_FIELDS = ('V_min', 'V_max', 'h_ceilmax')
_OPTIONAL_CASE_FIELDS += ('W_payload', 'W_fuel_initial', 'W_TO_limit')
for _field in ('W_payload', 'W_fuel_initial', 'W_TO_limit'):
    _FIELD_ENGINES[_field] = tuple(ENGINE_TYPES)

_NUMERIC_CASE_FIELDS = [k for k, label, unit in CASE_FIELDS if k not in ('ac_name', 'engine_type', 'segments', 'h_obs_ft') + _OPTIONAL_CASE_FIELDS + _LEGACY_SWEEP_FIELDS]

SETTINGS_DEFAULTS = {
    'stall_fraction': 0.85,                # legacy saved setting; automatic sweeps use _SPEED_LOW_FACTOR
    'n_speed_points': 140,                 # source main speed grid
    'n_ceiling_points': 60,                # source main ceiling grid; source GUI used 50
    'n_hodograph_points': 40,              # source main hodograph altitude rows (chart only, hidden)
    'n_sweep_points': 15,                  # source main weight/altitude sweeps (chart only, hidden)
    'phi_chart_deg': [30.0, 45.0, 60.0],   # source main turn chart bank angles (chart only, hidden)
    'h_sweep_max_m': 3000.0,               # last-resort altitude-sweep span; the sweep normally spans 120% of the computed absolute ceiling
    'w_sweep_min_frac': 0.8,               # source main weight sweep lower fraction (chart only, hidden)
    'cl_polar_min_jet': -0.4,              # source main drag-polar lower CL for jets
    'cl_polar_min_other': -0.3,            # source main drag-polar lower CL for prop/electric
}

# Source GUI presets (Performance_II/aircraft_performance_GUI.py), one aircraft per engine type.
PRESETS = {'Turbojet_Trainer': {'ac_name': 'Turbojet_Trainer', 'engine_type': 'turbojet', 'W_TO': 52974.0, 'OEW': 31872.0, 'PLmax': 5394.0, 'FUELmax': 15690.0, 'S': 15.8, 'CD0': 0.024, 'K_induced': 0.11, 'CLmax_clean': 1.2, 'CLmax_TO': 1.6, 'CLmax_LD': 1.8, 'CLmin': -1.0, 'CL_ground_TO': 0.5, 'CL_ground_LD': 0.3, 'nmax': 7.33, 'nmin': -3.0, 'T0_SL': 23000.0, 'P0_SL': 0.0, 'eta_p': 0.0, 'ct': 1.0, 'cp_SI': 0.0, 'battery_mass': 0.0, 'specific_energy_Whkg': 0.0, 'DoD_usable': 0.8, 'mu_ground': 0.02, 'mu_brake': 0.4, 'reverse_thrust': 6900.0, 'h_cr': 11000.0, 'V_cr_ms': 236.0, 'h_ceilmax': 16000.0, 'n_pullup': 4.0, 'h_obs_ft': 50.0, 'gamma_app_deg': 3.0, 'phi_rep_deg': 45.0, 'V_min': 40.0, 'V_max': 320.0, 'segments': [{'type': 'Takeoff', 'alt_m': 0.0, 'speed_ms': 85.0, 'duration_min': 2.0}, {'type': 'Climb', 'alt_m': 11000.0, 'speed_ms': 180.0, 'duration_min': 12.0}, {'type': 'Cruise', 'alt_m': 11000.0, 'speed_ms': 236.0, 'duration_min': 60.0}, {'type': 'Descent', 'alt_m': 0.0, 'speed_ms': 140.0, 'duration_min': 10.0}, {'type': 'Landing', 'alt_m': 0.0, 'speed_ms': 75.0, 'duration_min': 3.0}]}, 'Turbofan_BusinessJet': {'ac_name': 'Turbofan_BusinessJet', 'engine_type': 'turbofan', 'W_TO': 90000.0, 'OEW': 54000.0, 'PLmax': 10800.0, 'FUELmax': 25200.0, 'S': 25.0, 'CD0': 0.02, 'K_induced': 0.052, 'CLmax_clean': 1.5, 'CLmax_TO': 1.8, 'CLmax_LD': 2.0, 'CLmin': -1.0, 'CL_ground_TO': 0.5, 'CL_ground_LD': 0.3, 'nmax': 3.8, 'nmin': -1.52, 'T0_SL': 19600.0, 'P0_SL': 0.0, 'eta_p': 0.0, 'ct': 0.65, 'cp_SI': 0.0, 'battery_mass': 0.0, 'specific_energy_Whkg': 0.0, 'DoD_usable': 0.8, 'mu_ground': 0.02, 'mu_brake': 0.4, 'reverse_thrust': 5880.0, 'h_cr': 12500.0, 'V_cr_ms': 221.0, 'h_ceilmax': 15000.0, 'n_pullup': 2.5, 'h_obs_ft': 50.0, 'gamma_app_deg': 3.0, 'phi_rep_deg': 45.0, 'V_min': 45.0, 'V_max': 300.0, 'segments': [{'type': 'Takeoff', 'alt_m': 0.0, 'speed_ms': 90.0, 'duration_min': 2.0}, {'type': 'Climb', 'alt_m': 12500.0, 'speed_ms': 175.0, 'duration_min': 18.0}, {'type': 'Cruise', 'alt_m': 12500.0, 'speed_ms': 221.0, 'duration_min': 150.0}, {'type': 'Descent', 'alt_m': 0.0, 'speed_ms': 145.0, 'duration_min': 15.0}, {'type': 'Landing', 'alt_m': 0.0, 'speed_ms': 80.0, 'duration_min': 3.0}]}, 'Turboprop_Regional': {'ac_name': 'Turboprop_Regional', 'engine_type': 'turboprop', 'W_TO': 66700.0, 'OEW': 42200.0, 'PLmax': 11800.0, 'FUELmax': 12700.0, 'S': 28.8, 'CD0': 0.026, 'K_induced': 0.045, 'CLmax_clean': 1.7, 'CLmax_TO': 2.0, 'CLmax_LD': 2.4, 'CLmin': -0.9, 'CL_ground_TO': 0.5, 'CL_ground_LD': 0.3, 'nmax': 3.6, 'nmin': -1.5, 'T0_SL': 0.0, 'P0_SL': 1500000.0, 'eta_p': 0.85, 'ct': 0.0, 'cp_SI': 8.33e-08, 'battery_mass': 0.0, 'specific_energy_Whkg': 0.0, 'DoD_usable': 0.8, 'mu_ground': 0.02, 'mu_brake': 0.4, 'reverse_thrust': 3000.0, 'h_cr': 7000.0, 'V_cr_ms': 125.0, 'h_ceilmax': 9500.0, 'n_pullup': 2.2, 'h_obs_ft': 50.0, 'gamma_app_deg': 3.0, 'phi_rep_deg': 45.0, 'V_min': 35.0, 'V_max': 220.0, 'segments': [{'type': 'Takeoff', 'alt_m': 0.0, 'speed_ms': 65.0, 'duration_min': 2.0}, {'type': 'Climb', 'alt_m': 7000.0, 'speed_ms': 110.0, 'duration_min': 14.0}, {'type': 'Cruise', 'alt_m': 7000.0, 'speed_ms': 125.0, 'duration_min': 120.0}, {'type': 'Descent', 'alt_m': 0.0, 'speed_ms': 100.0, 'duration_min': 12.0}, {'type': 'Landing', 'alt_m': 0.0, 'speed_ms': 58.0, 'duration_min': 3.0}]}, 'Propeller_GA_Single': {'ac_name': 'Propeller_GA_Single', 'engine_type': 'propeller', 'W_TO': 13730.0, 'OEW': 8800.0, 'PLmax': 3500.0, 'FUELmax': 1430.0, 'S': 16.2, 'CD0': 0.028, 'K_induced': 0.054, 'CLmax_clean': 1.4, 'CLmax_TO': 1.6, 'CLmax_LD': 2.1, 'CLmin': -0.8, 'CL_ground_TO': 0.4, 'CL_ground_LD': 0.3, 'nmax': 3.8, 'nmin': -1.52, 'T0_SL': 0.0, 'P0_SL': 186000.0, 'eta_p': 0.8, 'ct': 0.0, 'cp_SI': 9.44e-08, 'battery_mass': 0.0, 'specific_energy_Whkg': 0.0, 'DoD_usable': 0.8, 'mu_ground': 0.025, 'mu_brake': 0.35, 'reverse_thrust': 0.0, 'h_cr': 2500.0, 'V_cr_ms': 65.0, 'h_ceilmax': 6500.0, 'n_pullup': 2.5, 'h_obs_ft': 50.0, 'gamma_app_deg': 3.0, 'phi_rep_deg': 45.0, 'V_min': 25.0, 'V_max': 110.0, 'segments': [{'type': 'Takeoff', 'alt_m': 0.0, 'speed_ms': 42.0, 'duration_min': 2.0}, {'type': 'Climb', 'alt_m': 2500.0, 'speed_ms': 52.0, 'duration_min': 10.0}, {'type': 'Cruise', 'alt_m': 2500.0, 'speed_ms': 65.0, 'duration_min': 180.0}, {'type': 'Loiter', 'alt_m': 2500.0, 'speed_ms': 50.0, 'duration_min': 30.0}, {'type': 'Landing', 'alt_m': 0.0, 'speed_ms': 38.0, 'duration_min': 3.0}]}, 'Electric_LightAircraft': {'ac_name': 'Electric_LightAircraft', 'engine_type': 'electric', 'W_TO': 5884.0, 'OEW': 4217.0, 'PLmax': 1667.0, 'FUELmax': 0.0, 'S': 9.6, 'CD0': 0.025, 'K_induced': 0.045, 'CLmax_clean': 1.3, 'CLmax_TO': 1.5, 'CLmax_LD': 1.8, 'CLmin': -0.8, 'CL_ground_TO': 0.4, 'CL_ground_LD': 0.3, 'nmax': 3.8, 'nmin': -1.52, 'T0_SL': 0.0, 'P0_SL': 60000.0, 'eta_p': 0.8, 'ct': 0.0, 'cp_SI': 0.0, 'battery_mass': 140.0, 'specific_energy_Whkg': 200.0, 'DoD_usable': 0.8, 'mu_ground': 0.025, 'mu_brake': 0.35, 'reverse_thrust': 0.0, 'h_cr': 1500.0, 'V_cr_ms': 50.0, 'h_ceilmax': 4500.0, 'n_pullup': 2.0, 'h_obs_ft': 50.0, 'gamma_app_deg': 3.0, 'phi_rep_deg': 45.0, 'V_min': 22.0, 'V_max': 90.0, 'segments': [{'type': 'Takeoff', 'alt_m': 0.0, 'speed_ms': 38.0, 'duration_min': 2.0}, {'type': 'Climb', 'alt_m': 1500.0, 'speed_ms': 45.0, 'duration_min': 8.0}, {'type': 'Cruise', 'alt_m': 1500.0, 'speed_ms': 50.0, 'duration_min': 75.0}, {'type': 'Landing', 'alt_m': 0.0, 'speed_ms': 35.0, 'duration_min': 3.0}]}}

CSV_HEADER = ['Aircraft', 'EngineType', 'Vs_clean_ms', 'Vs_TO_ms', 'VR_ms', 'VLOF_ms', 'V2_ms',
              'TakeoffGroundRoll_m', 'TransitionObstacleDist_m', 'Vx_ms', 'Vy_ms', 'ROCmax_ms',
              'ClimbGradientMax_pct', 'TimeToClimb_min', 'ServiceCeiling_m', 'AbsoluteCeiling_m',
              'CruiseAlt_m', 'CruiseSpeed_ms', 'LDmax', 'Range_km', 'Endurance_hr', 'SAR',
              'TurnRate_degs', 'TurnRadius_m', 'LoadFactor_turn', 'CornerSpeed_ms', 'PullupRadius_m',
              'Ps_cruise_ms', 'GlideAngleUnpowered_deg', 'RODunpowered_ms', 'Vref_ms', 'VTD_ms',
              'LandingAirborne_m', 'LandingGroundRoll_m']


for _p in PRESETS.values():
    for _k, _v in SOLAR_DEFAULTS.items():
        _p.setdefault(_k, _v)
    for _g in ANALYSIS_GROUPS:
        _p.setdefault('an_' + _g, True)




def evaluate_case(case, settings, out_dir, scalars=None, grids=None, grid_index=None):
    """One aircraft case through the full source main pipeline; returns scalars, plot files and report lines."""
    eng = case['engine_type']
    jet = eng in _JET_TYPES
    electric = eng == 'electric'
    rho_SL, _, _, _, _ = isa_atmosphere(0.0)
    rho_cr, _, _, a_cr, _ = isa_atmosphere(case['h_cr'])
    V_cr = float(case['V_cr_ms'])   # speed is asked; cruise Mach is derived internally (V_cr / a_cr), never entered
    E_batt = (case['battery_mass'] * case['specific_energy_Whkg'] * 3600.0 * case['DoD_usable'] if not float(case.get('usable_battery_Wh', 0.0)) > 0 else float(case['usable_battery_Wh']) * 3600.0) if electric else 0.0
    initial = case.get('W_fuel_initial', case['FUELmax'])
    W_LD = case['W_TO'] if electric else (case['W_TO'] - 0.9 * initial if 'W_fuel_initial' in case else case['OEW'] + case['PLmax'] + 0.1 * initial)
    Wi, Wf = case['W_TO'], case['W_TO'] - (0.9 * initial if 'W_fuel_initial' in case else initial)

    # Scalars and grid curves come from the case-axis broadcast kernels (one pass per run
    # over all cases, grouped by engine type); the single-case fallback uses the same
    # kernels and equations on a one-case batch.
    if scalars is None:
        scalars_arr = case_scalars_batch([case], settings)
        scalars = {k: float(v[0]) for k, v in scalars_arr.items()}
    else:
        scalars_arr = {k: np.array([v], dtype=float) for k, v in scalars.items()}
    if grids is None:
        grids = case_grids_batch([case], settings, scalars_arr)
        gi = 0
    else:
        gi = grid_index
    Sg = scalars['Sg']; Vs_TO = scalars['Vs_TO']; VR = scalars['VR']; VLOF = scalars['VLOF']; V2 = scalars['V2']; Sa = scalars['Sa']
    steady = bool(case.get('an_steady', True))
    has_speed_sweep = bool(np.isfinite(grids['V_grid'][gi]).all())
    Vs_clean = scalars['Vs_clean']; CLstar = scalars['CLstar']; LDmax = scalars['LDmax']; Vopt = scalars['Vopt']
    Range = scalars['Range']; Endur = scalars['Endur']; Endur_Vcr = scalars['Endur_Vcr']; Dcr = scalars['Dcr']; CLcr = scalars['CLcr']; CDcr = scalars['CDcr']
    Tavail_cr = scalars['Tavail_cr']; SAR = scalars['SAR']; omega = scalars['omega']; Rturn = scalars['Rturn']; nturn = scalars['nturn']
    Vcorner = scalars['Vcorner']; Rpullup = scalars['Rpullup']; Ps_cr = scalars['Ps_cr']; Vs_LD = scalars['Vs_LD']
    Vref = scalars['Vref']; VTD = scalars['VTD']; gamma_unpwr = scalars['gamma_unpwr']; ROD_unpwr = scalars['ROD_unpwr']
    Sa_land = scalars['Sa_land']; Sland = scalars['Sland']; decel_land = scalars['decel_land']
    aavg_to = scalars['aavg_to']; Tto = scalars['Tto']

    # Climb grids and the scalars derived from them: rows of the batched case-axis kernel
    # (bit-identical to the per-case calls, whose grid semantics are preserved).
    V_array = grids['V_grid'][gi]
    Vx = float(grids['Vx'][gi]); Vy = float(grids['Vy'][gi])
    ROCmax = float(grids['ROCmax'][gi]); gradmax = float(grids['gradmax'][gi])
    h_array = grids['h_grid'][gi]
    ServiceCeil = float(grids['ServiceCeil'][gi]); AbsCeil = float(grids['AbsCeil'][gi])
    roc_cr_best = float(_best_roc(case, case['h_cr'])) if steady else float('nan')
    t_climb = time_to_climb(0.0, case['h_cr'], ROCmax, roc_cr_best) if min(ROCmax, roc_cr_best) > 0 and math.isfinite(roc_cr_best) else float('nan')

    # GUI mission-segment workflow: simple duration/distance aggregates
    segs = case.get('segments') or []
    seg_t_min = float(sum(s['duration_min'] for s in segs))
    seg_d_km = float(sum(s['speed_ms'] * s['duration_min'] * 60.0 / 1000.0 for s in segs))

    summary_row = [case['ac_name'], eng, Vs_clean, Vs_TO, VR, VLOF, V2, Sg, Sa, Vx, Vy, ROCmax, gradmax, t_climb / 60.0,
                   ServiceCeil, AbsCeil, case['h_cr'], V_cr, LDmax, Range / 1000.0, Endur / 3600.0, SAR, np.degrees(omega),
                   Rturn, nturn, Vcorner, Rpullup, Ps_cr, np.degrees(gamma_unpwr), ROD_unpwr, Vref, VTD, Sa_land, Sland]

    sar_unit = 'km per kWh' if electric else 'km per kg fuel'
    lines = ['AIRCRAFT: ' + case['ac_name'] + '  (engine type: ' + eng + ')', '-' * 70]
    if electric:
        lines.append('Battery : usable energy=%.2f kWh (mass=%.0f kg, %.0f Wh/kg, %.0f%% usable)' % (E_batt / 3.6e6, case['battery_mass'], case['specific_energy_Whkg'], case['DoD_usable'] * 100.0))
    solar_on = electric and (float(case.get('solar_power_W', 0.0)) > 0 or float(case.get('avionics_power_W', 0.0)) > 0 or float(case.get('battery_discharge_eff', 1.0)) != 1.0)
    sustained = bool(solar_on and (not np.isfinite(Endur) or not np.isfinite(Range)))
    P_bus_cr = float(Dcr * V_cr / case['eta_p'] + float(case.get('avionics_power_W', 0.0))) if electric else 0.0
    elasticity = float('nan'); cruise_dist_km = float('nan')
    if electric:
        cruise_dist_km = float(V_cr * Endur / 1000.0) if np.isfinite(Endur) else float('nan')
        if solar_on and np.isfinite(Endur) and Endur > 0:
            _ps = float(case.get('solar_power_W', 0.0)); _w = float(case.get('solar_window_h', 0.0)) * 3600.0; _ed = float(case.get('battery_discharge_eff', 1.0))
            _t1 = float(electric_solar_endurance(E_batt, 1.01 * P_bus_cr, _ps, _w, _ed))
            elasticity = float((_t1 / Endur - 1.0) / 0.01) if np.isfinite(_t1) else float('nan')   # relative endurance change per +1 relative change of bus demand (about -1 without PV)
    if solar_on:
        lines.append('Solar   : PV bus power=%.1f W for %s | avionics=%.1f W | battery discharge eff=%.3f | endurance %s' % (
            case.get('solar_power_W', 0.0), ('the whole flight' if case.get('solar_window_h', 0.0) <= 0 else '%.2f h from takeoff' % case['solar_window_h']),
            case.get('avionics_power_W', 0.0), case.get('battery_discharge_eff', 1.0),
            'is NOT battery-limited at the speed(s) where the PV covers the demand (endurance at cruise speed and/or range at best-L/D speed is unlimited; shown as NaN / null)' if sustained else 'and range include PV (range at best-L/D speed, endurance at cruise speed)'))
    if solar_on:
        lines.append('Solar sensitivity: endurance changes by %s %% per +1 %% bus demand (near-sustained flight makes the mean-PV result unreliable); cruise distance at V_cr = %s km (range above is at best-L/D speed)' % (
            ('%.1f' % elasticity) if np.isfinite(elasticity) else 'n/a (sustained)', ('%.1f' % cruise_dist_km) if np.isfinite(cruise_dist_km) else 'unlimited in this model'))
    if segs:
        lines.append('Mission : %d segments | %.1f min | %.1f km' % (len(segs), seg_t_min, seg_d_km))
    lines.extend([
        'Takeoff : Vs=%.1f m/s | VR=%.1f | VLOF=%.1f | V2=%.1f m/s | Ground roll=%.1f m | Obstacle(%.0fft) dist=%.1f m' % (Vs_TO, VR, VLOF, V2, Sg, case['h_obs_ft'], Sa),
        'Climb   : Vx=%.1f m/s | Vy=%.1f m/s | ROCmax=%.2f m/s | Gradient=%.1f%% | Time to cruise alt=%.1f min | Service ceiling=%.0f m | Absolute ceiling=%.0f m' % (Vx, Vy, ROCmax, gradmax, t_climb / 60.0, ServiceCeil, AbsCeil),
        'Cruise  : Alt=%.0f m | V=%.1f m/s | LDmax=%.2f | Range=%.0f km | Endurance=%.2f hr | SAR=%.3f %s' % (case['h_cr'], V_cr, LDmax, Range / 1000.0, Endur / 3600.0, SAR, sar_unit),
        'Turn    : rate=%.2f deg/s | radius=%.0f m | n=%.2f (bank %.0f deg) | Corner speed=%.1f m/s' % (np.degrees(omega), Rturn, nturn, case['phi_rep_deg'], Vcorner),
        'Pull-up : radius=%.0f m at n=%.1f | Ps(cruise)=%.2f m/s' % (Rpullup, case['n_pullup'], Ps_cr),
        'Landing : Vref=%.1f m/s | VTD=%.1f m/s | Airborne dist=%.1f m | Ground roll=%.1f m | Glide angle(unpwr)=%.1f deg' % (Vref, VTD, Sa_land, Sland, np.degrees(gamma_unpwr)), ''])

    # Plots: the eleven source main charts per case (files only, never plt.show)
    global PLOT_DIR, PLOT_FILES
    PLOT_DIR = str(out_dir)
    PLOT_FILES = []
    cl_min_plot = settings['cl_polar_min_jet'] if jet else settings['cl_polar_min_other']
    tag = 'performance'
    plot_drag_polar(np.linspace(cl_min_plot, case['CLmax_clean'] + 0.2, 100), case['CD0'], case['K_induced'], tag)
    # All curve arrays are rows of the batched case-axis kernel (same elementwise calls,
    # bit-identical to the per-case source pipeline they replace).
    if has_speed_sweep:
        if steady:
            D_arr = grids['D_arr'][gi]
            plot_drag_vs_V(V_array, D_arr, tag)
            plot_thrust_vs_V(V_array, grids['Tavail_arr'][gi], D_arr, tag)
            plot_power_vs_V(V_array, grids['Pavail_arr'][gi], D_arr * V_array, tag)
            ROC_SL = grids['ROC_SL'][gi]
            plot_ROC_vs_V_alt(V_array, [ROC_SL, grids['ROC_mid'][gi], grids['ROC_cr'][gi]], ['Sea Level', 'Mid Altitude', 'Cruise Altitude'], tag)
            plot_turn_performance(V_array, list(grids['turn_rates'][gi]), list(grids['turn_radii'][gi]), [str(int(p)) + ' deg bank' for p in settings['phi_chart_deg']], tag)
            Vgrid, hgrid = np.meshgrid(V_array, grids['h_hodo'][gi])
            plot_hodograph_Ps(grids['Vh_hodo'][gi], ROC_SL, Vgrid, hgrid, grids['Ps_grid'][gi], tag)
            plot_SAR_vs_V(V_array, grids['SAR_arr'][gi], tag)
    if case.get('an_unsteady', True) and np.isfinite(grids['V_grid_SL'][gi]).all():
        plot_vn_diagram(grids['V_grid_SL'][gi], grids['npos'][gi], grids['nneg'][gi], case['nmax'], case['nmin'], tag)
    # Weight/altitude sweeps: rows of the same batched elementwise kernels.
    W_sweep = grids['W_sweep'][gi]
    TOlist_W = grids['TOlist_W'][gi]
    LDlist_W = grids['LDlist_W'][gi]
    h_sweep = grids['h_sweep']
    TOlist_h = grids['TOlist_h'][gi]
    LDlist_h = grids['LDlist_h'][gi]
    if case.get('an_takeoff', True) or case.get('an_landing', True):
        plot_takeoff_landing_vs_W_alt(W_sweep, TOlist_W, LDlist_W, h_sweep, TOlist_h, LDlist_h, tag)
    plot_files = list(PLOT_FILES)
    PLOT_FILES = []

    extras = {'a_avg_takeoff_m_s2': float(aavg_to), 'thrust_at_takeoff_N': float(Tto),
              'W_LD_N': float(W_LD), 'CL_star': float(CLstar), 'V_opt_ms': float(Vopt),
              'CL_cruise': float(CLcr), 'CD_cruise': float(CDcr), 'T_available_cruise_N': float(Tavail_cr),
              'decel_landing_m_s2': float(decel_land), 'mission_duration_min': seg_t_min, 'mission_distance_km': seg_d_km}
    if electric:   # engine-specific result rows appear only when that engine type is actually in use (never as 0/NaN for other engines)
        extras.update({'endurance_demand_elasticity': elasticity, 'cruise_distance_km_at_Vcr': cruise_dist_km,
                       'electric_bus_power_cruise_W': P_bus_cr, 'usable_battery_energy_Wh': float(E_batt / 3600.0),
                       'solar_sustained_flight': float(sustained), 'E_batt_J': float(E_batt)})
    active_speed = steady or bool(case.get('an_unsteady', True))
    V_max_level = float(grids['V_max_level'][gi]) if active_speed else float('nan')
    specific_energy_m = float(case['h_cr']) + float(V_cr) ** 2 / (2.0 * G)   # specific energy (energy height) at the cruise condition
    return {'ac_name': case['ac_name'], 'engine_type': eng, 'summary_row': summary_row, 'extras': extras,
            'segments': segs, 'report_lines': lines, 'plot_files': plot_files,
            'V_cr_ms': float(V_cr), 'LDmax': float(LDmax), 'service_ceiling_m': float(ServiceCeil),
            'range_km': float(Range / 1000.0), 'endurance_hr': float(Endur / 3600.0), 'ROCmax_ms': float(ROCmax),
            'Vs_clean_ms': float(Vs_clean),
            'Vs_TO_ms': float(Vs_TO) if bool(case.get('an_takeoff', True)) and math.isfinite(Vs_TO) and Vs_TO > 0 else None,
            'takeoff_ground_roll_m': float(Sg), 'landing_ground_roll_m': float(Sland),
            'VR_ms': float(VR), 'VLOF_ms': float(VLOF), 'V2_ms': float(V2),
            'V_max_level_ms': V_max_level, 'specific_energy_cruise_m': specific_energy_m,
            'V_min_level_ms': float(grids['V_min_level'][gi]) if active_speed else float('nan'), 'absolute_ceiling_m': AbsCeil,
            'speed_sweep_lower_ms': float(V_array[0]) if active_speed else float('nan'),
            'speed_sweep_upper_ms': float(V_array[-1]) if active_speed else float('nan'),
            'ceiling_scan_upper_m': float(h_array[-1]),
            'obstacle_height_ft': float(case.get('h_obs_ft', _OBSTACLE_HEIGHT_DEFAULT_FT)),
            'endurance_breguet_LD_at_Vcr_hr': float(Endur_Vcr / 3600.0),
            'turn_rate_deg_s': float(np.degrees(omega)), 'turn_radius_m': float(Rturn), 'turn_load_factor': float(nturn)}



def case_scalars_batch(cases, settings):
    """Case-axis broadcast kernel: every non-grid scalar of the source pipeline for all cases
    of one call, grouped by engine type (the engine branch is a string dispatch, so the case
    axis broadcasts within each group). Equations unchanged; grid quantities (Vx/Vy, ceilings,
    sweeps) are covered by case_grids_batch below."""
    n = len(cases)
    out = {key: np.empty(n) for key in ('Sg', 'Vs_TO', 'VR', 'VLOF', 'V2', 'Sa', 'Vs_clean', 'W_LD', 'E_batt', 'V_cr',
                                        'CLstar', 'LDmax', 'Vopt', 'Range', 'Endur', 'Endur_Vcr', 'Dcr', 'CLcr', 'CDcr', 'Tavail_cr', 'SAR',
                                        'omega', 'Rturn', 'nturn', 'Vcorner', 'Rpullup', 'Ps_cr', 'Vs_LD', 'Vref', 'VTD',
                                        'gamma_unpwr', 'ROD_unpwr', 'Sa_land', 'Sland', 'decel_land', 'aavg_to', 'Tto')}
    eng_types = [c['engine_type'] for c in cases]
    for eng in ENGINE_TYPES:
        idx = [i for i, e in enumerate(eng_types) if e == eng]
        if not idx:
            continue
        g = lambda key: np.array([cases[i][key] for i in idx], dtype=float)
        W_TO, OEW, PLmax, FUELmax, S = g('W_TO'), g('OEW'), g('PLmax'), g('FUELmax'), g('S')
        CD0, K = g('CD0'), g('K_induced')
        CLmax_TO, CLmax_LD, CLmax_clean, CLmin = g('CLmax_TO'), g('CLmax_LD'), g('CLmax_clean'), g('CLmin')
        CLg_TO, CLg_LD = g('CL_ground_TO'), g('CL_ground_LD')
        nmax, nmin = g('nmax'), g('nmin')
        T0_SL, P0_SL, eta_p, ct, cp_SI = g('T0_SL'), g('P0_SL'), g('eta_p'), g('ct'), g('cp_SI')
        mu_ground, mu_brake, reverse_thrust = g('mu_ground'), g('mu_brake'), g('reverse_thrust')
        h_cr, V_cr = g('h_cr'), g('V_cr_ms')
        n_pullup, h_obs_ft, gamma_app_deg, phi_rep_deg = g('n_pullup'), g('h_obs_ft'), g('gamma_app_deg'), g('phi_rep_deg')
        rho_SL = isa_atmosphere(0.0)[0]
        rho_cr, _, _, a_cr, _ = isa_atmosphere(h_cr)
        electric = eng == 'electric'
        E_batt = g('battery_mass') * g('specific_energy_Whkg') * 3600.0 * g('DoD_usable') if electric else np.zeros(len(idx))
        if electric:
            _ov = np.array([float(cases[i].get('usable_battery_Wh', 0.0)) for i in idx])
            E_batt = np.where(_ov > 0, _ov * 3600.0, E_batt)
        loaded = np.asarray(['W_fuel_initial' in cases[i] for i in idx])
        initial = np.asarray([cases[i].get('W_fuel_initial', cases[i]['FUELmax']) for i in idx], dtype=float)
        W_LD = W_TO if electric else np.where(loaded, W_TO - 0.9 * initial, OEW + PLmax + 0.1 * initial)
        Wi, Wf = W_TO, W_TO - np.where(loaded, 0.9 * initial, initial)
        h_obs = h_obs_ft * FT2M
        Sg, Vs_TO, VR, VLOF, V2, aavg_to, Tto = ground_roll_takeoff(eng, W_TO, S, rho_SL, CD0, K, CLmax_TO, CLg_TO, mu_ground, T0_SL, P0_SL, eta_p)
        Sa, VTR, gamma_to, htr = transition_obstacle_distance(eng, W_TO, S, rho_SL, CD0, K, T0_SL, P0_SL, eta_p, Vs_TO, h_obs)
        Vs_clean = stall_speed(W_TO, rho_SL, S, CLmax_clean)
        CLstar, LDmax, Vopt = optimal_cruise(CD0, K, W_TO, S, rho_cr)
        Dcr, CLcr, CDcr = drag_force(W_TO, rho_cr, V_cr, S, CD0, K)
        if electric:
            Range = breguet_range(eng, 0, 0, V_cr, LDmax, 0.0, 0.0, eta_p, E_batt, W_TO)
            Endur = endurance_calc(eng, 0, 0, V_cr, LDmax, 0.0, 0.0, eta_p, Dcr, E_batt)
            for k, j in enumerate(idx):
                sol = electric_solar_case(cases[j], E_batt[k], Dcr[k], V_cr[k], W_TO[k] / LDmax[k], Vopt[k], eta_p[k])
                if sol is not None:
                    Endur[k], Range[k] = (sol[0] if np.isfinite(sol[0]) else np.nan), (sol[1] if np.isfinite(sol[1]) else np.nan)
        else:
            Range = breguet_range(eng, Wi, Wf, V_cr, LDmax, ct, cp_SI, eta_p)
            Endur = endurance_calc(eng, Wi, Wf, V_cr, LDmax, ct, cp_SI, eta_p)
        Endur_Vcr = Endur if electric else endurance_calc(eng, Wi, Wf, V_cr, W_TO / Dcr, ct, cp_SI, eta_p)   # endurance with L/D evaluated at the preset cruise speed (Endur uses the best L/D)
        Tavail_cr = thrust_available(eng, V_cr, rho_cr, T0_SL, P0_SL, eta_p)
        SAR = specific_air_range(eng, V_cr, Dcr, eta_p, ct, cp_SI)
        phi_rep_rad = np.radians(phi_rep_deg)
        omega, Rturn, nturn = turn_rate(V_cr, phi_rep_rad), turn_radius(V_cr, phi_rep_rad), load_factor_bank(phi_rep_rad)
        Vcorner = corner_speed(W_TO, S, CLmax_clean, nmax, rho_SL)
        Rpullup = pullup_radius(V_cr, n_pullup)
        Ps_cr = specific_excess_power(eng, W_TO, S, rho_cr, CD0, K, V_cr, T0_SL, P0_SL, eta_p)
        Vs_LD = stall_speed(W_LD, rho_SL, S, CLmax_LD)
        Vref, VTD = approach_speed(Vs_LD), 1.15 * Vs_LD
        gamma_unpwr = glide_angle_unpowered(LDmax)
        ROD_unpwr = rate_of_descent(Vopt, gamma_unpwr)
        Sa_land = landing_airborne_distance(h_obs, np.radians(gamma_app_deg))
        Sland, decel_land = landing_ground_roll(W_LD, S, rho_SL, CD0, K, CLg_LD, mu_brake, reverse_thrust, VTD)
        vals = dict(Sg=Sg, Vs_TO=Vs_TO, VR=VR, VLOF=VLOF, V2=V2, Sa=Sa, Vs_clean=Vs_clean, W_LD=W_LD, E_batt=E_batt, V_cr=V_cr,
                    CLstar=CLstar, LDmax=LDmax, Vopt=Vopt, Range=Range, Endur=Endur, Endur_Vcr=Endur_Vcr, Dcr=Dcr, CLcr=CLcr, CDcr=CDcr,
                    Tavail_cr=Tavail_cr, SAR=SAR, omega=omega, Rturn=Rturn, nturn=nturn, Vcorner=Vcorner, Rpullup=Rpullup,
                    Ps_cr=Ps_cr, Vs_LD=Vs_LD, Vref=Vref, VTD=VTD, gamma_unpwr=gamma_unpwr, ROD_unpwr=ROD_unpwr,
                    Sa_land=Sa_land, Sland=Sland, decel_land=decel_land, aavg_to=aavg_to, Tto=Tto)
        for key, arr in vals.items():
            out[key][idx] = np.atleast_1d(arr)
    return out


def _linspace_rows(starts, stops, num):
    """Row-wise np.linspace with the same op order (step = (stop-start)/(num-1),
    y = arange*step + start, endpoint forced to stop), so rows match per-case
    np.linspace calls bit for bit."""
    t = np.arange(num, dtype=float)
    step = (stops - starts) / (num - 1)
    y = t[None, :] * step[:, None] + starts[:, None]
    y[:, -1] = stops
    return y


def case_grids_batch(cases, settings, scalars):
    """Case-axis broadcast kernel for every grid quantity of the source pipeline:
    per-case speed/altitude grids are stacked as (n_cases, n_points) rows (uniform
    lengths come from settings; ranges differ per case), then all curve arrays
    (drag/thrust/power/ROC/SAR/V-n/hodograph/turn/sweep) are computed
    in one engine-grouped call each. Equations unchanged; same elementwise kernels
    as the per-case path, so rows are bit-identical to per-case evaluation. The
    engine branch is a string dispatch, so the case axis broadcasts within each
    engine-type group. Payload-range curves are ragged across engine types (4
    points for fuel engines, 2 for electric); they are returned NaN-padded and the
    consumer drops the padding."""
    n = len(cases)
    nV = int(settings['n_speed_points'])
    nH = int(settings['n_ceiling_points'])
    nHodo = int(settings['n_hodograph_points'])
    ns = int(settings['n_sweep_points'])
    phi_rad = np.radians(np.array(settings['phi_chart_deg'], dtype=float))
    nP = len(phi_rad)
    out = {'V_grid': np.empty((n, nV)), 'h_grid': np.empty((n, nH)), 'h_hodo': np.empty((n, nHodo)),
           'Vx': np.empty(n), 'Vy': np.empty(n), 'ROCmax': np.empty(n), 'gradmax': np.empty(n),
           'ROCmax_h': np.empty((n, nH)), 'ServiceCeil': np.empty(n), 'AbsCeil': np.empty(n),
           'V_min_level': np.empty(n), 'V_max_level': np.empty(n),
           'D_arr': np.empty((n, nV)), 'Tavail_arr': np.empty((n, nV)), 'Pavail_arr': np.empty((n, nV)),
           'ROC_SL': np.empty((n, nV)), 'ROC_mid': np.empty((n, nV)), 'ROC_cr': np.empty((n, nV)),
           'SAR_arr': np.empty((n, nV)), 'npos': np.empty((n, nV)), 'nneg': np.empty((n, nV)),
           'turn_rates': np.empty((n, nP, nV)), 'turn_radii': np.empty((n, nP, nV)),
           'V_grid_SL': np.empty((n, nV)), 'Vh_hodo': np.empty((n, nV)), 'Ps_grid': np.empty((n, nHodo, nV)),
           'W_sweep': np.empty((n, ns)), 'TOlist_W': np.empty((n, ns)), 'LDlist_W': np.empty((n, ns)),
           'TOlist_h': np.empty((n, ns)), 'LDlist_h': np.empty((n, ns))}
    eng_types = [c['engine_type'] for c in cases]
    for eng in ENGINE_TYPES:
        idx = [i for i, e in enumerate(eng_types) if e == eng]
        if not idx:
            continue
        ixs = np.array(idx)
        G_n = len(idx)
        g = lambda key: np.array([cases[i][key] for i in idx], dtype=float)
        W_TO, OEW, PLmax, FUELmax, S = g('W_TO'), g('OEW'), g('PLmax'), g('FUELmax'), g('S')
        CD0, K = g('CD0'), g('K_induced')
        CLmax_clean, CLmin = g('CLmax_clean'), g('CLmin')
        CLmax_TO, CLmax_LD = g('CLmax_TO'), g('CLmax_LD')
        CLg_TO, CLg_LD = g('CL_ground_TO'), g('CL_ground_LD')
        nmax, nmin = g('nmax'), g('nmin')
        T0_SL, P0_SL, eta_p, ct, cp_SI = g('T0_SL'), g('P0_SL'), g('eta_p'), g('ct'), g('cp_SI')
        mu_ground, mu_brake, reverse_thrust = g('mu_ground'), g('mu_brake'), g('reverse_thrust')
        h_cr = g('h_cr')
        Vs_clean = np.asarray(scalars['Vs_clean'], dtype=float)[ixs]
        LDmax = np.asarray(scalars['LDmax'], dtype=float)[ixs]
        V_cr = np.asarray(scalars['V_cr'], dtype=float)[ixs]
        E_batt = np.asarray(scalars['E_batt'], dtype=float)[ixs]
        W_LD = np.asarray(scalars['W_LD'], dtype=float)[ixs]
        rho_SL = isa_atmosphere(0.0)[0]
        rho_cr = isa_atmosphere(h_cr)[0]
        rho_mid = isa_atmosphere(h_cr / 2.0)[0]
        steady = np.isfinite(h_cr)
        # Reference the automatic speed sweep to cruise density, like its drag,
        # thrust and power charts. Unsteady-only runs use a sea-level sweep.
        rho_ref = np.where(steady, rho_cr, rho_SL)
        V_min_level, V_max_level = np.array([_level_speed_limits(cases[i], rho_ref[j]) for j, i in enumerate(idx)]).T
        V_grid = _linspace_rows(_SPEED_LOW_FACTOR * V_min_level, _ENVELOPE_UPPER_FACTOR * V_max_level, nV)
        level_sl = np.array([_level_speed_limits(cases[i], rho_SL) for i in idx])
        V_grid_SL = _linspace_rows(_SPEED_LOW_FACTOR * level_sl[:, 0], _ENVELOPE_UPPER_FACTOR * level_sl[:, 1], nV)
        ServiceCeil, AbsCeil = np.array([_ceiling_crossings(cases[i]) if steady[j] else (np.nan, np.nan)
                                         for j, i in enumerate(idx)]).T
        h_top = np.where(np.isfinite(AbsCeil), np.minimum(_ENVELOPE_UPPER_FACTOR * AbsCeil, _CEILING_MODEL_TOP_M), _CEILING_MODEL_TOP_M)
        h_top = np.where(steady, h_top, np.nan)
        h_grid = _linspace_rows(np.zeros(G_n), h_top, nH)
        h_hodo = _linspace_rows(np.zeros(G_n), h_top, nHodo)
        # Search the sea-level climb envelope separately from the cruise plot grid.
        # Vy follows the exact max-ROC solution; Vx uses the bracketed sea-level mesh.
        ROC_SL, _, _ = rate_of_climb(eng, W_TO[:, None], S[:, None], rho_SL, CD0[:, None], K[:, None], V_grid, T0_SL[:, None], P0_SL[:, None], eta_p[:, None])
        climb_v = _linspace_rows(level_sl[:, 0], level_sl[:, 1], max(128, nV))
        climb_roc, _, _ = rate_of_climb(eng, W_TO[:, None], S[:, None], rho_SL, CD0[:, None], K[:, None], climb_v, T0_SL[:, None], P0_SL[:, None], eta_p[:, None])
        _, gradient = climb_angle_gradient(climb_roc, climb_v)
        ix = np.argmax(np.where(np.isfinite(gradient), gradient, -np.inf), axis=1)
        r = np.arange(G_n)
        Vx = np.where(steady, climb_v[r, ix], np.nan)
        gradmax = np.where(steady, gradient[r, ix], np.nan)
        ROCmax = np.where(steady, np.array([_best_roc(cases[i], 0.0) for i in idx]), np.nan)
        Vy = np.where(ROCmax > 0, np.array([_best_roc(cases[i], 0.0, speed=True) for i in idx]), np.nan)
        # Evaluate the exact max excess power independently at each plot altitude.
        # This mesh is only for presentation, not the source of the ceiling.
        ROCmax_h = np.array([_best_roc(cases[i], h_grid[j]) if steady[j] else np.full(nH, np.nan)
                             for j, i in enumerate(idx)])
        # Cruise-altitude curves, V-n, turn, hodograph, SAR.
        D_arr, _, _ = drag_force(W_TO[:, None], rho_cr[:, None], V_grid, S[:, None], CD0[:, None], K[:, None])
        Tavail_arr = thrust_available(eng, V_grid, rho_cr[:, None], T0_SL[:, None], P0_SL[:, None], eta_p[:, None])
        Pavail_arr = power_available(eng, V_grid, rho_cr[:, None], T0_SL[:, None], P0_SL[:, None], eta_p[:, None])
        ROC_mid, _, _ = rate_of_climb(eng, W_TO[:, None], S[:, None], rho_mid[:, None], CD0[:, None], K[:, None], V_grid, T0_SL[:, None], P0_SL[:, None], eta_p[:, None])
        ROC_cr, _, _ = rate_of_climb(eng, W_TO[:, None], S[:, None], rho_cr[:, None], CD0[:, None], K[:, None], V_grid, T0_SL[:, None], P0_SL[:, None], eta_p[:, None])
        SAR_arr = specific_air_range(eng, V_grid, D_arr, eta_p[:, None], ct[:, None], cp_SI[:, None])
        npos, nneg = vn_limits(V_grid_SL, W_TO[:, None], S[:, None], rho_SL, CLmax_clean[:, None], CLmin[:, None], nmax[:, None], nmin[:, None])
        turn_rates = turn_rate(V_grid[:, None, :], phi_rad[None, :, None])
        turn_radii = turn_radius(V_grid[:, None, :], phi_rad[None, :, None])
        Vh_hodo = np.sqrt(np.maximum(V_grid ** 2 - ROC_SL ** 2, 0.0))
        rho_hodo = isa_atmosphere(h_hodo)[0]
        Vgrid3 = np.broadcast_to(V_grid[:, None, :], (G_n, nHodo, nV))
        Ps_grid = specific_excess_power(eng, W_TO[:, None, None], S[:, None, None], rho_hodo[:, :, None], CD0[:, None, None], K[:, None, None], Vgrid3, T0_SL[:, None, None], P0_SL[:, None, None], eta_p[:, None, None])
        # Weight and altitude sweeps (source loops, same elementwise kernels on arrays).
        W_sweep = _linspace_rows(_SPEED_LOW_FACTOR * W_TO, _ENVELOPE_UPPER_FACTOR * W_TO, ns)
        TOlist_W = ground_roll_takeoff(eng, W_sweep, S[:, None], rho_SL, CD0[:, None], K[:, None], CLmax_TO[:, None], CLg_TO[:, None], mu_ground[:, None], T0_SL[:, None], P0_SL[:, None], eta_p[:, None])[0]
        LDlist_W = landing_ground_roll(W_sweep, S[:, None], rho_SL, CD0[:, None], K[:, None], CLg_LD[:, None], mu_brake[:, None], reverse_thrust[:, None], 1.15 * stall_speed(W_sweep, rho_SL, S[:, None], CLmax_LD[:, None]))[0]
        # Scatter group results into the full case axis.
        out['V_grid'][ixs], out['h_grid'][ixs], out['h_hodo'][ixs] = V_grid, h_grid, h_hodo
        out['V_grid_SL'][ixs] = V_grid_SL
        out['Vx'][ixs], out['Vy'][ixs], out['ROCmax'][ixs], out['gradmax'][ixs] = Vx, Vy, ROCmax, gradmax
        out['ROCmax_h'][ixs], out['ServiceCeil'][ixs], out['AbsCeil'][ixs] = ROCmax_h, ServiceCeil, AbsCeil
        out['V_min_level'][ixs], out['V_max_level'][ixs] = V_min_level, V_max_level
        out['D_arr'][ixs], out['Tavail_arr'][ixs], out['Pavail_arr'][ixs] = D_arr, Tavail_arr, Pavail_arr
        out['ROC_SL'][ixs], out['ROC_mid'][ixs], out['ROC_cr'][ixs] = ROC_SL, ROC_mid, ROC_cr
        out['SAR_arr'][ixs], out['npos'][ixs], out['nneg'][ixs] = SAR_arr, npos, nneg
        out['turn_rates'][ixs], out['turn_radii'][ixs] = turn_rates, turn_radii
        out['Vh_hodo'][ixs], out['Ps_grid'][ixs] = Vh_hodo, Ps_grid
        out['W_sweep'][ixs], out['TOlist_W'][ixs], out['LDlist_W'][ixs] = W_sweep, TOlist_W, LDlist_W
    # Ground-roll plot keeps its documented 120% span; this is separate from
    # the detailed ceiling-profile scan (120%). Never use saved search bounds.
    finite_tops = out['AbsCeil'][np.isfinite(out['AbsCeil'])]
    h_top = float(np.max(finite_tops)) if finite_tops.size else float(settings['h_sweep_max_m'])
    h_sweep = np.linspace(0.0, min(1.2 * h_top, _CEILING_MODEL_TOP_M), ns)
    rho_hs = isa_atmosphere(h_sweep)[0]
    out['h_sweep'] = h_sweep
    for eng in ENGINE_TYPES:
        idx = [i for i, e in enumerate(eng_types) if e == eng]
        if not idx:
            continue
        ixs = np.array(idx)
        g = lambda key: np.array([cases[i][key] for i in idx], dtype=float)
        W_TO, S = g('W_TO'), g('S')
        CD0, K = g('CD0'), g('K_induced')
        CLmax_TO, CLg_TO = g('CLmax_TO'), g('CL_ground_TO')
        CLmax_LD, CLg_LD = g('CLmax_LD'), g('CL_ground_LD')
        mu_ground, mu_brake, reverse_thrust = g('mu_ground'), g('mu_brake'), g('reverse_thrust')
        T0_SL, P0_SL, eta_p = g('T0_SL'), g('P0_SL'), g('eta_p')
        W_LD = np.asarray(scalars['W_LD'], dtype=float)[ixs]
        out['TOlist_h'][ixs] = ground_roll_takeoff(eng, W_TO[:, None], S[:, None], rho_hs[None, :], CD0[:, None], K[:, None], CLmax_TO[:, None], CLg_TO[:, None], mu_ground[:, None], T0_SL[:, None], P0_SL[:, None], eta_p[:, None])[0]
        out['LDlist_h'][ixs] = landing_ground_roll(W_LD[:, None], S[:, None], rho_hs[None, :], CD0[:, None], K[:, None], CLg_LD[:, None], mu_brake[:, None], reverse_thrust[:, None], 1.15 * stall_speed(W_LD[:, None], rho_hs[None, :], S[:, None], CLmax_LD[:, None]))[0]
    return out


def _validate_case(case, index):
    issues = []
    name = case.get('ac_name')
    prefix = 'Case ' + str(index + 1) + ((' (' + name.strip() + ')') if isinstance(name, str) and name.strip() else '') + ': '
    eng = case.get('engine_type')
    if eng not in ENGINE_TYPES:
        issues.append(prefix + 'engine_type: engine type must be one of ' + ', '.join(ENGINE_TYPES) + '.')
        return issues
    on = {g: bool(case.get('an_' + g, True)) for g in ANALYSIS_GROUPS}
    required = {k for k in _NUMERIC_CASE_FIELDS if eng in _FIELD_ENGINES.get(k, ENGINE_TYPES)}
    for g, (title, fields) in ANALYSIS_GROUPS.items():
        if not on[g]:
            required.difference_update(fields)
    if eng != 'electric' and case.get('W_fuel_initial') not in ('', None):
        required.difference_update(('OEW', 'PLmax', 'FUELmax'))
        if not (isinstance(case.get('W_TO'), (int,float)) and isinstance(case['W_fuel_initial'], (int,float)) and 0 <= case['W_fuel_initial'] < case['W_TO']):
            issues.append(prefix + 'Initial fuel weight must be nonnegative and less than takeoff weight.')
    override=eng=='electric' and _positive_number(case.get('usable_battery_Wh'))
    if override:required.difference_update(('battery_mass','specific_energy_Whkg','DoD_usable'))
    if on['unsteady']:
        required.add('V_cr_ms')
    if (on['takeoff'] or on['landing']) and case.get('h_obs_ft') not in (None, ''):
        h_obs = case['h_obs_ft']
        if not isinstance(h_obs, (int, float)) or isinstance(h_obs, bool) or not math.isfinite(h_obs) or h_obs < 0:
            issues.append(prefix + 'h_obs_ft: a finite nonnegative obstacle height is required.')
    for key in _NUMERIC_CASE_FIELDS:
        if key not in required:
            continue
        value = case.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            issues.append(prefix + key + ': finite number required.')
    if on['mission']:
        segs = case.get('segments')
        if not isinstance(segs, list) or not segs:
            issues.append(prefix + 'segments: at least one mission segment is required (or uncheck Mission segments).')
    if issues:
        return issues
    for key in ('S', 'W_TO', 'CLmax_clean', 'CD0', 'K_induced'):
        if case[key] <= 0:
            issues.append(prefix + key + ' must be positive.')
    for key in ('CLmax_TO', 'CLmax_LD'):
        if key in required and case[key] <= 0:
            issues.append(prefix + key + ' must be positive.')
    for key in ('OEW', 'PLmax', 'FUELmax', 'battery_mass', 'specific_energy_Whkg', 'T0_SL', 'P0_SL', 'eta_p', 'ct', 'cp_SI'):
        if key in required and case[key] < 0:
            issues.append(prefix + key + ' must be nonnegative.')
    for key in ('mu_ground', 'mu_brake', 'reverse_thrust'):
        if key in required and case[key] < 0:
            issues.append(prefix + key + ' must be nonnegative.')
    if eng in _JET_TYPES:
        if case['T0_SL'] <= 0:
            issues.append(prefix + 'jet engines need positive sea-level static thrust T0_SL.')
        if case['ct'] <= 0:
            issues.append(prefix + 'jet engines need positive thrust SFC ct.')
    elif eng in _PROP_TYPES:
        if case['P0_SL'] <= 0:
            issues.append(prefix + 'prop engines need positive shaft power P0_SL (the shipped aircraft_case.json example fails here, as in the source).')
        if case['cp_SI'] <= 0:
            issues.append(prefix + 'prop engines need positive power SFC cp_SI.')
        if not (0.0 < case['eta_p'] <= 1.0):
            issues.append(prefix + 'prop engines need 0 < eta_p <= 1.')
    else:
        if case['P0_SL'] <= 0:
            issues.append(prefix + 'electric engines need positive motor power P0_SL.')
        if not (0.0 < case['eta_p'] <= 1.0):
            issues.append(prefix + 'electric engines need 0 < eta_p <= 1.')
        if not override and (case['battery_mass'] <= 0 or case['specific_energy_Whkg'] <= 0):
            issues.append(prefix + 'electric engines need positive battery mass and specific energy.')
        if not override and not (0.0 < case['DoD_usable'] <= 1.0):
            issues.append(prefix + 'DoD_usable must be in (0, 1].')
    for key in _OPTIONAL_CASE_FIELDS:
        if eng in _FIELD_ENGINES[key] and case.get(key) not in (None, ''):
            v = case[key]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                issues.append(prefix + key + ': finite number required.')
            elif key == 'battery_discharge_eff':
                if not (0.0 < v <= 1.0):
                    issues.append(prefix + 'battery_discharge_eff must be in (0, 1].')
            elif v < 0:
                issues.append(prefix + key + ' must be nonnegative.')
    if (on['steady'] or on['unsteady']) and case['V_cr_ms'] <= 0.0:
        issues.append(prefix + 'cruise speed V_cr_ms must be a positive number (Mach is derived internally).')
    if on['steady'] and not (0.0 <= case['h_cr'] <= _CEILING_MODEL_TOP_M):
        issues.append(prefix + 'cruise altitude h_cr must be between sea level and 20,000 m in this model.')
    segs = case.get('segments', [])
    if not on['mission']:
        pass
    elif not isinstance(segs, list):
        issues.append(prefix + 'segments must be a list.')
    else:
        for j, seg in enumerate(segs):
            if not isinstance(seg, dict) or any(not isinstance(seg.get(k), (int, float)) or isinstance(seg.get(k), bool) or not math.isfinite(seg.get(k, 0)) for k in ('alt_m', 'speed_ms', 'duration_min')):
                issues.append(prefix + 'segment ' + str(j + 1) + ': numeric alt_m, speed_ms and duration_min required.')
    return issues


def validate(inputs):
    issues = []
    settings = inputs.get('settings', {})
    if not isinstance(settings, dict):
        issues.append('Settings: an object is required.')
        settings = {}
    for key in ('n_speed_points', 'n_ceiling_points', 'n_hodograph_points', 'n_sweep_points'):
        value = settings.get(key, SETTINGS_DEFAULTS[key])
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not (4 <= value <= 10000) or value != int(value):
            issues.append(key + ': an integer grid size between 4 and 10000 is required.')
    cases = inputs.get('cases')
    if not isinstance(cases, list) or not cases:
        issues.append('At least one aircraft case is required.')
    else:
        for i, case in enumerate(cases):
            if not isinstance(case, dict):
                issues.append('Case ' + str(i + 1) + ': an object is required.')
                continue
            issues.extend(_validate_case(case, i))
    return issues


def run(inputs, progress=None, cancel=None):
    issues = validate(inputs)
    if issues:
        raise ValueError('; '.join(issues))
    submitted = _copy.deepcopy(inputs)   # the result echoes the submitted inputs; in-place defaults below stay internal
    out = Path(os.environ.get('WB_OUTPUT_DIR', Path.cwd() / 'aircraft_performance_Results'))
    out.mkdir(parents=True, exist_ok=True)
    settings = _copy.deepcopy(SETTINGS_DEFAULTS)
    settings.update(inputs.get('settings') or {})
    cases_in = _copy.deepcopy(inputs['cases'])
    for case in cases_in:
        if not isinstance(case.get('ac_name'), str) or not case['ac_name'].strip():
            case['ac_name'] = 'Aircraft'
        if case.get('W_fuel_initial') not in ('', None):
            for capacity in ('OEW','PLmax','FUELmax'):
                if case.get(capacity) in ('', None):case[capacity] = float('nan')
        for key, engines in _FIELD_ENGINES.items():
            if case['engine_type'] not in engines:
                if key in _OPTIONAL_CASE_FIELDS:
                    case.pop(key, None)
                else:
                    case[key] = 0.0   # inactive vector slots only; no physical input is inferred
            elif key in _OPTIONAL_CASE_FIELDS and case.get(key) in (None, ''):
                case.pop(key, None)

        if case['engine_type']=='electric' and _positive_number(case.get('usable_battery_Wh')):
            for key in ('battery_mass','specific_energy_Whkg','DoD_usable'):
                if not _positive_number(case.get(key)):case[key]=0.0  # unused vector slots only
        on = {g: bool(case.get('an_' + g, True)) for g in ANALYSIS_GROUPS}
        case['h_obs_ft'] = (case['h_obs_ft'] if case.get('h_obs_ft') not in (None, '') else _OBSTACLE_HEIGHT_DEFAULT_FT) if (on['takeoff'] or on['landing']) else float('nan')
        skipped = []
        for g, (title, fields) in ANALYSIS_GROUPS.items():
            if on[g]:
                continue
            skipped.append(title)
            for f in fields:
                if f == 'V_cr_ms' and on['unsteady']:
                    continue
                if f == 'segments':
                    case['segments'] = []
                else:
                    case[f] = float('nan')
        if skipped:
            case['_skipped_analyses'] = skipped
    cases_out, files = [], []
    report = ['AIRCRAFT PERFORMANCE ANALYSIS - SUMMARY REPORT', '=' * 70, '']
    scalars_all = case_scalars_batch(cases_in, settings)
    grids_all = case_grids_batch(cases_in, settings, scalars_all)
    for i, case in enumerate(cases_in):
        if cancel and cancel():
            return {'meta': {}, 'inputs': inputs, 'outputs': {}, 'files': files, 'warnings': [], 'errors': [], 'status': 'cancelled', 'timing': {}, 'provenance': {}}
        if progress:
            progress(int(5 + 80 * i / len(cases_in)), 'Evaluating ' + str(case.get('ac_name', 'case ' + str(i + 1))) + '.')
        case_output=out/f'case_{i+1:02d}' if len(cases_in)>1 else out
        case_output.mkdir(parents=True,exist_ok=True)
        record = evaluate_case(case, settings, case_output, scalars={k: float(v[i]) for k, v in scalars_all.items()}, grids=grids_all, grid_index=i)
        cases_out.append(record)
        report.extend(record['report_lines'])
        files.extend({'path': p, 'caption': Path(p).name} for p in record['plot_files'])
    if progress:
        progress(90, 'Writing summary CSV and text report.')
    csv_path = out / 'performance_summary.csv'
    write_summary_csv(str(csv_path), CSV_HEADER, [r['summary_row'] for r in cases_out])
    txt_path = out / 'performance_report.txt'
    write_text_report(str(txt_path), '\n'.join(report))
    files.append({'path': str(csv_path.resolve()), 'caption': 'Summary table, one row per aircraft (34 quantities)'})
    files.append({'path': str(txt_path.resolve()), 'caption': 'Complete performance text report'})
    warnings = ['Source thrust/power lapse and drag-polar models are simple point-performance models; predicted limits are not operating or certified limits.']
    if any(r['Vs_TO_ms'] is not None for r in cases_out):
        warnings.append('The takeoff reference stall speed proxy uses the Performance one-g stall model at ISA sea-level density and the takeoff CLmax. It is not a certified calibrated VSR.')
    _lowct = [str(c.get('ac_name', i + 1)) for i, c in enumerate(cases_in) if str(c.get('engine_type', '')).lower() in _JET_TYPES and 0.0 < float(c.get('ct', 1.0)) < 0.01]
    if _lowct:
        warnings.append('Possible unit mismatch (diagnostic only, not a validity limit): ct is used as a weight-specific consumption per HOUR (1/h, preset 1.0); case(s) ' + ', '.join(_lowct) + ' have ct < 0.01, which looks like a kg/(N*s) value. Convert with ct[1/h] = sfc[kg/(N s)] * 9.80665 * 3600.')
    if any(float(c.get('solar_power_W', 0.0)) > 0 for c in cases_in):
        warnings.append('Solar-assisted electric endurance uses one mean PV power (and optional window); it is not an irradiance-history simulation. A null endurance or range with solar_sustained_flight=1 means PV covers the demand at that speed (cruise speed for endurance, best-L/D speed for range): unlimited in this model, not a number.')
    for case in cases_in:
        if case.get('_skipped_analyses'):
            warnings.append(str(case.get('ac_name', '?')) + ': analyses not selected: ' + ', '.join(case['_skipped_analyses']) + '. Their inputs were not required and their results are null (not zero).')
    for case, rec in zip(cases_in, cases_out):
        name = str(rec.get('ac_name', '?'))
        steady = bool(case.get('an_steady', True))
        if (steady or case.get('an_unsteady', True)) and not math.isfinite(rec['V_max_level_ms']):
            warnings.append(name + ': no maximum level speed found above stall at the reference altitude. The speed sweep is unavailable, not capped at a search bound.')
        if steady:
            roc_model_top = float(_best_roc(case, _CEILING_MODEL_TOP_M))
            for key, label, threshold in (('service_ceiling_m', 'Service', _SERVICE_ROC_MS), ('absolute_ceiling_m', 'Absolute', 0.0)):
                if not math.isfinite(rec[key]):
                    detail = ('climb rate remains at or above %.3g m/s at the 20,000 m atmosphere limit.' % threshold if roc_model_top >= threshold
                              else 'no confirmed descending climb-rate crossing from 0 to 20,000 m.')
                    warnings.append(name + ': ' + label + ' ceiling unavailable: ' + detail)
            if math.isfinite(rec['absolute_ceiling_m']) and 1.2 * rec['absolute_ceiling_m'] > _CEILING_MODEL_TOP_M:
                warnings.append(name + ': ceiling profile ends at the 20,000 m atmosphere model limit; the computed ceiling is below that limit.')
    if any(any(c.get(k) not in (None, '') for k in _LEGACY_SWEEP_FIELDS) for c in submitted['cases']) or (submitted.get('settings') or {}).get('stall_fraction', SETTINGS_DEFAULTS['stall_fraction']) != SETTINGS_DEFAULTS['stall_fraction']:
        warnings.append('Saved manual speed and ceiling bounds and stall fraction are retained but do not drive the automatic sweeps. Saved grid point counts still apply.')
    def _nan_to_none(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None  # JSON has no NaN: a solar-sustained flight reports endurance/range as null (see solar_sustained_flight)
        if isinstance(v, dict):
            return {k: _nan_to_none(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [_nan_to_none(x) for x in v]
        return v
    cases_out = [_nan_to_none(rec) for rec in cases_out]
    result = {'meta': {}, 'inputs': submitted, 'outputs': {'cases': cases_out}, 'files': files, 'warnings': warnings, 'errors': [], 'status': 'completed', 'timing': {}, 'provenance': {}}
    return result


def result_view(result):
    summary = []
    groups = []
    inputs = result['inputs']['cases']
    for index, record in enumerate(result['outputs']['cases']):
        prefix = ''
        incase = inputs[index]  # run preserves case order; display names need not be unique
        for label, key, unit, group in [('Stall speed clean', 'Vs_clean_ms', 'm/s', 'steady'), ('Takeoff reference stall speed proxy (model estimate)', 'Vs_TO_ms', 'm/s', 'takeoff'), ('Takeoff ground roll', 'takeoff_ground_roll_m', 'm', 'takeoff'), ('Max climb rate', 'ROCmax_ms', 'm/s', 'steady'), ('Service ceiling', 'service_ceiling_m', 'm', 'steady'), ('Max L/D', 'LDmax', '-', 'steady'), ('Range (Breguet; electric with PV: at best-L/D speed)', 'range_km', 'km', 'steady'), ('Endurance (at cruise speed)', 'endurance_hr', 'hr', 'steady'), ('Landing ground roll', 'landing_ground_roll_m', 'm', 'landing')]:
            if not bool(incase.get('an_' + group, True)):
                continue   # an unchecked analysis reports nothing, matching the null-not-zero warning
            summary.append({'name': prefix + label, 'value': record[key], 'unit': unit})
        if incase.get('an_steady',True):
            for label,key,unit in [('Level turn rate','turn_rate_deg_s','deg/s'),('Level turn radius','turn_radius_m','m'),('Level turn load factor','turn_load_factor','g')]:
                summary.append(dict(name=label,value=record[key],unit=unit))
        if record['extras'].get('solar_sustained_flight'):
            summary.append({'name': prefix + 'PV covers demand: unlimited endurance and/or range in this model (null above is NOT zero or missing)', 'value': 1, 'unit': 'flag'})
        row = record['summary_row']
        # the detailed tab groups every result under the module's analysis types (ANALYSIS_GROUPS);
        # an unchecked analysis type shows nothing, matching the summary and the null-not-zero warning.
        col_groups = [('takeoff', 'Takeoff', [1, 2, 3, 4, 5, 6]),
                      ('landing', 'Landing', [28, 29, 30, 31]),
                      ('steady', 'Steady flight (climb, ceilings, cruise, turn, glide)', [0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 26, 27]),
                      ('unsteady', 'Unsteady manoeuvre (pull-up, V-n envelope)', [23, 24, 25])]
        extra_groups = {'takeoff': ['a_avg_takeoff_m_s2', 'thrust_at_takeoff_N'],
                        'landing': ['decel_landing_m_s2', 'W_LD_N'],
                        'steady': ['CL_star', 'V_opt_ms', 'CL_cruise', 'CD_cruise', 'T_available_cruise_N',
                                   'endurance_demand_elasticity', 'cruise_distance_km_at_Vcr', 'electric_bus_power_cruise_W',
                                   'usable_battery_energy_Wh', 'solar_sustained_flight', 'E_batt_J'],
                        'mission': ['mission_duration_min', 'mission_distance_km']}
        for atype, title, idxs in col_groups:
            if not bool(incase.get('an_' + atype, True)): continue
            rows = [[CSV_HEADER[i + 2], row[i + 2], _CSV_UNITS[i]] for i in idxs]
            rows += [[k.replace('_', ' '), record['extras'][k], _EXTRA_UNITS.get(k, '-')] for k in extra_groups.get(atype, []) if k in record['extras']]
            if atype == 'steady':
                rows += [[label, record[key], unit] for label, key, unit in (
                    ('Minimum modelled level-flight speed', 'V_min_level_ms', 'm/s'),
                    ('Maximum modelled level-flight speed', 'V_max_level_ms', 'm/s'),
                    ('Automatic speed sweep lower bound', 'speed_sweep_lower_ms', 'm/s'),
                    ('Automatic speed sweep upper bound', 'speed_sweep_upper_ms', 'm/s'),
                    ('Ceiling profile upper bound', 'ceiling_scan_upper_m', 'm'),
                ) if key in record]
            groups.append({'title': title, 'columns': ['Quantity', 'Value', 'Unit'], 'rows': rows})
        if bool(incase.get('an_mission', True)):
            mission_rows = [[k.replace('_', ' '), record['extras'][k], _EXTRA_UNITS.get(k, '-')] for k in extra_groups['mission'] if k in record['extras']]
            if mission_rows:
                groups.append({'title': 'Mission', 'columns': ['Quantity', 'Value', 'Unit'], 'rows': mission_rows})
            if record['segments']:
                groups.append({'title': 'Mission segments', 'columns': ['#', 'Type', 'Altitude (m)', 'Speed (m/s)', 'Duration (min)'],
                               'rows': [[j + 1, s.get('type', ''), s['alt_m'], s['speed_ms'], s['duration_min']] for j, s in enumerate(record['segments'])]})
        groups.append({'title': record['ac_name'] + ' inputs', 'columns': ['Parameter', 'Value', 'Unit'],
                       'rows': [[label, incase.get(key, '-'), unit] for key, label, unit in CASE_FIELDS if key not in _LEGACY_SWEEP_FIELDS]})
    return {'summary': summary, 'details': groups}


def report_payload(result):
    view = result_view(result)
    sections = [ReportSection(title='Performance summary', tables=[ReportTable(['Quantity', 'Value', 'Unit'], [[r['name'], r['value'], r['unit']] for r in view['summary']])])]
    sections.extend(ReportSection(title=g['title'], tables=[ReportTable(g['columns'], g['rows'])]) for g in view['details'])
    sections.extend([ReportSection(title='Plots', images=[ReportAsset(f['path'], caption=f['caption']) for f in result['files'] if f['path'].endswith('.png')]),
                     ReportSection(title='Report files', text_files=[ReportAsset(f['path'], title=Path(f['path']).name) for f in result['files'] if not f['path'].endswith('.png')]),
                     ReportSection(title='Method and limitations', paragraphs=[METHODOLOGY, *LIMITATIONS, *ASSUMPTIONS, *REFERENCES])])
    return ReportPayload('Aircraft Performance Report', 'Source engineering expressions retained; no independent physical verification', alerts=[ReportAlert(w, 'warning') for w in result['warnings']], sections=sections)


def _metadata(kind, unit, description):
    return {'type': kind, 'unit': unit, 'description': description, 'required': True, 'canonical_id': 'TO BE CONFIRMED', 'aircraft_path': None, 'conventions': {'source': 'Supplied Performance_II core/main/GUI', 'datum': 'TO BE CONFIRMED'}}


def _blank_case():
    """Blank aircraft template (no invented aircraft values - every quantity comes from the chain or the keyboard; the presets ship as demos via EXAMPLE_INPUTS only). Analysis toggles stay checked (solver controls, as in every preset); engine type starts unset; segments start empty."""
    row = {}
    for k, v in PRESETS['Turbojet_Trainer'].items():
        if isinstance(v, bool): row[k] = True
        elif isinstance(v, list): row[k] = []
        elif isinstance(v, dict): row[k] = {}
        else: row[k] = None if k == 'engine_type' else ''
    row['h_obs_ft'] = _OBSTACLE_HEIGHT_DEFAULT_FT
    row.update(dict.fromkeys(('W_payload', 'W_fuel_initial', 'W_TO_limit'), ''))
    return row


@dataclass
class Inputs:
    settings: dict = field(default_factory=lambda: _copy.deepcopy(SETTINGS_DEFAULTS), metadata={**_metadata('object', 'declared per field', 'Internal grid and sweep settings; defaults apply when omitted.'), 'required': False})
    cases: list = field(default_factory=lambda: [_blank_case()], metadata=_metadata('array', 'declared per column', 'Aircraft inputs. The five source presets are demo fills (EXAMPLE_INPUTS), never live defaults.'))


@dataclass
class Outputs:
    cases: list = field(default_factory=list, metadata=_metadata('array', 'mixed', 'Per case: 34 summary quantities, extras, mission aggregates, report lines and plot files.'))


INPUTS = dataclass_inputs(Inputs)
OUTPUTS = dataclass_inputs(Outputs)
EXAMPLE_INPUTS = {'settings': _copy.deepcopy(SETTINGS_DEFAULTS), 'cases': [_copy.deepcopy(PRESETS['Turbojet_Trainer'])]}
BASELINE_INPUTS = _copy.deepcopy(EXAMPLE_INPUTS)
_CASE_LABELS = {k: label + ('' if unit == '-' else ' [' + unit + ']') for k, label, unit in CASE_FIELDS}

# The window edits ONE aircraft as a labeled form (no table, no add/remove); the value stays a
# one-row cases list, so cases.0.* bindings are unchanged. Only the checked analyses' inputs
# are shown and required; the toggles themselves default to checked in every preset.
_ANALYSIS_ORDER = ('takeoff', 'steady', 'unsteady', 'landing', 'mission')
_ANALYSIS_KEYS = [key for g in _ANALYSIS_ORDER for key in ('an_' + g, *ANALYSIS_GROUPS[g][1],
                 *(('h_obs_ft',) if g == 'takeoff' else ()))]
_SINGLE_CASE_GROUPS = [
    {'title': 'Aircraft', 'keys': ['ac_name', 'engine_type', 'W_TO', 'OEW', 'PLmax', 'FUELmax', 'W_payload', 'W_fuel_initial', 'W_TO_limit']},
    {'title': 'Aerodynamics', 'keys': ['S', 'CD0', 'K_induced', 'CLmax_clean']},
    {'title': 'Propulsion', 'keys': ['T0_SL', 'P0_SL', 'eta_p', 'ct', 'cp_SI', 'battery_mass', 'specific_energy_Whkg', 'DoD_usable', 'solar_power_W', 'solar_window_h', 'avionics_power_W', 'battery_discharge_eff', 'usable_battery_Wh'], 'collapsed': True},
    {'title': 'Analyses', 'tooltip': 'Each checked analysis shows its inputs directly underneath. Obstacle height applies to both takeoff and landing. Cruise speed also applies to pull-up.', 'keys': _ANALYSIS_KEYS},
]
_SINGLE_CASE_META = {k: {'label': _CASE_LABELS.get(k, ANALYSIS_GROUPS[k[3:]][0] if k.startswith('an_') else k)}
                     for k in dict.fromkeys([k for g in _SINGLE_CASE_GROUPS for k in g['keys']] + list(_CASE_LABELS))}
for _k in ('ac_name', *_LEGACY_SWEEP_FIELDS):
    _SINGLE_CASE_META[_k]['visible_if'] = {'field': '__never_shown__', 'equals': True}
_SINGLE_CASE_META['ac_name']['literal_text'] = True  # preserve the stored report label verbatim
_SINGLE_CASE_META.update({'an_' + g: {'label': ANALYSIS_GROUPS[g][0], 'widget': 'toggle'} for g in ANALYSIS_GROUPS})
for _g, (_t, _fields) in ANALYSIS_GROUPS.items():
    for _f in _fields:
        _SINGLE_CASE_META.setdefault(_f, {})['visible_if'] = {'field': 'an_' + _g, 'equals': True}
_SINGLE_CASE_META['V_cr_ms']['visible_if'] = {'any': [('an_steady', True), ('an_unsteady', True)]}
_SINGLE_CASE_META['h_obs_ft']['visible_if'] = {'any': [('an_takeoff', True), ('an_landing', True)]}
_SINGLE_CASE_META['CLmax_clean']['tooltip'] = 'Use the clean aircraft stall coefficient. A compatible, confirmed Aero stall result can fill a blank value; an alpha sweep endpoint is not a stall result.'
_SINGLE_CASE_META['S']['tooltip'] = 'Uses the selected compatible Aero reference area or the existing CAD geometry binding when available.'
_SINGLE_CASE_META['K_induced']['tooltip'] = 'Uses the selected compatible aircraft-level Aero polar fit if this field is blank.'
_SINGLE_CASE_META['h_obs_ft']['tooltip'] = 'Shared by takeoff and landing. Default: 35 ft.'
_SINGLE_CASE_META['V_cr_ms']['tooltip'] = 'Also used as the initial pull-up speed when Unsteady manoeuvre is on.'
_SINGLE_CASE_META['engine_type'] = {'label': _CASE_LABELS.get('engine_type', 'Engine type'),
                                    'choices': [[v, l] for v, l in [('turbojet', 'Turbojet'), ('turbofan', 'Turbofan'), ('turboprop', 'Turboprop'), ('propeller', 'Propeller (piston)'), ('electric', 'Electric')]]}
for _f, _engines in _FIELD_ENGINES.items():
    _SINGLE_CASE_META.setdefault(_f, {})['visible_if'] = {'field': 'engine_type', 'in': _engines}
_SINGLE_CASE_META['__groups__'] = _SINGLE_CASE_GROUPS
_SINGLE_CASE_META.setdefault('segments', {})['rows_table'] = {
    'labels': {'type': 'Type', 'alt_m': 'Altitude [m]', 'speed_ms': 'Speed [m/s]', 'duration_min': 'Duration [min]'},
    'choices': {'type': [[t, t] for t in ('Takeoff', 'Climb', 'Cruise', 'Descent', 'Landing')]},
    'template': {'type': 'Cruise', 'alt_m': 0.0, 'speed_ms': 0.0, 'duration_min': 0.0},
    'add_text': 'Add segment', 'remove_text': 'Remove selected', 'height': 240}

UI_SPEC = {'hidden_inputs': ['settings'], 'inline_inputs': ['cases'],
           'labels': {'cases': ''},
           'single_case': {'cases': _SINGLE_CASE_META},
           'table_labels': {'cases': _CASE_LABELS}}

_CSV_UNITS = ['m/s', 'm/s', 'm/s', 'm/s', 'm/s', 'm', 'm', 'm/s', 'm/s', 'm/s', '%', 'min', 'm', 'm', 'm', 'm/s', '-', 'km', 'hr', 'km/kg or km/kWh', 'deg/s', 'm', '-', 'm/s', 'm', 'm/s', 'deg', 'm/s', 'm/s', 'm/s', 'm', 'm']
_EXTRA_UNITS = {'endurance_demand_elasticity': '- (d ln t / d ln P; large magnitude = near-sustained, result unreliable)', 'cruise_distance_km_at_Vcr': 'km (cruise speed x endurance; not the best-L/D range)', 'electric_bus_power_cruise_W': 'W', 'usable_battery_energy_Wh': 'Wh', 'solar_sustained_flight': '1=PV covers demand (not battery-limited)', 'a_avg_takeoff_m_s2': 'm/s^2', 'thrust_at_takeoff_N': 'N', 'E_batt_J': 'J', 'W_LD_N': 'N', 'CL_star': '-', 'V_opt_ms': 'm/s', 'CL_cruise': '-', 'CD_cruise': '-', 'T_available_cruise_N': 'N', 'decel_landing_m_s2': 'm/s^2', 'mission_duration_min': 'min', 'mission_distance_km': 'km'}



# plotting-only settings are hidden from the form entirely (their defaults still apply internally);
# h_sweep_max_m is computed (120% of the computed absolute ceiling), so it is hidden too
UI_SPEC['nested_visible_if'] = {'settings': {k: {'field': '__never_shown__', 'equals': True} for k in ('phi_chart_deg', 'n_hodograph_points', 'n_sweep_points', 'w_sweep_min_frac', 'h_sweep_max_m', 'cl_polar_min_jet', 'cl_polar_min_other')}}

UI_SPEC.setdefault('nested',{}).setdefault('cases',{}).setdefault('PLmax',{}).update(
    tooltip='Rated payload capacity. Enter it here or set Maximum payload mass in Mass and Inertia. Loaded payload is a separate value.')


def _positive_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
