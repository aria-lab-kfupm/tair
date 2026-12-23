# SPDX-License-Identifier: GPL-3.0-only
"""Constraint sizing: wing-loading / thrust-loading (or power-loading) matching analysis.
The supplied constraint-sizing equations (sections 1 to 3 below, copied unchanged from the user's sizing_core.py) are kept
verbatim between the SOURCE BEGIN and SOURCE END markers. Everything after SOURCE END is the workbench wrapper:
declared contract, validation, single-case driver, individual and combined constraint plots, report.
This module is not the weight-estimation module: that module (module id weight_estimation) keeps the Breguet
fuel-fraction and empty-weight regression. The supplied core carries its own MTOW closure; it is kept as supplied and is
not wired as a producer for the shared gross-takeoff-mass quantity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from TAIR import load as _sc_load

_SC = _sc_load()
from pathlib import Path
import copy, math, os
# ----------------------------------------------------------------------------- SOURCE BEGIN (supplied sizing_core.py, unchanged)
# ==============================================================================
# 1. IMPORTS
# ==============================================================================
import os
import math
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# 2. DEFAULT CONSTANTS & ATMOSPHERIC / PROPULSION PARAMETERS
# ==============================================================================
G_ACCEL = 9.80665
RHO_SL = _SC.get('rho0', 1.225)
TEMP_SL = _SC.get('T0', 288.15)
LAPSE_RATE = _SC.get('lapse', 0.0065)
R_GAS = _SC.get('R_air', 287.05)
GAMMA_AIR = _SC.get('gamma_a', 1.4)
T_TROPOPAUSE = _SC.get('T_tropopause', 216.65)
H_TROPOPAUSE = _SC.get('h_tropopause', 11000.0)
RHO_TROPOPAUSE = _SC.get('rho_tropopause', 0.363918)


# ==============================================================================
# 3. CORE ENGINEERING FUNCTIONS (PROCEDURAL, CLASS-FREE, DICT-FREE)
# ==============================================================================
def get_isa_atmosphere(altitude_m):
    if altitude_m <= H_TROPOPAUSE:
        temp_k = TEMP_SL - LAPSE_RATE * altitude_m
        rho = RHO_SL * (temp_k / TEMP_SL) ** ((G_ACCEL / (LAPSE_RATE * R_GAS)) - 1.0)
    else:
        temp_k = T_TROPOPAUSE
        rho = RHO_TROPOPAUSE * math.exp(-G_ACCEL * (altitude_m - H_TROPOPAUSE) / (R_GAS * T_TROPOPAUSE))
    a_sound = math.sqrt(GAMMA_AIR * R_GAS * temp_k)
    sigma = rho / RHO_SL
    return rho, a_sound, sigma


def get_thrust_lapse_factor(engine_type, sigma, mach, bypass_ratio):
    etype = engine_type.strip().lower()
    if etype == "jet":
        lapse = (sigma ** 0.7) * (1.0 + 0.12 * (mach ** 2))
    elif etype == "turbofan":
        bpr_exp = 0.7 if bypass_ratio < 3.0 else 0.85
        mach_factor = max(0.35, 1.0 - 0.25 * mach) if bypass_ratio >= 3.0 else (1.0 - 0.1 * mach)
        lapse = (sigma ** bpr_exp) * mach_factor
    elif etype == "turboprop":
        lapse = (sigma ** 0.75) * max(0.45, 1.0 - 0.18 * mach)
    elif etype == "piston":
        lapse = max(0.05, 1.132 * sigma - 0.132)
    elif etype == "electric":
        lapse = 1.0
    else:
        lapse = sigma ** 0.75
    return max(lapse, 0.05)


def is_power_rated_engine(engine_type):
    etype = engine_type.strip().lower()
    return etype in ("piston", "turboprop", "electric")


def convert_tw_to_pw_sl(tw_req, v_ref_mps, eta_prop):
    pw_w_per_n = (tw_req * v_ref_mps) / max(eta_prop, 0.05)
    return pw_w_per_n


def convert_pw_sl_to_tw(pw_w_per_n, v_ref_mps, eta_prop):
    tw_val = (pw_w_per_n * max(eta_prop, 0.05)) / max(v_ref_mps, 0.1)
    return tw_val


def compute_constraint_curves(
    ws_grid,
    engine_type,
    bypass_ratio,
    eta_prop,
    cd0,
    aspect_ratio,
    oswald_e,
    cl_max_clean,
    cl_max_to,
    cl_max_ldg,
    v_stall_req,
    v_cruise,
    h_cruise,
    roc_sl,
    v_climb,
    s_takeoff,
    h_to,
    s_landing,
    h_ldg,
    load_factor_turn,
    v_turn,
    h_turn,
    h_ceiling,
    roc_ceiling,
    mu_ground,
    braking_decel_g
):
    k_induced = 1.0 / (math.pi * aspect_ratio * oswald_e)
    power_mode = is_power_rated_engine(engine_type)

    rho_sl, _, _ = get_isa_atmosphere(0.0)
    rho_to, _, sigma_to = get_isa_atmosphere(h_to)
    rho_ldg, _, _ = get_isa_atmosphere(h_ldg)
    rho_cr, a_cr, sigma_cr = get_isa_atmosphere(h_cruise)
    rho_trn, a_trn, sigma_trn = get_isa_atmosphere(h_turn)
    rho_ceil, a_ceil, sigma_ceil = get_isa_atmosphere(h_ceiling)

    # 1. Stall Wing Loading Limit (Vertical Line on W/S axis)
    ws_stall_clean = 0.5 * rho_sl * (v_stall_req ** 2) * cl_max_clean
    ws_stall_ldg = 0.5 * rho_ldg * (v_stall_req ** 2) * cl_max_ldg
    ws_stall_limit = min(ws_stall_clean, ws_stall_ldg)

    # 2. Landing Field Length Limit (Vertical Line on W/S axis - Roskam / Raymer FAR landing)
    s_ldg_ground = max(10.0, s_landing * 0.6)
    v_app_max = math.sqrt(max(1.0, (2.0 * G_ACCEL * braking_decel_g * s_ldg_ground) / 1.69))
    v_stall_ldg_max = v_app_max / 1.3
    ws_landing_limit = 0.5 * rho_ldg * (v_stall_ldg_max ** 2) * cl_max_ldg

    # 3. Takeoff Ground Roll / Obstacle Constraint
    k_to = 1.2
    v_to_vec = k_to * np.sqrt((2.0 * ws_grid) / (rho_to * cl_max_to))
    q_to = 0.5 * rho_to * ((0.707 * v_to_vec) ** 2)
    cd_to = cd0 + 0.015 + k_induced * ((cl_max_to / (k_to ** 2)) ** 2)
    cl_to_run = cl_max_to / (k_to ** 2)
    tw_to_local = ((v_to_vec ** 2) / (2.0 * G_ACCEL * max(s_takeoff, 10.0))) + (q_to * cd_to / ws_grid) + mu_ground * (1.0 - (q_to * cl_to_run / ws_grid))
    lapse_to = get_thrust_lapse_factor(engine_type, sigma_to, 0.15, bypass_ratio)
    tw_to_sl = tw_to_local / lapse_to

    # 4. Cruise Speed Constraint
    q_cr = 0.5 * rho_cr * (v_cruise ** 2)
    mach_cr = v_cruise / a_cr
    tw_cr_local = (q_cr * cd0 / ws_grid) + (k_induced * ws_grid / q_cr)
    lapse_cr = get_thrust_lapse_factor(engine_type, sigma_cr, mach_cr, bypass_ratio)
    tw_cr_sl = tw_cr_local / lapse_cr

    # 5. Rate of Climb Constraint (Sea Level / Initial Climb)
    q_cl = 0.5 * rho_sl * (v_climb ** 2)
    tw_climb_sl = (roc_sl / v_climb) + (q_cl * cd0 / ws_grid) + (k_induced * ws_grid / q_cl)

    # 6. Sustained Turn Constraint
    q_trn = 0.5 * rho_trn * (v_turn ** 2)
    mach_trn = v_turn / a_trn
    tw_trn_local = (q_trn * cd0 / ws_grid) + (k_induced * (load_factor_turn ** 2) * ws_grid / q_trn)
    lapse_trn = get_thrust_lapse_factor(engine_type, sigma_trn, mach_trn, bypass_ratio)
    tw_trn_sl = tw_trn_local / lapse_trn

    # 7. Service Ceiling Constraint (Best Climb Speed at Ceiling)
    v_ceil_vec = np.sqrt((2.0 * ws_grid / rho_ceil) * math.sqrt(k_induced / max(cd0, 1e-5)))
    q_ceil = 0.5 * rho_ceil * (v_ceil_vec ** 2)
    mach_ceil = float(np.mean(v_ceil_vec)) / a_ceil
    tw_ceil_local = (roc_ceiling / v_ceil_vec) + (q_ceil * cd0 / ws_grid) + (k_induced * ws_grid / q_ceil)
    lapse_ceil = get_thrust_lapse_factor(engine_type, sigma_ceil, mach_ceil, bypass_ratio)
    tw_ceil_sl = tw_ceil_local / lapse_ceil

    if power_mode:
        y_to = np.array([convert_tw_to_pw_sl(tw_to_sl[i], 0.707 * v_to_vec[i], eta_prop) for i in range(len(ws_grid))])
        y_cr = np.array([convert_tw_to_pw_sl(tw_cr_sl[i], v_cruise, eta_prop) for i in range(len(ws_grid))])
        y_climb = np.array([convert_tw_to_pw_sl(tw_climb_sl[i], v_climb, eta_prop) for i in range(len(ws_grid))])
        y_turn = np.array([convert_tw_to_pw_sl(tw_trn_sl[i], v_turn, eta_prop) for i in range(len(ws_grid))])
        y_ceil = np.array([convert_tw_to_pw_sl(tw_ceil_sl[i], v_ceil_vec[i], eta_prop) for i in range(len(ws_grid))])
    else:
        y_to = tw_to_sl
        y_cr = tw_cr_sl
        y_climb = tw_climb_sl
        y_turn = tw_trn_sl
        y_ceil = tw_ceil_sl

    y_envelope = np.maximum.reduce([y_to, y_cr, y_climb, y_turn, y_ceil])
    ws_max_feasible = min(ws_stall_limit, ws_landing_limit)

    feasible_indices = np.where(ws_grid <= ws_max_feasible)[0]
    if len(feasible_indices) > 0:
        idx_design = feasible_indices[-1]
    else:
        idx_design = 0

    design_ws = float(ws_grid[idx_design])
    design_y = float(y_envelope[idx_design])

    return (
        power_mode,
        ws_stall_limit,
        ws_landing_limit,
        ws_max_feasible,
        y_to,
        y_cr,
        y_climb,
        y_turn,
        y_ceil,
        y_envelope,
        design_ws,
        design_y
    )


def solve_mtow_and_sizing(
    mtow_known,
    mtow_input_kg,
    payload_kg,
    crew_kg,
    range_km,
    endurance_hr,
    v_cruise,
    h_cruise,
    cd0,
    aspect_ratio,
    oswald_e,
    engine_type,
    sfc_value,
    eta_prop,
    battery_wh_per_kg,
    battery_dod,
    eta_elec_total,
    empty_weight_a,
    empty_weight_c,
    design_ws,
    design_y,
    power_mode, estimate_breakdown=True
):
    k_induced = 1.0 / (math.pi * aspect_ratio * oswald_e)
    ld_max = 1.0 / (2.0 * math.sqrt(max(cd0 * k_induced, 1e-6)))
    ld_cruise = 0.866 * ld_max
    ld_loiter = ld_max

    etype = engine_type.strip().lower()
    if mtow_known and not estimate_breakdown:
        mtow_kg=float(mtow_input_kg)
        empty_mass_kg=fuel_mass_kg=battery_mass_kg=None
        converged,iterations=True,0
    else:
        range_m = range_km * 1000.0
        endurance_s = endurance_hr * 3600.0
        rho_cr, _, _ = get_isa_atmosphere(h_cruise)

        # Mission weight fractions (Warmup/TO, Climb, Cruise, Loiter, Landing)
        w1_w0 = 0.990 if etype == "electric" else 0.975
        w2_w1 = 0.995 if etype == "electric" else 0.985
        w5_w4 = 0.995 if etype == "electric" else 0.992

        if etype == "electric":
            # Electric aircraft: battery mass fraction instead of burned fuel fraction
            e_spec_j_per_kg = battery_wh_per_kg * 3600.0 * battery_dod * eta_elec_total
            e_cruise_j_per_n = range_m / max(ld_cruise, 1.0)
            e_loiter_j_per_n = (endurance_s * v_cruise) / max(ld_loiter, 1.0)
            energy_j_per_kg_mtow = (e_cruise_j_per_n + e_loiter_j_per_n) * G_ACCEL
            battery_mass_fraction = energy_j_per_kg_mtow / max(e_spec_j_per_kg, 1000.0)
            fuel_fraction = 0.0
        elif power_mode:
            # Piston / Turboprop: Breguet range & endurance in power-specific fuel consumption (kg / (W * s))
            cp_si = sfc_value / (1000.0 * 3600.0)
            w3_w2 = math.exp(-(range_m * G_ACCEL * cp_si) / (max(eta_prop, 0.1) * max(ld_cruise, 1.0)))
            w4_w3 = math.exp(-(endurance_s * v_cruise * G_ACCEL * cp_si) / (max(eta_prop, 0.1) * max(ld_loiter, 1.0)))
            wf_w0_used = 1.0 - (w1_w0 * w2_w1 * w3_w2 * w4_w3 * w5_w4)
            fuel_fraction = min(0.65, 1.06 * wf_w0_used)
            battery_mass_fraction = 0.0
        else:
            # Jet / Turbofan: Breguet range & endurance in thrust-specific fuel consumption (kg / (N * s))
            ct_si = sfc_value / 1e6
            w3_w2 = math.exp(-(range_m * G_ACCEL * ct_si) / (max(v_cruise, 1.0) * max(ld_cruise, 1.0)))
            w4_w3 = math.exp(-(endurance_s * G_ACCEL * ct_si) / max(ld_loiter, 1.0))
            wf_w0_used = 1.0 - (w1_w0 * w2_w1 * w3_w2 * w4_w3 * w5_w4)
            fuel_fraction = min(0.65, 1.06 * wf_w0_used)
            battery_mass_fraction = 0.0

        if mtow_known:
            mtow_kg = float(mtow_input_kg)
            empty_fraction = empty_weight_a * (mtow_kg ** empty_weight_c)
            empty_mass_kg = empty_fraction * mtow_kg
            fuel_mass_kg = fuel_fraction * mtow_kg
            battery_mass_kg = battery_mass_fraction * mtow_kg
            converged = True
            iterations = 0
        else:
            # Fixed-point iterative MTOW solver (Raymer / Roskam method)
            w0_guess = max(10.0, (payload_kg + crew_kg) / 0.30)
            converged = False
            iterations = 0
            for it in range(1, 201):
                iterations = it
                we_w0 = empty_weight_a * (w0_guess ** empty_weight_c)
                denom = 1.0 - fuel_fraction - battery_mass_fraction - we_w0
                if denom <= 0.05:
                    w0_new = w0_guess * 1.15
                    if w0_new > 1e7:
                        w0_guess = float("nan")
                        converged = False
                        break
                else:
                    w0_new = (payload_kg + crew_kg) / denom
                if abs(w0_new - w0_guess) / max(w0_new, 1e-6) < 1e-6:
                    w0_guess = w0_new
                    converged = True
                    break
                w0_guess = 0.5 * w0_guess + 0.5 * w0_new

            mtow_kg = float(w0_guess)
            empty_fraction = empty_weight_a * (mtow_kg ** empty_weight_c)
            empty_mass_kg = empty_fraction * mtow_kg
            fuel_mass_kg = fuel_fraction * mtow_kg
            battery_mass_kg = battery_mass_fraction * mtow_kg

    mtow_n = mtow_kg * G_ACCEL
    wing_area_m2 = mtow_n / max(design_ws, 1.0)
    wing_span_m = math.sqrt(aspect_ratio * wing_area_m2)
    mean_chord_m = wing_area_m2 / max(wing_span_m, 0.01)

    if power_mode:
        power_sl_w = design_y * mtow_n
        power_sl_kw = power_sl_w / 1000.0
        power_sl_hp = power_sl_w / 745.7
        thrust_sl_n = convert_pw_sl_to_tw(design_y, v_cruise, eta_prop) * mtow_n
        thrust_sl_kn = thrust_sl_n / 1000.0
    else:
        thrust_sl_n = design_y * mtow_n
        thrust_sl_kn = thrust_sl_n / 1000.0
        power_sl_w = convert_tw_to_pw_sl(design_y, v_cruise, eta_prop) * mtow_n
        power_sl_kw = power_sl_w / 1000.0
        power_sl_hp = power_sl_w / 745.7

    return (
        mtow_kg,
        mtow_n,
        empty_mass_kg,
        fuel_mass_kg,
        battery_mass_kg,
        wing_area_m2,
        wing_span_m,
        mean_chord_m,
        thrust_sl_n,
        thrust_sl_kn,
        power_sl_w,
        power_sl_kw,
        power_sl_hp,
        ld_max,
        ld_cruise,
        converged,
        iterations
    )


def plot_matching_diagram(
    ws_grid,
    power_mode,
    ws_stall_limit,
    ws_landing_limit,
    y_to,
    y_cr,
    y_climb,
    y_turn,
    y_ceil,
    y_envelope,
    design_ws,
    design_y,
    engine_type,
    save_path,
    show_plot,enabled
):
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=130)

    if enabled["to"]:ax.plot(ws_grid, y_to, label="Takeoff Distance", linewidth=1.8, color="#1f77b4")
    if enabled["cr"]:ax.plot(ws_grid, y_cr, label="Cruise Speed", linewidth=1.8, color="#ff7f0e")
    if enabled["climb"]:ax.plot(ws_grid, y_climb, label="Rate of Climb (SL)", linewidth=1.8, color="#2ca02c")
    if enabled["turn"]:ax.plot(ws_grid, y_turn, label="Sustained Turn", linewidth=1.8, color="#9467bd")
    if enabled["ceil"]:ax.plot(ws_grid, y_ceil, label="Service Ceiling", linewidth=1.8, color="#8c564b")

    if enabled["stall"]:ax.axvline(ws_stall_limit, color="#d62728", linestyle="--", linewidth=1.8, label=f"Stall Limit ({ws_stall_limit:.1f} N/m²)")
    if enabled["landing"]:ax.axvline(ws_landing_limit, color="#e377c2", linestyle="-.", linewidth=1.8, label=f"Landing Limit ({ws_landing_limit:.1f} N/m²)")

    ws_feasible_limit = design_ws if enabled["stall"] or enabled["landing"] else ws_grid[-1]
    mask_feasible = ws_grid <= ws_feasible_limit
    y_top = 2*design_y
    if np.any(mask_feasible):
        ax.fill_between(
            ws_grid[mask_feasible],
            y_envelope[mask_feasible],
            y_top,
            color="#2ca02c",
            alpha=0.14,
            label="Feasible Design Space"
        )

    ax.scatter([design_ws], [design_y], color="#d62728", s=90, zorder=6, edgecolor="black", label=f"Design Point (W/S={design_ws:.1f}, Y={design_y:.3f})")

    ax.set_title(f"Aircraft Sizing Matching Chart ({engine_type.upper()})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Wing Loading, W/S (N/m²)", fontsize=10.5)
    if power_mode:
        ax.set_ylabel("Power-to-Weight Ratio, P_SL / W_0 (W/N)", fontsize=10.5)
    else:
        ax.set_ylabel("Thrust-to-Weight Ratio, T_SL / W_0 (-)", fontsize=10.5)

    ax.set_xlim(float(ws_grid[0]), float(ws_grid[-1]))
    ax.set_ylim(1.0 if design_y>1 else 0.0, y_top)
    ax.grid(True, linestyle=":", alpha=0.65)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()

    if save_path:
        folder_dir = os.path.dirname(save_path)
        if folder_dir:
            os.makedirs(folder_dir, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show_plot:
        plt.show()

    return fig
# ----------------------------------------------------------------------------- SOURCE END
import csv as _csv
from TAIR import dataclass_inputs, ReportPayload, ReportSection, ReportTable, ReportAsset, ReportAlert

MODULE_ID = 'sizing'
META = {'id': MODULE_ID, 'name': 'Sizing', 'version': '1.0.0', 'capability': 'constraint-sizing-matching-chart', 'status': 'experimental', 'priority': 0}
DESCRIPTION = 'Constraint sizing: stall, landing, takeoff, cruise, rate-of-climb, sustained-turn and service-ceiling constraints on a wing-loading grid, the matching-chart design point (W/S and T/W or P/W), and the supplied MTOW closure with wing area, span, thrust and power. Each constraint is plotted individually and all together.'
METHODOLOGY = 'The supplied constraint-sizing functions are retained unchanged: ISA atmosphere, thrust lapse by engine type (jet, turbofan, turboprop, piston, electric), power-rated engines converted between T/W and P/W, vertical W/S limits from stall and landing, curves for takeoff, cruise, climb, turn and ceiling, the envelope and the design point, and the supplied MTOW fixed-point closure with its own mission weight fractions. The wrapper declares the inputs and outputs, evaluates the one case defined by the inputs, and adds one plot per constraint next to the supplied combined matching chart. Plots are presentation only and use the supplied arrays.'
LIMITATIONS = ['Software integration of the supplied equations. No scientific validation or certification is claimed.', 'The supplied core carries its own MTOW closure with fixed internal mission fractions, a 1.06 reserve factor and a 0.65 fuel-fraction cap. It is a separate model from the weight-estimation module and its MTOW is not wired as a gross-takeoff-mass producer.', 'Sizing evaluates a single case defined by the inputs. The former named-case table was removed at the user request; run the module again with other inputs to compare designs.', 'The supplied source declares no bibliography or validity ranges.', 'Input limits enforced here are only the ones the equations need (positive, finite, fractions in (0,1], integer grid size of at least 2).']
ASSUMPTIONS = ['Supplied main-script values are the defaults (turbofan case).', 'Supplied GUI engine presets are retained as PRESETS data.', 'SFC unit follows the supplied conversions: mg/(N*s) for jet and turbofan, kg/(kW*h) for turboprop and piston.']
REFERENCES = ['The supplied source cites no references. Names such as Raymer or Roskam in its comments are not verified citations.']
DEPENDENCIES = ['numpy', 'matplotlib']
ALIASES = {}
REPORT_SPEC = {'sections': ['Sizing summary', 'Constraint curves', 'Individual constraint plots', 'Combined matching chart', 'Inputs', 'Method and limitations'], 'renderer': 'shared rep_core'}


ENGINE_MODES = ['jet', 'turbofan', 'turboprop', 'piston', 'electric']
# key: (label, unit, default, rule). rule: pos >0, nonneg >=0, frac (0,1], any finite.
PARAM_SPECS = {
    'bypass_ratio': ('Turbofan bypass ratio', '-', 5.0, 'nonneg'),
    'eta_prop': ('Propeller efficiency', '-', 0.80, 'frac'),
    'mtow_input_kg': ('Known MTOW (used when MTOW known)', 'kg', 18500.0, 'pos'),
    'payload_kg': ('Payload mass', 'kg', 3200.0, 'nonneg'),
    'crew_kg': ('Crew / avionics mass', 'kg', 180.0, 'nonneg'),
    'range_km': ('Range', 'km', 2400.0, 'pos'),
    'endurance_hr': ('Loiter endurance', 'h', 0.5, 'nonneg'),
    'v_cruise': ('Cruise speed', 'm/s', 215.0, 'pos'),
    'h_cruise': ('Cruise altitude', 'm', 9500.0, 'nonneg'),
    'cd0': ('Zero-lift drag coefficient CD0', '-', 0.022, 'pos'),
    'aspect_ratio': ('Aspect ratio', '-', 9.2, 'pos'),
    'oswald_e': ('Oswald efficiency e', '-', 0.82, 'frac'),
    'cl_max_clean': ('CL_max clean', '-', 1.55, 'pos'),
    'cl_max_to': ('CL_max takeoff', '-', 2.05, 'pos'),
    'cl_max_ldg': ('CL_max landing', '-', 2.45, 'pos'),
    'v_stall_req': ('Required stall speed (maximum)', 'm/s', 52.0, 'pos'),
    'roc_sl': ('Rate of climb at sea level', 'm/s', 14.0, 'nonneg'),
    'v_climb': ('Climb speed', 'm/s', 95.0, 'pos'),
    's_takeoff': ('Takeoff distance', 'm', 1350.0, 'pos'),
    'h_to': ('Takeoff altitude', 'm', 0.0, 'nonneg'),
    's_landing': ('Landing distance', 'm', 1250.0, 'pos'),
    'h_ldg': ('Landing altitude', 'm', 0.0, 'nonneg'),
    'load_factor_turn': ('Sustained turn load factor n', '-', 2.0, 'pos'),
    'v_turn': ('Turn speed', 'm/s', 140.0, 'pos'),
    'h_turn': ('Turn altitude', 'm', 3000.0, 'nonneg'),
    'h_ceiling': ('Service ceiling', 'm', 11500.0, 'nonneg'),
    'roc_ceiling': ('Climb rate at ceiling', 'm/s', 0.5, 'nonneg'),
    'mu_ground': ('Runway rolling friction mu', '-', 0.03, 'nonneg'),
    'braking_decel_g': ('Landing braking deceleration', 'g', 0.40, 'pos'),
    'sfc_value': ('SFC (mg/(N*s) jet and turbofan; kg/(kW*h) turboprop and piston)', 'mg/(N*s) | kg/(kW*h)', 16.5, 'nonneg'),
    'battery_wh_per_kg': ('Battery specific energy', 'Wh/kg', 260.0, 'pos'),
    'battery_dod': ('Battery depth of discharge', '-', 0.80, 'frac'),
    'eta_elec_total': ('Electric driveline efficiency', '-', 0.78, 'frac'),
    'empty_weight_a': ('Empty-weight coefficient a (We/W0 = a*W0^c)', '-', 1.02, 'pos'),
    'empty_weight_c': ('Empty-weight exponent c', '-', -0.06, 'any'),
    'ws_min': ('W/S grid minimum', 'N/m^2', 400.0, 'pos'),
    'ws_max': ('W/S grid maximum', 'N/m^2', 6500.0, 'pos'),
    'ws_points': ('W/S grid points', '-', 300, 'int2'),
}
DEFAULTS = {k: v[2] for k, v in PARAM_SPECS.items()}
# mission and aircraft values start blank; the demo lives in EXAMPLE_INPUTS. Ground constants, battery/driveline assumptions, empty-weight regression coefficients and the W/S grid stay (judgment calls, audit list).
_DEMO_DEFAULTS = copy.deepcopy(DEFAULTS)
DEFAULTS.update({k: '' for k in ('bypass_ratio', 'eta_prop', 'mtow_input_kg', 'payload_kg', 'crew_kg', 'range_km', 'endurance_hr', 'v_cruise', 'h_cruise', 'cd0', 'aspect_ratio', 'oswald_e', 'cl_max_clean', 'cl_max_to', 'cl_max_ldg', 'v_stall_req', 'roc_sl', 'v_climb', 's_takeoff', 'h_to', 's_landing', 'h_ldg', 'load_factor_turn', 'v_turn', 'h_turn', 'h_ceiling', 'roc_ceiling', 'sfc_value')})
# Supplied GUI engine presets (sizing_gui.apply_engine_preset), data only. A preset is data only.
PRESETS = {
    'jet': {'engine_type': 'jet', 'bypass_ratio': 0.0, 'eta_prop': 1.0, 'sfc_value': 24.0, 'v_cruise': 240.0, 'h_cruise': 11000.0, 'empty_weight_a': 0.93, 'empty_weight_c': -0.07},
    'turbofan': {'engine_type': 'turbofan', 'bypass_ratio': 5.0, 'eta_prop': 1.0, 'sfc_value': 16.5, 'v_cruise': 215.0, 'h_cruise': 9500.0, 'empty_weight_a': 1.02, 'empty_weight_c': -0.06},
    'turboprop': {'engine_type': 'turboprop', 'bypass_ratio': 0.0, 'eta_prop': 0.82, 'sfc_value': 0.28, 'v_cruise': 145.0, 'h_cruise': 6500.0, 'empty_weight_a': 0.96, 'empty_weight_c': -0.05},
    'piston': {'engine_type': 'piston', 'bypass_ratio': 0.0, 'eta_prop': 0.80, 'sfc_value': 0.27, 'v_cruise': 65.0, 'h_cruise': 2500.0, 'empty_weight_a': 0.95, 'empty_weight_c': -0.06},
    'electric': {'engine_type': 'electric', 'bypass_ratio': 0.0, 'eta_prop': 0.82, 'sfc_value': 0.0, 'v_cruise': 28.0, 'h_cruise': 500.0, 'empty_weight_a': 0.62, 'empty_weight_c': -0.04},
}
CONSTRAINTS = [('to', 'Takeoff distance'), ('cr', 'Cruise speed'), ('climb', 'Rate of climb (sea level)'), ('turn', 'Sustained turn'), ('ceil', 'Service ceiling')]
VERTICAL_LIMITS = [('stall', 'Stall speed limit'), ('landing', 'Landing distance limit')]


def _check_value(label, unit, value, rule):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return label + ' [' + unit + ']: finite number required.'
    if rule == 'pos' and not value > 0:
        return label + ' [' + unit + ']: must be greater than zero.'
    if rule == 'nonneg' and not value >= 0:
        return label + ' [' + unit + ']: must not be negative.'
    if rule == 'frac' and not (0 < value <= 1):
        return label + ' [' + unit + ']: must be in (0, 1].'
    if rule == 'int2' and not (float(value).is_integer() and value >= 2):
        return label + ' [' + unit + ']: whole number of at least 2.'
    return None


def _merged(inputs, case):
    ov = case.get('overrides', {}) if isinstance(case, dict) else {}
    design = {**inputs['design'], **{k: v for k, v in ov.items() if k in PARAM_SPECS}}
    return ov.get('engine_type', inputs['engine_type']), bool(ov.get('mtow_known', inputs['mtow_known'])), design


def validate(inputs):
    issues = []
    if inputs.get('engine_type') not in ENGINE_MODES:
        issues.append('Choose a declared engine type.')
    if not isinstance(inputs.get('mtow_known'), bool):
        issues.append('MTOW known: true or false required.')
    design = inputs.get('design', {})
    if not isinstance(design, dict):
        issues.append('Design parameters: an object is required.')
        design = {}
    for key, (label, unit, default, rule) in PARAM_SPECS.items():
        if key == 'mtow_input_kg' and not inputs.get('mtow_known'):continue   # only asked when MTOW known is on
        if not used(key,inputs):continue
        bad = _check_value(label, unit, design.get(key), rule)
        if bad:
            issues.append(bad)
    for extra in set(design) - set(PARAM_SPECS):
        issues.append('Unknown design parameter ' + str(extra) + '.')

    def grid_issue(d, prefix):
        a, b = d.get('ws_min'), d.get('ws_max')
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool) and not a < b:
            issues.append(prefix + 'W/S grid maximum must be larger than the minimum.')

    return issues


CURVE_KEYS = ['y_to', 'y_cr', 'y_climb', 'y_turn', 'y_ceil', 'y_envelope']


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value


def evaluate_case(engine_type, mtow_known, d, estimate_breakdown=True, switches=None):
    """One case: the supplied functions called exactly as the supplied main script calls them."""
    enabled=switches or SWITCHES
    active=[i for i,(key,label) in enumerate(CONSTRAINTS) if enabled[key]]
    if not active:raise ValueError('Enable at least one thrust or power constraint.')
    def sample(ws_grid):
        return compute_constraint_curves(ws_grid, engine_type, d['bypass_ratio'], d['eta_prop'], d['cd0'], d['aspect_ratio'], d['oswald_e'], d['cl_max_clean'], d['cl_max_to'], d['cl_max_ldg'], d['v_stall_req'], d['v_cruise'], d['h_cruise'], d['roc_sl'], d['v_climb'], d['s_takeoff'], d['h_to'], d['s_landing'], d['h_ldg'], d['load_factor_turn'], d['v_turn'], d['h_turn'], d['h_ceiling'], d['roc_ceiling'], d['mu_ground'], d['braking_decel_g'])
    probe=sample(np.array([1.]))
    limits=[v for v,k in zip(probe[1:3],('stall','landing')) if enabled[k]]
    def envelope(ws):
        data=sample(np.atleast_1d(ws))
        return np.maximum.reduce([data[4+i] for i in active])
    if limits:design_ws=float(min(limits))
    else:
        from scipy.optimize import minimize_scalar
        optimum=minimize_scalar(lambda x:float(envelope(x)[0]),bounds=(1.,1e6),method='bounded')
        if optimum.x<1.01 or optimum.x>999990:raise ValueError('No interior minimum. Enable stall or landing to bound wing loading.')
        design_ws=float(optimum.x)
    if design_ws<=1:raise ValueError('Wing loading limit must exceed 1 N/m².')
    design_y=float(envelope(design_ws)[0])
    ws_grid=np.linspace(1.,2*design_ws,100)
    power_mode,ws_stall,ws_land,_,y_to,y_cr,y_climb,y_turn,y_ceil=sample(ws_grid)[:9]
    ws_max=design_ws
    y_env=envelope(ws_grid)
    sized = solve_mtow_and_sizing(mtow_known, d.get('mtow_input_kg', PARAM_SPECS['mtow_input_kg'][2]), d['payload_kg'], d['crew_kg'], d['range_km'], d['endurance_hr'], d['v_cruise'], d['h_cruise'], d['cd0'], d['aspect_ratio'], d['oswald_e'], engine_type, d['sfc_value'], d['eta_prop'], d['battery_wh_per_kg'], d['battery_dod'], d['eta_elec_total'], d['empty_weight_a'], d['empty_weight_c'], design_ws, design_y, power_mode, estimate_breakdown)
    (mtow_kg, mtow_n, empty, fuel, batt, area, span, mac, t_n, t_kn, p_w, p_kw, p_hp, ld_max, ld_cr, converged, iters) = sized
    return {'enabled':enabled,'ws_grid': ws_grid, 'power_mode': bool(power_mode), 'ws_stall_limit': ws_stall, 'ws_landing_limit': ws_land, 'ws_max_feasible': ws_max,
            'y_to': y_to, 'y_cr': y_cr, 'y_climb': y_climb, 'y_turn': y_turn, 'y_ceil': y_ceil, 'y_envelope': y_env, 'design_ws': design_ws, 'design_y': design_y,
            'mtow_kg': mtow_kg, 'mtow_n': mtow_n, 'empty_mass_kg': empty, 'fuel_mass_kg': fuel, 'battery_mass_kg': batt, 'wing_area_m2': area, 'wing_span_m': span, 'mean_chord_m': mac,
            'range_km': float(d['range_km']),   # echo of the mission requirement; canonical producer for approved.mission.range alongside aircraft_performance
            'thrust_sl_n': t_n, 'thrust_sl_kn': t_kn, 'power_sl_w': p_w, 'power_sl_kw': p_kw, 'power_sl_hp': p_hp, 'ld_max': ld_max, 'ld_cruise': ld_cr, 'converged': bool(converged), 'iterations': int(iters)}


# Sizing runs ONE case: the inputs above. The former named-case table was removed on the user's request; the output keeps its list shape (one record) so existing paths such as cases[0].wing_area_m2 still resolve.
SINGLE_CASE = [{'name': 'Sizing', 'overrides': {}}]


def evaluate_cases(inputs):
    records = []
    for i, case in enumerate(SINGLE_CASE):
        engine, known, d = _merged(inputs, case)
        try:
            raw = evaluate_case(engine, known, d, inputs.get("estimate_breakdown",True), inputs.get('constraints'))
        except (ZeroDivisionError, ValueError, OverflowError, FloatingPointError) as error:
            raise ValueError('Case ' + case['name'] + ': the supplied equations failed for these inputs (' + str(error) + ').')
        scalars = [raw[k] for k in ('design_ws', 'design_y', 'mtow_kg', 'wing_area_m2', 'thrust_sl_n', 'power_sl_w', 'ws_stall_limit', 'ws_landing_limit')]
        if not all(math.isfinite(float(x)) for x in scalars):
            raise ValueError('Case ' + case['name'] + ': the result is not finite (the supplied MTOW closure diverged or a limit is undefined). Change the inputs.')
        rec = {'name': case['name'], 'engine_type': engine, 'power_rated': raw['power_mode'], 'mtow_known': known,
               'design_wing_loading_n_m2': float(raw['design_ws']), 'design_constraint_value': float(raw['design_y']),
               'design_constraint_unit': 'W/N' if raw['power_mode'] else '-',
               'thrust_to_weight_sl': float(raw['thrust_sl_n'] / raw['mtow_n']), 'power_to_weight_sl_w_per_n': float(raw['power_sl_w'] / raw['mtow_n']),
               'ws_stall_limit_n_m2': float(raw['ws_stall_limit']), 'ws_landing_limit_n_m2': float(raw['ws_landing_limit']), 'ws_max_feasible_n_m2': float(raw['ws_max_feasible'])}
        for k in ('mtow_kg', 'mtow_n', 'empty_mass_kg', 'fuel_mass_kg', 'battery_mass_kg', 'wing_area_m2', 'wing_span_m', 'mean_chord_m', 'thrust_sl_n', 'thrust_sl_kn', 'power_sl_w', 'power_sl_kw', 'power_sl_hp', 'ld_max', 'ld_cruise'):
            rec[k] = float(raw[k]) if raw[k] is not None else None
        rec['mtow_converged'] = raw['converged']
        rec['mtow_iterations'] = raw['iterations']
        rec['range_km'] = float(raw['range_km']) if used('range_km',inputs) else None   # canonical output cases.0.range_km -> approved.mission.range
        rec['enabled']=raw['enabled']
        rec['curves'] = {'ws_grid': _plain(raw['ws_grid']), **{k: _plain(raw[k]) for k in CURVE_KEYS}}
        rec['inputs'] = {'engine_type': engine, 'mtow_known': known, **_plain(d)}
        rec['_raw'] = raw
        records.append(rec)
    return records


def _individual_plots(rec, out, index):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    raw = rec['_raw']
    ws = raw['ws_grid']
    power = raw['power_mode']
    ylabel = 'Power-to-weight, P_SL / W_0 (W/N)' if power else 'Thrust-to-weight, T_SL / W_0 (-)'
    files = []
    stall, land = raw['ws_stall_limit'], raw['ws_landing_limit']
    top = float(np.max(raw['y_envelope'])) * 1.25
    items = [(key, label, raw['y_' + key]) for key, label in CONSTRAINTS if raw['enabled'][key]]
    for key, label, y in items:
        if not raw['enabled'][key]:continue
        fig = Figure(figsize=(8, 5), tight_layout=True)
        ax = fig.subplots()
        ax.plot(ws, y, linewidth=2, color='#1f77b4', label=label)
        ytop = float(np.max(y)) * 1.15 if float(np.max(y)) > 0 else 1.0
        ax.fill_between(ws, y, ytop, color='#2ca02c', alpha=0.12, label='Meets this constraint (above the curve)')
        ax.scatter([raw['design_ws']], [float(np.interp(raw['design_ws'], ws, y))], color='#d62728', s=40, zorder=5, label='Curve value at design W/S = ' + format(float(np.interp(raw['design_ws'], ws, y)), '.4f') + (' W/N' if power else ''))
        ax.axvline(raw['design_ws'], color='#d62728', linestyle=':', linewidth=1.5, label='Design W/S = ' + format(raw['design_ws'], '.1f') + ' N/m^2')
        ax.set_title('Constraint: ' + label + ' (' + rec['engine_type'].upper() + ') | ' + rec['name'])
        ax.set_xlabel('Wing loading, W/S (N/m^2)')
        ax.set_ylabel(ylabel)
        ax.set_xlim(float(ws[0]), float(ws[-1]))
        ax.set_ylim(1.0 if raw['design_y']>1 else 0.0, 2*raw['design_y'])
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='upper left', fontsize=8)
        FigureCanvasAgg(fig)
        path = out / ('sizing_constraint_' + key + '.png')
        fig.savefig(path, dpi=130)
        files.append({'path': str(path.resolve()), 'caption': rec['name'] + ' | Constraint: ' + label})
    for key, label, value in (('stall', 'Stall speed limit', stall), ('landing', 'Landing distance limit', land)):
        if not raw['enabled'][key]:continue
        fig = Figure(figsize=(8, 5), tight_layout=True)
        ax = fig.subplots()
        ax.axvline(value, color='#d62728', linewidth=2, label=label + ': W/S <= ' + format(value, '.1f') + ' N/m^2')
        ax.axvspan(float(ws[0]), min(value, float(ws[-1])), color='#2ca02c', alpha=0.12, label='Allowed wing loading')
        ax.axvline(raw['design_ws'], color='#1f77b4', linestyle=':', linewidth=1.5, label='Design W/S = ' + format(raw['design_ws'], '.1f') + ' N/m^2')
        ax.set_title('Constraint: ' + label + ' (vertical W/S limit) | ' + rec['name'])
        ax.set_xlabel('Wing loading, W/S (N/m^2)')
        ax.set_yticks([])
        ax.set_xlim(float(ws[0]), float(ws[-1]))
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(loc='upper left', fontsize=8)
        FigureCanvasAgg(fig)
        path = out / ('sizing_constraint_' + key + '.png')
        fig.savefig(path, dpi=130)
        files.append({'path': str(path.resolve()), 'caption': rec['name'] + ' | Constraint: ' + label})
    return files


def _combined_plot(rec, out, index):
    """The supplied plot_matching_diagram, unchanged, rendered with the Agg backend."""
    import matplotlib.pyplot as plt
    plt.switch_backend('Agg')
    raw = rec['_raw']
    path = out / ('sizing_matching_chart_all_constraints.png')
    fig = plot_matching_diagram(raw['ws_grid'], raw['power_mode'], raw['ws_stall_limit'], raw['ws_landing_limit'], raw['y_to'], raw['y_cr'], raw['y_climb'], raw['y_turn'], raw['y_ceil'], raw['y_envelope'], raw['design_ws'], raw['design_y'], rec['engine_type'], str(path), False,raw["enabled"])
    plt.close(fig)
    return {'path': str(path.resolve()), 'caption': rec['name'] + ' | All constraints together (matching chart)'}


def _curve_columns(rec,row):
    return [row[0]]+[row[i+1] for i,(key,_) in enumerate(CONSTRAINTS) if rec.get('enabled',SWITCHES)[key]]+[row[-1]]
def _curves_csv(rec, out, index):
    c = rec['curves']
    path = out / ('sizing_constraint_curves.csv')
    unit = 'W/N' if rec['power_rated'] else '-'
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        w = _csv.writer(handle)
        w.writerow(_curve_columns(rec,['ws_n_m2', 'takeoff [' + unit + ']', 'cruise [' + unit + ']', 'climb_sl [' + unit + ']', 'turn [' + unit + ']', 'ceiling [' + unit + ']', 'envelope [' + unit + ']']))
        for row in zip(c['ws_grid'], c['y_to'], c['y_cr'], c['y_climb'], c['y_turn'], c['y_ceil'], c['y_envelope']):
            w.writerow(_curve_columns(rec,row))
    return {'path': str(path.resolve()), 'caption': rec['name'] + ' | Constraint curves table'}


def run(inputs, progress=None, cancel=None):
    issues = validate(inputs)
    if issues:
        raise ValueError('; '.join(issues))
    out = Path(os.environ.get('WB_OUTPUT_DIR', Path.cwd() / 'sizing_Results'))
    out.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(10, 'Evaluating constraint curves and sizing.')
    records = evaluate_cases(inputs)
    files = []
    n = len(records)
    for i, rec in enumerate(records):
        if cancel and cancel():
            return {'meta': {}, 'inputs': inputs, 'outputs': {}, 'files': files, 'warnings': [], 'errors': [], 'status': 'cancelled', 'timing': {}, 'provenance': {}}
        if progress:
            progress(20 + int(60 * i / n), 'Plotting ' + rec['name'] + ': one plot per constraint and the combined chart.')
        files.append(_combined_plot(rec, out, i))
        files.extend(_individual_plots(rec, out, i))
        files.append(_curves_csv(rec, out, i))
    for rec in records:
        rec.pop('_raw')
    if progress:
        progress(88, 'Preparing the sizing report.')
    warnings = ['Supplied equations integrated without scientific validation. The supplied MTOW closure is a separate model from weight estimation and is not wired as a gross-takeoff-mass producer.']
    for rec in records:
        if not rec['mtow_known'] and not rec['mtow_converged']:
            warnings.append(rec['name'] + ': the supplied MTOW iteration did not meet its tolerance in 200 iterations. The MTOW and every value derived from it are the last iterate.')
    lines = []
    for rec in records:
        power = rec['power_rated']
        lines += ['==========================================================', 'AIRCRAFT CONCEPTUAL SIZING & MATCHING CHART SUMMARY | ' + rec['name'], '==========================================================',
                  'Engine Type           : ' + rec['engine_type'].upper() + (' (Power-Rated)' if power else ' (Thrust-Rated)'),
                  'MTOW Mode             : ' + ('User-Provided MTOW' if rec['mtow_known'] else 'Iterative Solver (Converged=' + str(rec['mtow_converged']) + ', Iter=' + str(rec['mtow_iterations']) + ')'),
                  'Design Wing Loading   : ' + format(rec['design_wing_loading_n_m2'], '.2f') + ' N/m2 (Max Feasible: ' + format(rec['ws_max_feasible_n_m2'], '.2f') + ' N/m2)',
                  ('Design P_SL / W0      : ' + format(rec['design_constraint_value'], '.4f') + ' W/N') if power else ('Design T_SL / W0      : ' + format(rec['design_constraint_value'], '.4f') + ' (-)'),
                  'MTOW                  : ' + format(rec['mtow_kg'], '.2f') + ' kg (' + format(rec['mtow_n'], '.1f') + ' N)',
                  'Empty Mass            : ' + str(rec['empty_mass_kg']) + ' kg', 'Fuel Mass             : ' + str(rec['fuel_mass_kg']) + ' kg', 'Battery Mass          : ' + str(rec['battery_mass_kg']) + ' kg',
                  'Wing Area (S)         : ' + format(rec['wing_area_m2'], '.2f') + ' m2', 'Wing Span (b)         : ' + format(rec['wing_span_m'], '.2f') + ' m (MAC: ' + format(rec['mean_chord_m'], '.2f') + ' m)',
                  'Required Thrust (SL)  : ' + format(rec['thrust_sl_kn'], '.2f') + ' kN (' + format(rec['thrust_sl_n'], '.1f') + ' N)',
                  'Required Power (SL)   : ' + format(rec['power_sl_kw'], '.2f') + ' kW (' + format(rec['power_sl_hp'], '.1f') + ' hp)',
                  'Max L/D | Cruise L/D  : ' + format(rec['ld_max'], '.2f') + ' | ' + format(rec['ld_cruise'], '.2f'), '==========================================================', '']
    lines=[line for line in lines if "None kg" not in line and not (line.startswith('Battery Mass') and inputs['engine_type']!='electric' or line.startswith('Fuel Mass') and inputs['engine_type']=='electric' or line.startswith('Required Power') and not power)]
    path = out / 'sizing_summary.txt'
    path.write_text('\n'.join(lines), encoding='utf-8')
    files.append({'path': str(path.resolve()), 'caption': 'Sizing summary text'})
    return {'meta': {}, 'inputs': inputs, 'outputs': {'cases': records}, 'files': files, 'warnings': warnings, 'errors': [], 'status': 'completed', 'timing': {}, 'provenance': {}}


def result_view(result):
    summary, details = [], []
    for rec in result['outputs']['cases']:
        pre = ''
        power = rec['power_rated']
        rows = [('Design wing loading W/S', rec['design_wing_loading_n_m2'], 'N/m^2'), ('Stall limit W/S', rec['ws_stall_limit_n_m2'], 'N/m^2'), ('Landing limit W/S', rec['ws_landing_limit_n_m2'], 'N/m^2'), ('Max feasible W/S', rec['ws_max_feasible_n_m2'], 'N/m^2'),
                ('Design thrust-to-weight T_SL/W0', rec['thrust_to_weight_sl'], '-'), ('Design power-to-weight P_SL/W0', rec['power_to_weight_sl_w_per_n'], 'W/N'),
                ('MTOW (module closure)', rec['mtow_kg'], 'kg'), ('Empty mass', rec['empty_mass_kg'], 'kg'), ('Fuel mass', rec['fuel_mass_kg'], 'kg'), ('Battery mass', rec['battery_mass_kg'], 'kg'),
                ('Wing area S', rec['wing_area_m2'], 'm^2'), ('Wing span b', rec['wing_span_m'], 'm'), ('Mean chord', rec['mean_chord_m'], 'm'),
                ('Thrust required (sea level)', rec['thrust_sl_n'], 'N'), ('Power required (sea level)', rec['power_sl_kw'], 'kW'), ('Maximum L/D', rec['ld_max'], '-'), ('Cruise L/D', rec['ld_cruise'], '-')]
        rec.setdefault('enabled',SWITCHES)
        rows=[row for row in rows if not (row[0].startswith('Stall') and not rec['enabled']['stall'] or row[0].startswith('Landing') and not rec['enabled']['landing'] or row[0].startswith('Max feasible') and not (rec['enabled']['stall'] or rec['enabled']['landing']))]
        summary += [{'name': pre + a, 'value': b, 'unit': c} for a, b, c in rows]
        c = rec['curves']
        step = max(1, len(c['ws_grid']) // 25)
        idx = list(range(0, len(c['ws_grid']), step))
        unit = 'W/N' if power else '-'
        details.append({'title': rec['name'] + ' constraint curves', 'columns': ['W/S [N/m^2]', 'Takeoff [' + unit + ']', 'Cruise [' + unit + ']', 'Climb SL [' + unit + ']', 'Turn [' + unit + ']', 'Ceiling [' + unit + ']', 'Envelope [' + unit + ']'],
                        'rows': [[c['ws_grid'][i], c['y_to'][i], c['y_cr'][i], c['y_climb'][i], c['y_turn'][i], c['y_ceil'][i], c['y_envelope'][i]] for i in idx]})
        details[-1]['columns']=_curve_columns(rec,details[-1]['columns'])
        details[-1]['rows']=[_curve_columns(rec,row) for row in details[-1]['rows']]
        details.append({'title': rec['name'] + ' inputs', 'columns': ['Parameter', 'Value', 'Unit'], 'rows': [['Engine type', rec['engine_type'], '-'], ['MTOW known', rec['mtow_known'], '-']] + [[PARAM_SPECS[k][0], rec['inputs'][k], PARAM_SPECS[k][1]] for k in PARAM_SPECS]})
    return {'summary': summary, 'details': details}


def report_payload(result):
    view = result_view(result)
    sections = [ReportSection(title='Sizing summary', tables=[ReportTable(['Quantity', 'Value', 'Unit'], [[r['name'], r['value'], r['unit']] for r in view['summary']])])]
    sections.extend(ReportSection(title=g['title'], tables=[ReportTable(g['columns'], g['rows'])]) for g in view['details'])
    pngs = [f for f in result['files'] if f['path'].endswith('.png')]
    sections.append(ReportSection(title='Combined matching chart', images=[ReportAsset(f['path'], caption=f['caption']) for f in pngs if 'matching_chart' in f['path']]))
    sections.append(ReportSection(title='Individual constraint plots', images=[ReportAsset(f['path'], caption=f['caption']) for f in pngs if '_constraint_' in f['path']]))
    sections.append(ReportSection(title='Report file', text_files=[ReportAsset(f['path'], title='Sizing summary text') for f in result['files'] if f['path'].endswith('.txt')]))
    sections.append(ReportSection(title='Method and limitations', paragraphs=[METHODOLOGY, *LIMITATIONS, *ASSUMPTIONS, *REFERENCES]))
    return ReportPayload('Sizing (constraints) Report', 'Supplied equations retained; no independent physical verification', alerts=[ReportAlert(w, 'warning') for w in result['warnings']], sections=sections)


def _metadata(kind, unit, description):
    return {'type': kind, 'unit': unit, 'description': description, 'required': True, 'canonical_id': 'TO BE CONFIRMED', 'aircraft_path': None, 'conventions': {'source': 'Supplied constraint-sizing core/main/GUI', 'datum': 'TO BE CONFIRMED'}}


@dataclass
class Inputs:
    engine_type: str = field(default='turbofan', metadata={**_metadata('string', '-', 'Engine type: jet, turbofan, turboprop, piston or electric.'), 'choices': ENGINE_MODES})
    mtow_known: bool = field(default=False, metadata=_metadata('boolean', '-', 'True: use the known MTOW directly. False: solve MTOW by the supplied closure from payload, range and the empty-weight regression.'))
    design: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS), metadata=_metadata('object', 'declared per field', 'All supplied sizing parameters with the supplied main-script values as defaults.'))


@dataclass
class Outputs:
    cases: list = field(default_factory=list, metadata=_metadata('array', 'mixed', 'Per case: design W/S, T/W and P/W, vertical W/S limits, constraint curves, MTOW closure, wing area, span, thrust and power.'))


INPUTS = dataclass_inputs(Inputs)
OUTPUTS = dataclass_inputs(Outputs)
EXAMPLE_INPUTS = {'engine_type': 'turbofan', 'mtow_known': False, 'design': copy.deepcopy(_DEMO_DEFAULTS)}   # the demo aircraft is opt-in
BASELINE_INPUTS = copy.deepcopy(EXAMPLE_INPUTS)
NESTED_FIELDS = {'design': {k: v[0] + ' [' + v[1] + ']' for k, v in PARAM_SPECS.items()}}
_SHORT_LABELS = {'bypass_ratio': 'BPR [-]', 'eta_prop': 'eta_prop [-]', 'mtow_input_kg': 'MTOW [kg]', 'payload_kg': 'm_payload [kg]', 'crew_kg': 'm_crew [kg]', 'range_km': 'R [km]', 'endurance_hr': 'E_loiter [h]', 'v_cruise': 'V_cr [m/s]', 'h_cruise': 'h_cr [m]', 'cd0': 'CD0 [-]', 'aspect_ratio': 'AR [-]', 'oswald_e': 'e [-]', 'cl_max_clean': 'CL_max [-]', 'cl_max_to': 'CL_max,TO [-]', 'cl_max_ldg': 'CL_max,LDG [-]', 'v_stall_req': 'V_stall,max [m/s]', 'roc_sl': 'ROC_SL [m/s]', 'v_climb': 'V_climb [m/s]', 's_takeoff': 's_TO [m]', 'h_to': 'h_TO [m]', 's_landing': 's_LDG [m]', 'h_ldg': 'h_LDG [m]', 'load_factor_turn': 'n_turn [-]', 'v_turn': 'V_turn [m/s]', 'h_turn': 'h_turn [m]', 'h_ceiling': 'h_ceiling [m]', 'roc_ceiling': 'ROC_ceiling [m/s]', 'mu_ground': 'mu_g [-]', 'braking_decel_g': 'decel_brk [g]', 'sfc_value': 'SFC [mg/(N*s) | kg/(kW*h)]', 'battery_wh_per_kg': 'E_batt [Wh/kg]', 'battery_dod': 'DoD [-]', 'eta_elec_total': 'eta_elec [-]', 'empty_weight_a': 'a (We/W0 = a*W0^c) [-]', 'empty_weight_c': 'c [-]', 'ws_min': '(W/S)_min [N/m^2]', 'ws_max': '(W/S)_max [N/m^2]', 'ws_points': 'N_W/S [-]'}
_DESIGN_GROUPS = [
    {'title': 'Known mass', 'keys': ['mtow_input_kg']},
    {'title': 'Mission', 'keys': ['payload_kg', 'crew_kg', 'range_km', 'endurance_hr', 'v_cruise', 'h_cruise']},
    {'title': 'Aerodynamics', 'keys': ['cd0', 'aspect_ratio', 'oswald_e', 'cl_max_clean', 'cl_max_to', 'cl_max_ldg']},
    {'title': 'Field and climb performance', 'keys': ['v_stall_req', 'roc_sl', 'v_climb', 's_takeoff', 'h_to', 's_landing', 'h_ldg', 'mu_ground', 'braking_decel_g']},
    {'title': 'Maneuver and ceiling', 'keys': ['load_factor_turn', 'v_turn', 'h_turn', 'h_ceiling', 'roc_ceiling']},
    {'title': 'Propulsion', 'keys': ['bypass_ratio', 'eta_prop', 'sfc_value', 'battery_wh_per_kg', 'battery_dod', 'eta_elec_total']},
    {'title': 'Empty-weight model', 'keys': ['empty_weight_a', 'empty_weight_c']},
    {'title': 'Constraint grid', 'keys': ['ws_min', 'ws_max', 'ws_points']}]
UI_SPEC = {'labels': {'engine_type': 'Engine type', 'mtow_known': 'MTOW known (use the known MTOW)', 'design': 'Sizing parameters'},
           'nested_visible_if': {'design': {'mtow_input_kg': {'field': 'mtow_known', 'equals': True},
                                            'bypass_ratio': {'field': 'engine_type', 'equals': 'turbofan'},
                                            'sfc_value': {'field': 'engine_type', 'not_equals': 'electric'},
                                            'eta_prop': {'any': [('engine_type', 'turboprop'), ('engine_type', 'piston'), ('engine_type', 'electric')]},
                                            'battery_wh_per_kg': {'field': 'engine_type', 'equals': 'electric'},
                                            'battery_dod': {'field': 'engine_type', 'equals': 'electric'},
                                            'eta_elec_total': {'field': 'engine_type', 'equals': 'electric'}}},
           'collapsed': [],
           'nested': {'design': {'__groups__': _DESIGN_GROUPS, **{k: {'label': _SHORT_LABELS[k], 'description': PARAM_SPECS[k][0] + ' [' + PARAM_SPECS[k][1] + '].'} for k in PARAM_SPECS}}}}
# No candidate ports: no review-matrix rows exist yet for this module, so no link is proposed or wired.


MASS_INPUTS={'empty_weight_a','empty_weight_c','payload_kg','crew_kg','range_km','endurance_hr','sfc_value','battery_wh_per_kg','battery_dod','eta_elec_total'}
SWITCHES=dict.fromkeys(['stall','landing','to','cr','climb','turn','ceil'],True)
REQUIRES={'stall':'v_stall_req cl_max_clean','landing':'s_landing braking_decel_g','to':'s_takeoff h_to mu_ground cl_max_to','climb':'roc_sl v_climb','turn':'load_factor_turn v_turn h_turn','ceil':'roc_ceiling h_ceiling'}
def used(key,x):
 flags=x.get('constraints',SWITCHES)
 if key.startswith('ws_'):return False
 if key in ('cl_max_ldg','h_ldg'):return flags['stall'] or flags['landing']
 for name,fields in REQUIRES.items():
    if key in fields.split():return flags[name]
 e=x['engine_type'] or ''
 if key=='estimate_breakdown':return x['mtow_known']
 if x['mtow_known'] and not x.get('estimate_breakdown',True) and key in MASS_INPUTS:return False
 if key=='bypass_ratio':return e=='turbofan'
 if key=='eta_prop':return is_power_rated_engine(e)
 if key=='sfc_value':return e!='electric'
 if key.startswith('battery_') or key=='eta_elec_total':return e=='electric'
 if key=='mtow_input_kg':return x['mtow_known']
 return True
