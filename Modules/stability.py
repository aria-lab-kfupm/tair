# SPDX-License-Identifier: GPL-3.0-only
"""Stability and Control, source expressions retained (supplied stability_main.py / stability_core.py)."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import copy, math, os
import numpy as np
from TAIR import dataclass_inputs, ReportPayload, ReportSection, ReportTable, ReportAsset, ReportAlert

MODULE_ID = 'stability'
META = {'id': MODULE_ID, 'name': 'Stability', 'version': '0.1.0', 'capability': 'stability-control-derivatives', 'status': 'experimental', 'priority': 0}
DESCRIPTION = 'Static stability sign checks, static margin, dimensional stability derivatives, longitudinal and lateral state-space modes, transfer functions and modal response plots from aerodynamic derivatives and mass/geometry data.'
METHODOLOGY = ('Retains the supplied stability_core.py expressions: static sign checks, the compressed mode approximations '
               '(calc_stability_modes), the 4x4 longitudinal and lateral state matrices from coefficient derivatives, '
               'eigenanalysis, scipy ss2tf transfer functions and the modal response plots. Integration fixes approved by the '
               'project owner: rudder transfer functions read the rudder column of B (input index 1, was 0); '
               'g = 9.80665 from the constants list (was hardcoded 9.81); roll and spiral values are labelled and plotted as '
               'eigenvalues [1/s] (the supplied plot treated them as time constants and drew a stable mode growing); figures are '
               'saved, never plt.show(); no directory is created at import. The duplicate input blocks of the supplied script '
               '(x_cg/x_np, Cm_q, CL_q, CL_de, Cm_de, Cl_da, U0 typed twice with diverging values) collapse to one value each; '
               'x_cg = 0.25 and x_np = 0.35 (MAC fractions) are retained, the pair consistent with -Cm_alpha/CL_alpha. The '
               'dimensional derivatives are computed from the coefficient inputs and produced as outputs (approved producer '
               'role); the compressed mode calculation consumes them. M_alpha_dot and Z_alpha_dot are added with the '
               'same conversion forms as M_q and Z_q so the produced set covers the flying_qualities inputs; Y_r is derived '
               'from CY_r with the Y_beta form (the supplied script typed it).')
LIMITATIONS = ['Syntax/software integration review, not scientific validation.',
               'Z_alpha keeps the supplied form -(qS/m)*CL_alpha; the +CD0 trim-drag term agreed with flying_qualities is APPROVED by the owner and applied to stability_source_core.py.',
               'calc_stability_modes zeta_sp keeps the supplied Z_q/U0 form; the textbook Z_alpha/U0 form is APPROVED by the owner and applied to stability_source_core.py.',
               'The compressed (approximate) modes and the state-space eigenanalysis are both reported; where they differ the state-space values are the fuller model.',
               'CG and neutral point use MAC fractions from the MAC leading edge. Automatic transfer requires matching CAD, current Mass loading and, for neutral point, compatible connected Aero derivatives; otherwise enter them explicitly.',
               'Transfer functions are SISO reads of the state model (scipy ss2tf), not standalone derivations.',
               'Canonical mappings, axes and datum TO BE CONFIRMED.']
ASSUMPTIONS = ['Source nondimensional derivative conventions retained (per radian).',
               'Flat-earth rigid-body 4-state longitudinal (u, alpha, q, theta) and lateral (beta, p, r, phi) models as supplied.',
               'An off switch does not ask for its check inputs. Supplied coefficients still serve the independent dynamics; results that need missing coefficients are not calculated.']
REFERENCES = ['Source docstring citations retained in stability_source_core.py; exact editions/pages and independent verification TO BE CONFIRMED.',
              'MIT 16.333 Aircraft Stability and Control, Lecture 2, pp. 2-9 to 2-10: stick-fixed neutral point from paired lift and pitching-moment slopes, https://ocw.mit.edu/courses/16-333-aircraft-stability-and-control-fall-2004/99dac83da0ad7eb8906ebac40e9e6ae1_lecture_2.pdf']
DEPENDENCIES = ['numpy', 'matplotlib', 'scipy']
ALIASES = {}
REPORT_SPEC = {'sections': ['Stability checks', 'Static margin and dimensional derivatives', 'Modes', 'Transfer functions', 'Plots', 'Method and limitations'], 'renderer': 'shared rep_core'}


# -*- coding: utf-8 -*-
"""Stability and Control source math, retained from the supplied stability_core.py.

Approved fixes applied at integration ("fix the issues you
mentioned please"):
- C3: g is not hardcoded 9.81; G0 = 9.80665 (constants list g0).
- C4: roll and spiral values are eigenvalues lambda [1/s], not time constants.
  plot_1st_mode_response takes the eigenvalue and plots exp(lambda*t); a
  stable eigenvalue decays, an unstable one grows and is labelled as such.
- C5: plot helpers save the figure and never call plt.show(); they take the
  output directory instead of writing to a hardcoded folder.
- C6: no os.makedirs at import; no filesystem side effects at import time.
Held out (his confirmation pending): Z_alpha +CD0 trim-drag term (C10) and the
calc_stability_modes zeta_sp Z_q/U0 -> Z_alpha/U0 form (C11) stay as supplied.
"""
import numpy as np

G0 = 9.80665   # constants list g0 (his decision): standard gravity [m/s^2]


def static_stability(Cm_a, Cl_b, Cn_b, x_cg, x_np):
    return {
        'Pitch_Stable': Cm_a < 0,
        'Dihedral_Effect': Cl_b < 0,
        'Directional_Stable': Cn_b > 0,
        'Static_Margin_stable': (x_np - x_cg) > 0,
        'Static_Margin': (x_np - x_cg),
    }


def static_stability_all(Cm_a, x_bar_cg, x_bar_np,
                         CD_adot, Cm_adot, CL_adot,
                         Cm_q, CL_q,
                         Cm_de, CL_de,
                         Cl_b, Cy_b, Cn_b,
                         Cl_p, Cy_p,
                         Cl_r, Cy_r, Cn_r,
                         Cl_da,
                         Cl_dr, Cy_dr, Cn_dr):
    """Compute static stability metrics"""
    return {
        "Pitch_Stable Cm_a < 0": Cm_a < 0,
        "Dihedral_Effect Cl_b < 0": Cl_b < 0,
        "side_Effect CY_b < 0": Cy_b < 0,
        "Directional_Stable Cn_b > 0": Cn_b > 0,
        "Static_Margin": x_bar_np - x_bar_cg,

        # Alpha-dot derivatives
        "CD_adot > 0": CD_adot > 0,
        "Static_Stability  Cm_adot < 0": Cm_adot < 0,
        "Lift_Curve_Slope  CL_adot > 0": CL_adot > 0,

        # Pitch-rate derivatives
        "Pitch_Damping  Cm_q < 0": Cm_q < 0,
        "CL_q > 0": CL_q > 0,

        # Elevator control derivatives
        "Elevator_Control  Cm_de < 0": Cm_de < 0,
        "CL_de > 0": CL_de > 0,

        # Static stability
        "Lateral_Static_Stability  Cl_b < 0": Cl_b < 0,
        "Sideforce_Sideslip        Cy_b < 0": Cy_b < 0,
        "Directional_Stability     Cn_b > 0": Cn_b > 0,

        # Roll/Yaw damping
        "Roll_Damping  Cl_p < 0": Cl_p < 0,
        "Cy_p < 0": Cy_p < 0,

        "Cross_Derivative  Cl_r > 0": Cl_r > 0,
        "Cy_r > 0": Cy_r > 0,
        "Yaw_Damping  Cn_r < 0": Cn_r < 0,

        # Aileron control
        "Aileron_Control  Cl_da > 0": Cl_da > 0,

        # Rudder control
        "Cl_dr > 0": Cl_dr > 0,
        "Cy_dr > 0": Cy_dr > 0,
        "Rudder_Control  Cn_dr < 0": Cn_dr < 0,
    }


def calc_stability_modes(M_alpha, M_alphadot, Z_alpha, Z_alpha_dot, M_q, Z_q, Z_u, U0, g,
                         X_u, X_Tu,
                         N_beta, Y_beta, L_beta, L_r, N_r, Y_r, L_p, U1):
    """Compressed stability modes: short-period, phugoid, dutch-roll, roll, spiral.

    Supplied form retained. NOTE (held out, his confirmation pending): the
    textbook zeta_sp uses Z_alpha/U0 where this form uses Z_q/U0."""

    # Short-period
    omega_sp = np.sqrt((Z_alpha * M_q / U0) - M_alpha)
    zeta_sp = -(M_q + Z_alpha / U0 + M_alphadot) / (2 * omega_sp)   # textbook form Z_alpha/U0

    # Phugoid
    omega_ph = np.sqrt(-Z_u * g / U0)
    zeta_ph = -(X_u - X_Tu) / (2 * omega_ph)

    # Dutch roll (book form)
    omega_dr = np.sqrt(N_beta + (Y_beta * N_r - N_beta * Y_r) / U1)
    zeta_dr = -(N_r + Y_beta / U1) / (2 * omega_dr)

    # Roll mode
    T_roll = -1 / L_p

    # Spiral mode
    T_spiral = (L_beta * N_r - N_beta * L_r) / (L_p * N_beta)

    return {
        "Short_Period_omega": omega_sp,
        "Short_Period_zeta": zeta_sp,
        "Phugoid_omega": omega_ph,
        "Phugoid_zeta": zeta_ph,
        "Dutch_Roll_omega": omega_dr,
        "Dutch_Roll_zeta": zeta_dr,
        "Roll_Time_Constant": T_roll,
        "Spiral_Time_Constant": T_spiral,
    }


def lon_dimensional(m, Iy, S, cbar, rho, U0,
                    CL0, CD0,
                    CL_alpha, CD_alpha, Cm_alpha,
                    CL_q, Cm_q,
                    CL_de, Cm_de,
                    CL_adot=0.0, Cm_adot=0.0):
    """Dimensional longitudinal derivatives from the coefficient derivatives.

    Supplied lon_state_matrix conversions, with M_alphadot and Z_alphadot added
    (approved producer role, C12: same qSc^2/(2IyU0) and -qSc/(2mU0) forms as
    M_q and Z_q with the alpha-dot derivatives)."""
    qbar = 0.5 * rho * U0 ** 2
    QS = qbar * S
    QS_m = QS / m
    QS_c = QS * cbar
    QS_c_Iy = QS_c / Iy

    d = {}
    d['X_u'] = -(QS_m / U0) * (2 * CD0)
    d['X_alpha'] = -(QS_m) * CD_alpha
    d['Z_u'] = -(QS_m / U0) * (2 * CL0)
    d['Z_alpha'] = -(QS_m) * (CL_alpha + CD0)   # includes the +CD0 trim-drag term, same form as flying_qualities
    d['Z_q'] = -(QS_m * cbar / (2 * U0)) * CL_q
    d['M_alpha'] = (QS_c_Iy) * Cm_alpha
    d['M_q'] = (QS_c * cbar / (2 * Iy * U0)) * Cm_q
    d['Z_de'] = -(QS_m) * CL_de
    d['M_de'] = (QS_c_Iy) * Cm_de
    d['Z_alpha_dot'] = -(QS_m * cbar / (2 * U0)) * CL_adot
    d['M_alpha_dot'] = (QS_c * cbar / (2 * Iy * U0)) * Cm_adot
    return d


def lat_dimensional(m, Ix, Iz, S, b, rho, U0,
                    CY_beta, Cl_beta, Cn_beta,
                    Cl_p, Cl_r, Cn_p, Cn_r,
                    CY_dr, Cl_da, Cl_dr, Cn_da, Cn_dr):
    """Dimensional lateral-directional derivatives from the coefficient derivatives (supplied lat_state_matrix conversions)."""
    qbar = 0.5 * rho * U0 ** 2
    QS = qbar * S
    QS_b = QS * b
    QS_b2 = QS * b ** 2

    d = {}
    d['Y_beta'] = QS * CY_beta / m
    d['L_beta'] = QS_b * Cl_beta / Ix
    d['N_beta'] = QS_b * Cn_beta / Iz
    d['L_p'] = QS_b2 * Cl_p / (2 * Ix * U0)
    d['L_r'] = QS_b2 * Cl_r / (2 * Ix * U0)
    d['N_p'] = QS_b2 * Cn_p / (2 * Iz * U0)
    d['N_r'] = QS_b2 * Cn_r / (2 * Iz * U0)
    d['Y_dr'] = QS * CY_dr / m
    d['L_da'] = QS_b * Cl_da / Ix
    d['L_dr'] = QS_b * Cl_dr / Ix
    d['N_da'] = QS_b * Cn_da / Iz
    d['N_dr'] = QS_b * Cn_dr / Iz
    return d


def lon_state_matrix(d, U0, g=G0):
    """Assemble the supplied longitudinal 4x4 state matrix from the dimensional derivatives."""
    A = np.array([
        [d['X_u'], d['X_alpha'], 0, -g],
        [d['Z_u'] / U0, d['Z_alpha'] / U0, 1 + d['Z_q'] / U0, 0],
        [0, d['M_alpha'], d['M_q'], 0],
        [0, 0, 1, 0],
    ])
    B = np.array([
        [0],
        [d['Z_de'] / U0],
        [d['M_de']],
        [0],
    ])
    return A, B


def lat_state_matrix(d, U0, g=G0):
    """Assemble the supplied lateral-directional 4x4 state matrix from the dimensional derivatives."""
    A = np.array([
        [d['Y_beta'] / U0, 0, -1, g / U0],
        [d['L_beta'], d['L_p'], d['L_r'], 0],
        [d['N_beta'], d['N_p'], d['N_r'], 0],
        [0, 1, 0, 0],
    ])
    B = np.array([
        [0, d['Y_dr'] / U0],
        [d['L_da'], d['L_dr']],
        [d['N_da'], d['N_dr']],
        [0, 0],
    ])
    return A, B


def mode_props(lam):
    wn = np.abs(lam)
    zeta = -np.real(lam) / wn
    return wn, zeta


def _longitudinal_roots(eig):
    pairs = sorted((z for z in eig if np.imag(z) > 1e-6), key=abs)
    # Without two oscillatory pairs their identities cannot be assigned by
    # relative frequency. Keep the raw spectrum; don't duplicate the pair.
    return (pairs[-1], pairs[0]) if len(pairs) >= 2 else (None, None)


def _lateral_roots(eig):
    pairs = [z for z in eig if np.imag(z) > 1e-6]
    real = sorted(float(np.real(z)) for z in eig if abs(np.imag(z)) <= 1e-6)
    dr = pairs[0] if len(pairs) == 1 else None
    return (dr, real[0], real[-1]) if len(real) >= 2 else (dr, None, None)


def longitudinal_modes(A):
    eig = np.linalg.eigvals(A)
    short, phugoid = _longitudinal_roots(eig)
    wn_s, zeta_s = mode_props(short) if short is not None else (None, None)
    wn_p, zeta_p = mode_props(phugoid) if phugoid is not None else (None, None)
    return wn_s, zeta_s, wn_p, zeta_p, eig


def lateral_modes(A):
    eig = np.linalg.eigvals(A)
    dr, roll, spiral = _lateral_roots(eig)
    wn_dr, zeta_dr = mode_props(dr) if dr is not None else (None, None)
    return wn_dr, zeta_dr, roll, spiral, eig


##############################################
#    PLOTTING (save only, never plt.show; C5)
##############################################

def plot_2nd_mode_response(wn, zeta, path, title="Mode Response"):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t_end = 40 * np.pi / (wn * np.sqrt(max(1e-12, 1 - zeta * zeta)))
    t = np.linspace(0, t_end, 2000)
    wd = wn * np.sqrt(max(0, 1 - zeta ** 2))
    y = np.exp(-zeta * wn * t) * np.cos(wd * t)
    fig = plt.figure(figsize=(10, 5))
    plt.plot(t, y, lw=2)
    plt.title(f"{title} | wn={wn:.3f} rad/s, zeta={zeta:.3f}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_1st_mode_response(lam, path, title="First Order Response"):
    """Roll/spiral modal response from the EIGENVALUE lambda [1/s] (C4 fix).

    y = exp(lambda*t): a stable eigenvalue (lambda < 0) decays with time
    constant tau = -1/lambda; an unstable one (lambda > 0) grows and the plot
    says so. The supplied code treated the eigenvalue as tau and computed
    exp(-t/tau), which grows for a stable mode."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t_end = 5.0 / abs(lam)
    t = np.linspace(0, t_end, 2000)
    y = np.exp(lam * t)
    fig = plt.figure(figsize=(10, 5))
    plt.plot(t, y, lw=2)
    if lam < 0:
        plt.title(f"{title} | eigenvalue lambda={lam:.3f} 1/s, tau={-1.0 / lam:.3f} s (stable, decaying)")
    else:
        plt.title(f"{title} | eigenvalue lambda={lam:.3f} 1/s (UNSTABLE, growing response)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_eigenvalues(eig_lon, eig_lat, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    short, phugoid = _longitudinal_roots(eig_lon)
    dr, roll, spiral = _lateral_roots(eig_lat)
    fig = plt.figure(figsize=(8, 8))
    tagged = [('Short Period', short, 'b'), ('Phugoid', phugoid, 'r'),
              ('Dutch Roll', dr, 'm'), ('Roll', roll, 'g'), ('Spiral', spiral, 'orange')]
    used = set()
    for label, root, color in tagged:
        if root is None: continue
        roots = [root, np.conj(root)] if np.imag(root) else [root]
        used.update(roots)
        plt.scatter(np.real(roots), np.imag(roots), c=color, s=120, label=label)
    unidentified = [z for z in (*eig_lon, *eig_lat) if z not in used]
    if unidentified:
        plt.scatter(np.real(unidentified), np.imag(unidentified), c='grey', s=90, label='Other / unclassified')

    plt.axhline(0, color='k')
    plt.axvline(0, color='k')
    plt.xlabel('Real')
    plt.ylabel('Imaginary')
    plt.title('Aircraft Modes in Complex Plane')
    plt.grid(True)
    plt.legend()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

import sys
_src=sys.modules[__name__]

G0 = _src.G0   # constants list g0 = 9.80665 (his decision)

CHECK_FIELDS = {'pitch_stability': ('Pitch stability', 'Pitch stable (Cm_alpha < 0)'),
                'dihedral_effect': ('Dihedral effect', 'Dihedral effect stable (Cl_beta < 0)'),
                'directional_stability': ('Directional stability', 'Directional stable (Cn_beta > 0)'),
                'sideforce_sense': ('Sideforce sense', 'Sideforce sense ok (Cy_beta < 0)'),
                'elevator_sign': ('Elevator sign check', 'Elevator sign ok (Cm_de < 0, CL_de > 0)'),
                'aileron_sign': ('Aileron sign check', 'Aileron sign ok (Cl_da > 0)'),
                'rudder_sign': ('Rudder sign check', 'Rudder sign ok (Cn_dr < 0)'),
                'alpha_dot_damping': ('Alpha-dot damping', 'Alpha-dot damping ok (Cm_adot < 0)'),
                'pitch_rate_damping': ('Pitch-rate damping', 'Pitch-rate damping ok (Cm_q < 0)'),
                'spiral_mode': ('Spiral mode check', 'Spiral mode stable (eigenvalue < 0)')}

DEFAULTS = {'checks': {'pitch_stability': True, 'dihedral_effect': True, 'directional_stability': True, 'sideforce_sense': True, 'elevator_sign': True,
                       'aileron_sign': False, 'rudder_sign': True, 'alpha_dot_damping': False, 'pitch_rate_damping': True, 'spiral_mode': True},
            'flight_condition': {'U0_mps': '', 'X_Tu_1ps': '', 'trim_elevator_deg': 0.0},
            'mass_inertia': {'m_kg': '', 'Ix_kgm2': '', 'Iy_kgm2': '', 'Iz_kgm2': ''},
            'wing_geometry': {'S_m2': '', 'cbar_m': '', 'b_m': '', 'x_cg_mac': '', 'x_np_mac': ''},
            'longitudinal_derivatives': {'CL0': '', 'Cm0': '', 'CD0': '', 'CL_alpha': '', 'CD_alpha': '', 'Cm_alpha': '',
                                         'CL_q': '', 'Cm_q': '', 'CL_adot': '', 'Cm_adot': '', 'CD_adot': '', 'CL_de': '', 'Cm_de': ''},
            'lateral_derivatives': {'CY_beta': '', 'Cl_beta': '', 'Cn_beta': '', 'Cl_p': '', 'Cy_p': '',
                                    'Cl_r': '', 'Cy_r': '', 'Cn_r': '', 'Cn_p': '',
                                    'Cl_da': '', 'Cn_da': '', 'CY_dr': '', 'Cl_dr': '', 'Cn_dr': ''}}

_GROUPS = (('checks', 'Stability checks'), ('plots', 'Response plots'), ('flight_condition', 'Flight condition'), ('mass_inertia', 'Mass and inertia'),
          ('wing_geometry', 'Wing geometry and CG'), ('longitudinal_derivatives', 'Longitudinal derivatives'), ('lateral_derivatives', 'Lateral derivatives'))

_LABELS = {'flight_condition': {'U0_mps': 'Trim speed U0 [m/s]', 'X_Tu_1ps': 'Thrust speed derivative X_Tu [1/s]', 'trim_elevator_deg':'Fixed elevator deflection for trim estimate [deg]'},
           'mass_inertia': {'m_kg': 'Mass [kg]', 'Ix_kgm2': 'Ixx [kg m^2]', 'Iy_kgm2': 'Iyy [kg m^2]', 'Iz_kgm2': 'Izz [kg m^2]'},
           'wing_geometry': {'S_m2': 'Wing area [m^2]', 'cbar_m': 'Mean aerodynamic chord [m]', 'b_m': 'Wing span [m]',
                             'x_cg_mac': 'CG position [MAC fraction]', 'x_np_mac': 'Neutral point [MAC fraction]'},
           'longitudinal_derivatives': {k: k + ' [1/rad]' for k in DEFAULTS['longitudinal_derivatives'] if k not in ('CL0', 'CD0')} | {'CL0': 'Lift at 0° angle of attack (CL0) [-]', 'CD0': 'Zero-lift drag coefficient (CD0) [-]', 'Cm0':'Pitching moment at zero angle of attack (Cm0) [-]'},
           'lateral_derivatives': {k: k + ' [1/rad]' for k in DEFAULTS['lateral_derivatives']}}
CHECK_LABELS = {k: v[0] for k, v in CHECK_FIELDS.items()}
_LON, _LAT = 'longitudinal_derivatives', 'lateral_derivatives'
CHECK_INPUTS = {
    'pitch_stability': (_LON, ('Cm_alpha',)),
    'dihedral_effect': (_LAT, ('Cl_beta',)),
    'directional_stability': (_LAT, ('Cn_beta',)),
    'sideforce_sense': (_LAT, ('CY_beta',)),
    'elevator_sign': (_LON, ('CL_de', 'Cm_de')),
    'aileron_sign': (_LAT, ('Cl_da', 'Cn_da')),
    'rudder_sign': (_LAT, ('CY_dr', 'Cl_dr', 'Cn_dr')),
    'alpha_dot_damping': (_LON, ('CL_adot', 'Cm_adot', 'CD_adot')),
    'pitch_rate_damping': (_LON, ('CL_q', 'Cm_q')),
    'spiral_mode': (_LAT, ('Cl_p', 'Cl_r', 'Cn_p', 'Cn_r')),
}
# These coefficients are displayed at their own sign check, but also feed the
# full lateral state matrix used by the spiral check (not the compressed formula).
_SPIRAL_SHARED = {'dihedral_effect', 'directional_stability', 'sideforce_sense'}
_FIELD_SWITCHES = {(group, k): ((toggle, 'spiral_mode') if toggle in _SPIRAL_SHARED else (toggle,))
                   for toggle, (group, keys) in CHECK_INPUTS.items() for k in keys}


def _is_required(ch, group, key):
    return any(ch.get(t, DEFAULTS['checks'][t]) is True for t in _FIELD_SWITCHES.get((group, key), ()))


def _is_check_input(group, key):
    return (group, key) in _FIELD_SWITCHES


def form_layout(window):
    """Move existing editors, not their data, so save/load/undo/source tags survive."""
    from PySide6.QtWidgets import QLabel

    checks = window.editors['checks']
    target = checks.layout()
    order = 0
    for toggle, (group, keys) in CHECK_INPUTS.items():
        switch = checks.fields[toggle][0]
        switch.setMinimumHeight(24)
        target.takeRow(switch)
        target.insertRow(order, switch)
        order += 1
        editor = window.editors[group]
        for key in keys:
            field = editor.fields[key][0]
            label = editor.field_labels[key]
            editor.layout().takeRow(field)
            target.insertRow(order, label, field)
            order += 1
        if toggle == 'spiral_mode':
            note = QLabel('Also uses the dihedral, directional and sideforce coefficients above.')
            note.setWordWrap(True)
            target.insertRow(order, note)
            switch.currentIndexChanged.connect(lambda *_: note.setVisible(switch.currentData() is True))
            note.setVisible(switch.currentData() is True)
            order += 1


def _metadata(kind, unit, description):
    return {'type': kind, 'unit': unit, 'description': description, 'required': True, 'canonical_id': 'TO BE CONFIRMED', 'aircraft_path': None,
            'conventions': {'source': 'Supplied stability core/main', 'datum': 'TO BE CONFIRMED'}}


@dataclass
class Inputs:
    checks: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS['checks']), metadata=_metadata('object', 'declared per field', 'Stability check switches.'))
    plots: dict = field(default_factory=lambda: dict(PLOT_DEFAULTS), metadata={**_metadata('object','on/off','Select step, impulse, Bode, Nyquist and modal plots.'),'required':False})
    flight_condition: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS['flight_condition']), metadata=_metadata('object', 'declared per field', 'Trim flight condition.'))
    mass_inertia: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS['mass_inertia']), metadata=_metadata('object', 'declared per field', 'Mass and inertia at the flight condition.'))
    wing_geometry: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS['wing_geometry']), metadata=_metadata('object', 'declared per field', 'Wing reference geometry; CG and neutral point as MAC fractions.'))
    longitudinal_derivatives: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS['longitudinal_derivatives']), metadata=_metadata('object', 'declared per field', 'Longitudinal coefficient derivatives [1/rad].'))
    lateral_derivatives: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS['lateral_derivatives']), metadata=_metadata('object', 'declared per field', 'Lateral-directional coefficient derivatives [1/rad].'))


PLOT_DEFAULTS = {'step': True, 'impulse': False, 'bode': False, 'nyquist': False, 'modes': True}
# Plot switches are presentation choices. They do not change the linear model.
INPUTS = dataclass_inputs(Inputs)


@dataclass
class Outputs:
    checks: dict = field(default_factory=dict, metadata=_metadata('object', 'true/false', 'Static stability check rows, one per enabled check switch.'))
    static_margin: float = field(default=0.0, metadata=_metadata('number', 'MAC fraction', 'Static margin x_np - x_cg.'))
    dimensional_longitudinal: dict = field(default_factory=dict, metadata=_metadata('object', 'mixed', 'Dimensional longitudinal derivatives (producer role).'))
    dimensional_lateral: dict = field(default_factory=dict, metadata=_metadata('object', 'mixed', 'Dimensional lateral-directional derivatives (producer role).'))
    modes: dict = field(default_factory=dict, metadata=_metadata('object', 'mixed', 'State-space and compressed mode characteristics and eigenvalues.'))
    trim: dict = field(default_factory=dict, metadata=_metadata('object','mixed','Effective speed, predicted pitch trim, and stick-fixed neutral point.'))
    transfer_functions: dict = field(default_factory=dict, metadata=_metadata('object', 'mixed', 'SISO transfer functions from the state models (scipy ss2tf).'))


OUTPUTS = dataclass_inputs(Outputs)
EXAMPLE_INPUTS = copy.deepcopy(DEFAULTS)   # the Load-preset example carries real example numbers; the DEFAULTS stay blank on purpose (never invent aircraft values)
EXAMPLE_INPUTS.update({'flight_condition': {'U0_mps': 80.0, 'X_Tu_1ps': 0.0},
                       'mass_inertia': {'m_kg': 1200.0, 'Ix_kgm2': 1000.0, 'Iy_kgm2': 2500.0, 'Iz_kgm2': 2000.0},
                       'wing_geometry': {'S_m2': 16.0, 'cbar_m': 1.6, 'b_m': 10.0, 'x_cg_mac': 0.25, 'x_np_mac': 0.35},
                       'longitudinal_derivatives': {'CL0': 0.40, 'CD0': 0.03, 'CL_alpha': 5.5, 'CD_alpha': 0.30, 'Cm_alpha': -0.80,
                                                    'CL_q': 7.5, 'Cm_q': -18.0, 'CL_adot': 3.8, 'Cm_adot': -4.5, 'CD_adot': 0.02, 'CL_de': 0.40, 'Cm_de': -1.20},
                       'lateral_derivatives': {'CY_beta': -0.75, 'Cl_beta': -0.08, 'Cn_beta': 0.12, 'Cl_p': -0.50, 'Cy_p': -0.05,
                                               'Cl_r': 0.10, 'Cy_r': 0.20, 'Cn_r': -0.15, 'Cn_p': -0.02,
                                               'Cl_da': 0.25, 'Cn_da': 0.01, 'CY_dr': 0.15, 'Cl_dr': 0.03, 'Cn_dr': -0.08}})


UI_SPEC = {
           'labels': {g: t for g, t in _GROUPS},
           'collapsed': ['flight_condition', 'mass_inertia', 'wing_geometry', 'lateral_derivatives'],
           'nested': {'plots': {k:{'label':label,'widget':'toggle'} for k,label in zip(PLOT_DEFAULTS,('Step responses','Impulse responses','Bode plots','Nyquist diagrams','Modal responses and eigenvalue map'))}, 'checks': {k: {'label': v} for k, v in CHECK_LABELS.items()},
                      **{g: {k: {'label': lab} for k, lab in _LABELS[g].items()} for g in _LABELS}}}

NESTED_FIELDS = {g: {k: v for k, v in _LABELS[g].items()} for g in _LABELS}
NESTED_FIELDS['checks'] = CHECK_LABELS


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def trim_conditions(inputs, rho):
    """Stick-fixed, level-flight pitch trim in the linear coefficient range.

    Etkin and Reid, Dynamics of Flight, 3rd ed., chapter 2. Moments and lift
    slopes must refer to the same aircraft configuration and moment datum.
    """
    wg,ld,fc = (inputs[k] for k in ('wing_geometry',_LON,'flight_condition'))
    xac = 0.25  # Wing aerodynamic center, measured from the MAC leading edge.
    xcg, xnp = wg.get('x_cg_mac'),None
    cla,cma = ld.get('CL_alpha'),ld.get('Cm_alpha')
    if not _finite(xnp) and _finite(xcg) and _finite(cla) and abs(cla)>1e-9 and _finite(cma):
        xnp = xcg - cma/cla
    alpha = speed = cl = None
    cm0,cmde,cl0,clde = (ld.get(k) for k in ('Cm0','Cm_de','CL0','CL_de'))
    mass,S = inputs['mass_inertia'].get('m_kg'),wg.get('S_m2')
    de = fc.get('trim_elevator_deg',0.0)
    if all(_finite(v) for v in (cm0,cma,cla,cl0,de,mass,S,rho)) and abs(cma)>1e-9 and min(mass,S,rho)>0:
        de = math.radians(de)
        if de==0 or all(_finite(v) for v in (cmde,clde)):
            alpha = -(cm0 + (cmde*de if de else 0.0))/cma
            cl = cl0 + cla*alpha + (clde*de if de else 0.0)
            if cl>0:speed = math.sqrt(2*mass*G0/(rho*S*cl))
    return {'aerodynamic_center_mac':xac,'neutral_point_mac':xnp if _finite(xnp) else None,'trim_alpha_deg':math.degrees(alpha) if alpha is not None else None,
            'CL_fixed_elevator_trim':cl,'predicted_speed_mps':speed,'speed_mps':fc.get('U0_mps') if _finite(fc.get('U0_mps')) else speed}


def validate(inputs):
    issues = []
    ch = inputs.get('checks', {})
    if not isinstance(ch, dict): return ['checks: an object required.']
    for key, default in DEFAULTS['checks'].items():
        if not isinstance(ch.get(key, default), bool): issues.append('checks.' + key + ': true/false required.')
    for group in DEFAULTS:
        if group == 'checks': continue
        vals = inputs.get(group, {})
        if not isinstance(vals, dict):
            issues.append(group + ': an object required.')
            continue
        for key in DEFAULTS[group]:
            if vals.get(key) in ('',None) and (group in (_LON,_LAT) or key in ('U0_mps','X_Tu_1ps','x_np_mac','x_cg_mac','trim_elevator_deg')):continue
            if not _finite(vals.get(key)): issues.append(group + '.' + key + ': a finite number required.')
    if issues: return issues
    fc, mi, wg = inputs['flight_condition'], inputs['mass_inertia'], inputs['wing_geometry']
    from TAIR import load
    speed=trim_conditions(inputs,float(load()['air_density']))['speed_mps']
    if speed is None:issues.append('flight_condition.U0_mps: enter trim TAS or supply enough data to solve the fixed-elevator trim (CL0, Cm0, CL_alpha, Cm_alpha, mass, wing area and density).')
    for label, v in (('flight_condition.U0_mps', speed if speed is not None else 1.0),
                     ('mass_inertia.m_kg', mi['m_kg']), ('mass_inertia.Ix_kgm2', mi['Ix_kgm2']), ('mass_inertia.Iy_kgm2', mi['Iy_kgm2']), ('mass_inertia.Iz_kgm2', mi['Iz_kgm2']),
                     ('wing_geometry.S_m2', wg['S_m2']), ('wing_geometry.cbar_m', wg['cbar_m']), ('wing_geometry.b_m', wg['b_m'])):
        if v <= 0: issues.append(label + ': a positive value required.')
    return issues




def _pl(x):
    if isinstance(x, dict): return {k: _pl(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_pl(v) for v in x]
    if isinstance(x, np.ndarray): return _pl(x.tolist())
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, (complex, np.complexfloating)): return {'real': _pl(float(np.real(x))), 'imag': _pl(float(np.imag(x)))}
    if isinstance(x, (float, np.floating, np.integer)): return float(x) if np.isfinite(x) else None
    return x


def polynomial(coefficients):
    terms = []
    for power, value in zip(range(len(coefficients)-1,-1,-1),coefficients):
        if abs(value)<1e-12:continue
        terms.append(f'{value:+.6g}'+('' if power==0 else '*s' if power==1 else f'*s^{power}'))
    return ' '.join(terms).lstrip('+') or '0'


def response_plots(functions, switches, out):
    from scipy import signal
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    files=[]
    for axis,channels in (('Longitudinal',{'de'}),('Lateral-directional',{'da','dr'})):
        group=[(name,tf) for name,tf in functions.items() if name.split('/')[1] in channels]
        if not group:continue
        for kind in ('step','impulse','bode','nyquist'):
            if not switches[kind]:continue
            fig=Figure(figsize=(10, max(3,2.5*((len(group)+1)//2))),tight_layout=True)
            for index,(name,tf) in enumerate(group):
                ax=fig.add_subplot((len(group)+1)//2,2,index+1)
                system=(tf['num'],tf['den'])
                poles=np.roots(tf['den']); scales=np.abs(poles);scales=scales[scales>1e-7]
                if kind in ('step','impulse'):
                    duration=min(120.,5/max(min(scales,default=1.0),0.04))
                    unstable=max((p.real for p in poles),default=0)
                    if unstable>0:duration=min(duration,10/unstable)
                    t,y=getattr(signal,kind)(system,T=np.linspace(0,duration,350))
                    ax.plot(t,y);ax.set_xlabel('Time [s]')
                else:
                    w=np.geomspace(max(min(scales,default=1.0)/100,1e-6),max(max(scales,default=1.0)*100,1),350)
                    w,h=signal.freqresp(system,w=w)
                    if kind=='bode':
                        ax.semilogx(w,20*np.log10(np.maximum(np.abs(h),1e-15)))
                        ax.set_xlabel('Frequency [rad/s]');ax.set_ylabel('Magnitude [dB]')
                        phase=ax.twinx();phase.semilogx(w,np.degrees(np.unwrap(np.angle(h))),color='tab:orange',alpha=.7);phase.set_ylabel('Phase [deg]')
                    else:
                        ax.plot(h.real,h.imag);ax.plot(h.real,-h.imag,linestyle='--')
                        ax.set_xlabel('Re G(jω)');ax.set_ylabel('Im G(jω)')
                ax.set_title(name);ax.grid(True,alpha=.35)
            path=out/(axis.lower()+'_'+kind+'.png');FigureCanvasAgg(fig);fig.savefig(path,dpi=125)
            files.append({'path':str(path.resolve()),'caption':axis+' '+kind+' responses'})
    return files


def _transfer_functions(A, B, states, channels):
    from scipy.signal import ss2tf
    if not np.isfinite(A).all(): return {}
    tfs = {}
    C = np.eye(len(states))
    D = np.zeros((1, 1))
    for i, ctrl in enumerate(channels):
        # Unknown control derivatives disable only that input channel, not A
        # or the other control's transfer functions.
        col = B[:, i:i + 1]
        if not np.isfinite(col).all(): continue
        for j, state in enumerate(states):
            num, den = ss2tf(A, col, C[j:j + 1], D, input=0)
            tol=128*np.finfo(float).eps*np.max(np.abs(num))
            numerator=np.trim_zeros(np.where(np.abs(num[0])<=tol,0.0,num[0]),'f')
            if not numerator.size:numerator=np.zeros(1)
            tfs[state + '/' + ctrl] = {'num': _pl(numerator), 'den': _pl(den),
                                      'expression': '(' + polynomial(numerator) + ') / (' + polynomial(den) + ')'}
    return tfs


def run(inputs, progress=None, cancel=None):
    submitted = copy.deepcopy(inputs)   # the engine requires the envelope inputs to equal the submitted ones
    issues = validate(inputs)
    if issues: raise ValueError('; '.join(issues))
    out = Path(os.environ.get('WB_OUTPUT_DIR', Path.cwd() / 'stability_Results')); out.mkdir(parents=True, exist_ok=True)
    ch = {**DEFAULTS['checks'], **inputs['checks']}
    fc, mi, wg = inputs['flight_condition'], inputs['mass_inertia'], inputs['wing_geometry']
    import sys as _s   # rho always comes from the common constants; it is never an input field
    _s.path.insert(0, str(Path(__file__).resolve().parent.parent / 'common'))
    from TAIR import load as _sc_load
    _rho_shared = float(fc.get('rho',_sc_load()['air_density']))
    def coefficients(group):
        vals = inputs[group]
        # NaN is internal only. It propagates unknown derivatives through the
        # existing expressions; it never becomes zero or a published number.
        return {k: float(vals[k]) if _finite(vals.get(k)) else np.nan for k in DEFAULTS[group]}
    ld, td = coefficients(_LON), coefficients(_LAT)
    trim=trim_conditions(inputs,_rho_shared)
    m, rho, U0 = mi['m_kg'], _rho_shared, trim['speed_mps']
    S, cbar, b = wg['S_m2'], wg['cbar_m'], wg['b_m']
    if progress: progress(10, 'Computing dimensional derivatives and state matrices.')

    dlon = _src.lon_dimensional(m, mi['Iy_kgm2'], S, cbar, rho, U0, (2*m*G0/(rho*U0**2*S)), ld['CD0'], ld['CL_alpha'], ld['CD_alpha'], ld['Cm_alpha'],
                                ld['CL_q'], ld['Cm_q'], ld['CL_de'], ld['Cm_de'], CL_adot=ld['CL_adot'], Cm_adot=ld['Cm_adot'])
    dlat = _src.lat_dimensional(m, mi['Ix_kgm2'], mi['Iz_kgm2'], S, b, rho, U0, td['CY_beta'], td['Cl_beta'], td['Cn_beta'],
                                td['Cl_p'], td['Cl_r'], td['Cn_p'], td['Cn_r'], td['CY_dr'], td['Cl_da'], td['Cl_dr'], td['Cn_da'], td['Cn_dr'])
    dlat['Y_r'] = 0.5 * rho * U0 ** 2 * S * td['Cy_r'] / m   # Y_beta form applied to Cy_r (the supplied script typed Y_r directly)
    A_lon, B_lon = _src.lon_state_matrix(dlon, U0, g=G0)
    A_lat, B_lat = _src.lat_state_matrix(dlat, U0, g=G0)

    if progress: progress(30, 'Eigenanalysis and compressed modes.')
    has_lon, has_lat = np.isfinite(A_lon).all(), np.isfinite(A_lat).all()
    wn_s, zeta_s, wn_p, zeta_p, eig_lon = _src.longitudinal_modes(A_lon) if has_lon else (None, None, None, None, [])
    wn_dr, zeta_dr, lam_roll, lam_spiral, eig_lat = _src.lateral_modes(A_lat) if has_lat else (None, None, None, None, [])
    with np.errstate(invalid='ignore', divide='ignore'):
        compressed = _src.calc_stability_modes(dlon['M_alpha'], dlon['M_alpha_dot'], dlon['Z_alpha'], dlon['Z_alpha_dot'], dlon['M_q'], dlon['Z_q'], np.float64(dlon['Z_u']), U0, G0,
                                               dlon['X_u'], fc['X_Tu_1ps'] if _finite(fc['X_Tu_1ps']) else np.nan,
                                               dlat['N_beta'], dlat['Y_beta'], dlat['L_beta'], dlat['L_r'], dlat['N_r'], dlat['Y_r'], np.float64(dlat['L_p']), U0)

    if progress: progress(50, 'Transfer functions.')
    tfs = {**_transfer_functions(A_lon, B_lon, ('u', 'alpha', 'q', 'theta'), ('de',)),
           **_transfer_functions(A_lat, B_lat, ('beta', 'p', 'r', 'phi'), ('da', 'dr'))}

    # Static checks: every row gated by its switch; switched-off checks report no rows.
    checks = {}
    if ch['pitch_stability']: checks['Pitch stable (Cm_alpha < 0)'] = bool(ld['Cm_alpha'] < 0)
    if ch['dihedral_effect']: checks['Dihedral effect stable (Cl_beta < 0)'] = bool(td['Cl_beta'] < 0)
    if ch['sideforce_sense']: checks['Sideforce sense ok (Cy_beta < 0)'] = bool(td['CY_beta'] < 0)
    if ch['directional_stability']: checks['Directional stable (Cn_beta > 0)'] = bool(td['Cn_beta'] > 0)
    if ch['alpha_dot_damping']:
        checks['CD_adot > 0'] = bool(ld['CD_adot'] > 0); checks['Cm_adot < 0'] = bool(ld['Cm_adot'] < 0); checks['CL_adot > 0'] = bool(ld['CL_adot'] > 0)
    if ch['pitch_rate_damping']:
        checks['Pitch damping (Cm_q < 0)'] = bool(ld['Cm_q'] < 0); checks['CL_q > 0'] = bool(ld['CL_q'] > 0)
    if ch['elevator_sign']:
        checks['Elevator control (Cm_de < 0)'] = bool(ld['Cm_de'] < 0); checks['CL_de > 0'] = bool(ld['CL_de'] > 0)
    for key, label, sense in (('Cl_p', 'Roll damping (Cl_p < 0)', -1), ('Cy_p', 'Cy_p < 0', -1),
                              ('Cl_r', 'Cross derivative (Cl_r > 0)', 1), ('Cy_r', 'Cy_r > 0', 1),
                              ('Cn_r', 'Yaw damping (Cn_r < 0)', -1)):
        if _finite(td[key]): checks[label] = td[key] * sense > 0
    if ch['aileron_sign']: checks['Aileron control (Cl_da > 0)'] = bool(td['Cl_da'] > 0)
    if ch['rudder_sign']:
        checks['Cl_dr > 0'] = bool(td['Cl_dr'] > 0); checks['Cy_dr > 0'] = bool(td['CY_dr'] > 0); checks['Rudder control (Cn_dr < 0)'] = bool(td['Cn_dr'] < 0)
    if ch['spiral_mode']:
        checks['Spiral mode stable (eigenvalue < 0)'] = None if lam_spiral is None else bool(lam_spiral < 0)
    neutral=trim['neutral_point_mac']
    static_margin = neutral - wg['x_cg_mac'] if neutral is not None and _finite(wg['x_cg_mac']) else (
        -ld['Cm_alpha']/ld['CL_alpha'] if _finite(ld['CL_alpha']) and abs(ld['CL_alpha'])>1e-9 and _finite(ld['Cm_alpha']) else None)
    switches = {**PLOT_DEFAULTS, **inputs.get('plots',{})}

    if progress: progress(70, 'Saving modal response plots.')
    files = []
    for name, wn, zeta in (() if not switches['modes'] else (('Short Period', wn_s, zeta_s), ('Phugoid', wn_p, zeta_p), ('Dutch Roll', wn_dr, zeta_dr))):
        if wn is not None and zeta is not None and wn > 0 and abs(zeta) < 1:
            p = out / ('response_' + name.lower().replace(' ', '_') + '.png')
            _src.plot_2nd_mode_response(float(wn), float(zeta), str(p), title=name)
            files.append({'path': str(p.resolve()), 'caption': name + ' second-order response'})
    for name, lam in (() if not switches['modes'] else (('Roll Mode', lam_roll), ('Spiral Mode', lam_spiral))):
        if lam is not None and abs(lam) > 1e-12:
            p = out / ('response_' + name.lower().replace(' ', '_') + '.png')
            _src.plot_1st_mode_response(float(lam), str(p), title=name)
            files.append({'path': str(p.resolve()), 'caption': name + ' first-order response (eigenvalue form)'})
    if switches['modes'] and (has_lon or has_lat):
        p = out / 'eigenvalue_map.png'
        _src.plot_eigenvalues(eig_lon, eig_lat, str(p))
        files.append({'path': str(p.resolve()), 'caption': 'Aircraft modes in the complex plane'})

    files.extend(response_plots(tfs, switches, out))
    modes = {'state_space': {'short_period': {'wn_radps': _pl(wn_s), 'zeta': _pl(zeta_s)}, 'phugoid': {'wn_radps': _pl(wn_p), 'zeta': _pl(zeta_p)},
                             'dutch_roll': {'wn_radps': _pl(wn_dr), 'zeta': _pl(zeta_dr)},
                             'roll_eigenvalue_1ps': _pl(lam_roll), 'spiral_eigenvalue_1ps': _pl(lam_spiral),
                             'eig_lon': _pl(list(eig_lon)), 'eig_lat': _pl(list(eig_lat))},
             'compressed': _pl(compressed)}
    outputs = {'checks': checks, 'static_margin': _pl(static_margin),
               'dimensional_longitudinal': _pl(dlon), 'dimensional_lateral': _pl(dlat),
               'modes': modes, 'transfer_functions': tfs, 'trim':trim}
    outputs['state_space']={}
    for label,A,B,states,controls in [('Longitudinal',A_lon,B_lon,['u','alpha','q','theta'],['de']),('Lateral',A_lat,B_lat,['beta','p','r','phi'],['da','dr'])]:
        if not np.isfinite(A).all() or not np.isfinite(B).all():
            bad=[k for k,v in (dlon if label=='Longitudinal' else dlat).items() if not _finite(v)]
            raise ValueError(label+' invalid derivatives — '+', '.join(bad) if bad else label+' matrix is not finite. Check speed, mass, inertia and reference dimensions.')
        outputs['state_space'][label]=dict(states=states,controls=controls,A=A.tolist(),B=B.tolist(),C=np.eye(len(A)).tolist(),D=np.zeros_like(B).tolist())
    outputs['operating_point']=fc
    warnings = ['Engineering source references and canonical mappings remain TO BE CONFIRMED.',
                'The applied formulas include the +CD0 term in Z_alpha and use Z_alpha/U0 in the compressed short-period damping ratio.',
                'CG and neutral point are MAC fractions from the MAC leading edge; no quarter-chord or mismatched-datum fallback is used.']
    if not all(ch.values()):
        warnings.append('Checks switched off are omitted. Missing off-check coefficients are not assumed zero; dependent results are not calculated.')
    if not (has_lon and has_lat):
        warnings.append('State-space modes and transfer functions for an axis require a complete state matrix. Missing coefficients prevented a complete ' +
                        ('longitudinal and lateral matrix.' if not has_lon and not has_lat else 'longitudinal matrix.' if not has_lon else 'lateral matrix.'))
    if has_lon and wn_s is None:
        warnings.append('The longitudinal spectrum has fewer than two oscillatory pairs. Short-period and phugoid labels are not inferred from it.')
    if ch['spiral_mode'] and lam_spiral is None:
        warnings.append('The full lateral model has no identifiable spiral eigenvalue.')
    if progress: progress(100, 'Done.')
    return {'meta': {}, 'inputs': submitted, 'outputs': outputs, 'files': files, 'warnings': warnings, 'errors': [], 'status': 'completed', 'timing': {}, 'provenance': {}}


def result_view(result):
    o = result['outputs']
    m = o['modes']['state_space']
    summary = [{'name': 'Static margin', 'value': o['static_margin'], 'unit': 'MAC fraction'},
               {'name': 'Short period natural frequency', 'value': m['short_period']['wn_radps'], 'unit': 'rad/s'},
               {'name': 'Short period damping ratio', 'value': m['short_period']['zeta'], 'unit': '-'},
               {'name': 'Phugoid natural frequency', 'value': m['phugoid']['wn_radps'], 'unit': 'rad/s'},
               {'name': 'Phugoid damping ratio', 'value': m['phugoid']['zeta'], 'unit': '-'},
               {'name': 'Dutch roll natural frequency', 'value': m['dutch_roll']['wn_radps'], 'unit': 'rad/s'},
               {'name': 'Dutch roll damping ratio', 'value': m['dutch_roll']['zeta'], 'unit': '-'},
               {'name': 'Roll mode eigenvalue', 'value': m['roll_eigenvalue_1ps'], 'unit': '1/s'},
               {'name': 'Spiral mode eigenvalue', 'value': m['spiral_eigenvalue_1ps'], 'unit': '1/s'}]
    summary.extend({'name':label,'value':o.get('trim',{}).get(k,0.25 if k=='aerodynamic_center_mac' else None),'unit':unit} for k,label,unit in (
        ('speed_mps','Effective trim TAS','m/s'),('predicted_speed_mps','Predicted fixed-elevator trim TAS','m/s'),
        ('trim_alpha_deg','Fixed-elevator trim angle of attack','deg'),('aerodynamic_center_mac','Wing aerodynamic center (Xac)','MAC fraction'),('neutral_point_mac','Stick-fixed neutral point (Xnp)','MAC fraction')))
    tf = o['transfer_functions']
    lon_tf = [[k, v['num'], v['den'], v.get('expression','')] for k, v in tf.items() if k.endswith('/de')]
    lat_tf = [[k, v['num'], v['den'], v.get('expression','')] for k, v in tf.items() if not k.endswith('/de')]
    details = [{'title': 'Stability checks', 'columns': ['Check', 'Result'], 'rows': [[k, 'not available' if v is None else 'yes' if v else 'no'] for k, v in o['checks'].items()]},
               {'title': 'Longitudinal | Dimensional derivatives', 'columns': ['Derivative', 'Value'], 'rows': [[k, v] for k, v in o['dimensional_longitudinal'].items()]},
               {'title': 'Longitudinal | Transfer functions', 'columns': ['Channel', 'Numerator', 'Denominator', 'G(s)'], 'rows': lon_tf},   # produced values must all be reachable in the right panel
               {'title': 'Lateral-directional | Dimensional derivatives', 'columns': ['Derivative', 'Value'], 'rows': [[k, v] for k, v in o['dimensional_lateral'].items()]},
               {'title': 'Lateral-directional | Transfer functions', 'columns': ['Channel', 'Numerator', 'Denominator', 'G(s)'], 'rows': lat_tf},
               {'title': 'Compressed modes (supplied approximations)', 'columns': ['Quantity', 'Value'], 'rows': [[k, v] for k, v in o['modes']['compressed'].items()]}]
    return {'summary': summary, 'details': details}


def report_payload(result):
    view = result_view(result)
    o = result['outputs']
    sections = [ReportSection(title='Stability checks', tables=[ReportTable(['Check', 'Result'], [[k, 'not available' if v is None else 'yes' if v else 'no'] for k, v in o['checks'].items()])]),
                ReportSection(title='Static margin and modes', tables=[ReportTable(['Quantity', 'Value', 'Unit'], [[r['name'], r['value'], r['unit']] for r in view['summary']])]),
                ReportSection(title='Dimensional derivatives', tables=[ReportTable(['Derivative', 'Value'], [[k, v] for k, v in o['dimensional_longitudinal'].items()]),
                                                                       ReportTable(['Derivative', 'Value'], [[k, v] for k, v in o['dimensional_lateral'].items()])]),
                ReportSection(title='Transfer functions', tables=[ReportTable(['Channel', 'Numerator', 'Denominator', 'G(s)'], [[k, v['num'], v['den'], v.get('expression','')] for k, v in o['transfer_functions'].items()])]),
                ReportSection(title='Plots', images=[ReportAsset(f['path'], caption=f['caption']) for f in result['files'] if f['path'].lower().endswith('.png')]),
                ReportSection(title='Method and limitations', paragraphs=[METHODOLOGY, *LIMITATIONS, *ASSUMPTIONS, *REFERENCES])]
    return ReportPayload('Stability Report', 'Source engineering expressions retained; no independent physical verification',
                         alerts=[ReportAlert(w, 'warning') for w in result['warnings']], sections=sections)


