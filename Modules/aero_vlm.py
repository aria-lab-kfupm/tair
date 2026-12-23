# SPDX-License-Identifier: GPL-3.0-only
"""VLM AeroSandBox wrapper core: aircraft aero and stability derivatives via AeroSandbox."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import copy as _copy
import math, os
import numpy as np
from TAIR import dataclass_inputs, ReportPayload, ReportSection, ReportTable, ReportAsset, ReportAlert

MODULE_ID = 'aero_vlm'
META = {'id': MODULE_ID, 'name': 'VLM AeroSandBox', 'version': '0.5.0', 'capability': 'aircraft-aero-stability-derivatives', 'status': 'experimental', 'priority': 0}
DESCRIPTION = 'Whole-aircraft aerodynamics and stability derivatives from a component geometry JSON: AeroSandbox AeroBuildup forces/moments with central finite differences, alpha/beta-dot tail-lag model, Raymer friction/form drag build-up with VLM induced drag, control-surface derivatives.'
METHODOLOGY = 'Uses the supplied VLM AeroSandBox core (aero_core.py), with CAD geometry passed in aircraft coordinates, and reproduces its main.py pipeline: geometry JSON (wing/fuselage/nacelle components), reference geometry from the main wing, per-component and full-aircraft AeroBuildup runs, central finite differences for alpha/beta/p/q/r/u derivatives, quasi-steady alpha-dot/beta-dot rows, coefficient and alpha-derivative sweeps, drag decomposition, control-surface finite differences and deflection sweeps, VLM Cp strips and 3D loading view. aero_core is imported lazily so the module loads without AeroSandbox.'
LIMITATIONS = ['Syntax/software integration review, not scientific validation.', 'AeroSandbox is optional. The supplied focused Demo_twin workflow completed with it installed; the shared clean runtime does not install it. Missing packages produce an explicit dependency boundary. Functional evidence is not scientific verification.', 'alpha-dot/beta-dot use the source quasi-steady tail-lag model with input d(sigma)/d(beta).', 'Drag build-up has no wave drag term (source note: keep Mach < ~0.7).', 'Canonical mappings, axes and datum TO BE CONFIRMED.']
ASSUMPTIONS = ['Geometry uses CAD root-relative projected stations, exact multi-panel planform references, and panel sweep/dihedral between stations. Legacy Aircraft Studio widths are converted; row zero is the root, never a panel.', 'Interference = aircraft minus sum of components; Q factors per role are inputs with source defaults (Raymer ch.12 as cited by the source).', 'Derivative non-dimensionalisation per the source: alpha/beta per rad; p,q,r w.r.t. pb/2V, qc/2V, rb/2V; u w.r.t. u/V.']
REFERENCES = ['Source cites Raymer ch.12 for interference Q factors and Nelson / Etkin & Reid for the tail-lag model; citations not independently verified.']
DEPENDENCIES = ['numpy', 'pandas', 'matplotlib', 'plotly', 'aerosandbox (external solver stack)']
ALIASES = {}
REPORT_SPEC = {'sections': ['Reference geometry', 'Stability derivatives', 'Control surfaces', 'Validation', 'Plots', 'Report files', 'Method and limitations'], 'renderer': 'shared rep_core'}


COEFS = ['CL', 'CD', 'CY', 'Cl', 'Cm', 'Cn']
AERO_VARS = ['alpha', 'beta', 'p', 'q', 'r', 'u']
VARS = ['alpha', 'beta', 'p', 'q', 'r', 'alphadot', 'betadot', 'u']
UNITS = ['1/rad', '1/rad', '1/(pb/2V)', '1/(qc/2V)', '1/(rb/2V)', '1/(alphadot c/2V)', '1/(betadot b/2V)', '1/(u/V)']

SETTINGS_DEFAULTS = {
    'geometry_file': 'Demo_twin.json',
    '_elevator_area_m2': None,   # bound from CAD: scales the Roskam profile part of cd_delta_elevator_quadratic
    'altitude_m': 0.0,
    'velocity_mps': 60.0,
    'total_mass': 0.0,   # 0 = no cruise-drag output; a mass above 0 gives the drag in level flight with lift equal to weight
    'alpha_deriv_deg': [0.0],
    'beta_deriv_deg': 0.0,
    'enable_beta': False,   # sideslip off by default: beta_sweep_deg stays 0 and is not asked
    'enable_alpha_sweep': True,   # off: one alpha point (alpha_single_deg) instead of a start/step/end sweep
    'alpha_single_deg': 0.0,
    'alpha_sweep_start_deg': -4.0,
    'alpha_sweep_step_deg': 2.0,
    'alpha_sweep_end_deg': 16.0,
    'beta_sweep_deg': 0.0,
    'x_cg_m': None,
    'z_cg_m': None,
    'h_ang_deg': 0.5,
    'h_rate_nd': 0.01,
    'enable_drag_buildup': True,   # off: no friction/pressure drag build-up (induced drag still comes from the VLM) and its inputs stay greyed out
    'q_wing': 1.0,
    'q_htail': 1.05,
    'q_vtail': 1.03,
    'q_fuselage': 1.0,
    'q_nacelle': 1.3,
    'dsigma_dbeta': 0.1,
    'panels_spanwise': 3,
    'panels_chordwise': 2,
    'enable_cp': True,  # old projects retain their pressure-loading outputs
    'cp_spanwise_y_m': [],
    'cp_alpha_deg': 4.0,
    'cp_beta_deg': 0.0,
    'control_surfaces': {   # one block per surface; a surface's inputs apply only while its enable switch is on
        'aileron': {'enable': True, 'component': 'Main wing', 'eta_in': 0.60, 'eta_out': 0.95, 'hinge': 0.75, 'symmetric': False, 'deflection_deg': 0.0},
        'flap': {'enable': True, 'component': 'Main wing', 'eta_in': 0.20, 'eta_out': 0.55, 'hinge': 0.70, 'symmetric': True, 'deflection_deg': 0.0},
        'elevator': {'enable': True, 'component': 'H-tail', 'eta_in': 0.05, 'eta_out': 1.00, 'hinge': 0.70, 'symmetric': True, 'deflection_deg': 0.0},
        'rudder': {'enable': True, 'component': 'V-tail', 'eta_in': 0.05, 'eta_out': 1.00, 'hinge': 0.70, 'symmetric': True, 'deflection_deg': 0.0}},
    'vlm_direct_cl_alpha_max_per_rad': None,  # optional plausibility bound for the direct-VLM CL_alpha (study-domain guard, off by default)
    'delta_step_deg': 1.0,
    'delta_sweep_start_deg': -20.0,
    'delta_sweep_step_deg': 5.0,
    'delta_sweep_end_deg': 20.0,
}


"""aero_core.py - all functions for the aircraft aero / stability-derivative tool (AeroSandbox based)."""
import os, json, base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import aerosandbox as asb
import aerosandbox.numpy as _asbnp
import plotly.graph_objects as go

trap = getattr(np, "trapezoid", None) or np.trapz  # numpy-1/2 compatible trapezoid integration

# ============================== GEOMETRY ==============================
def read_geometry(path):
    return json.load(open(path))["components"]

def safe(name):
    return "".join(ch if ch.isalnum() else "_" for ch in str(name)).strip("_")

def rot(rx, ry, rz):
    a, b, c = np.deg2rad([rx, ry, rz])
    mx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    my = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    mz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return mz @ my @ mx

def wing_local(comp):
    """Exactly the CAD stations in the local component frame, with no extra root panel."""
    from TAIR import geometry
    rows, xyz = geometry(comp['sections'])
    x, y, z = np.asarray(xyz).T
    return y, z, x, np.asarray([r['chord'] for r in rows], float), np.asarray([r.get('twist', 0.) for r in rows], float), [r['airfoil'] for r in rows]

def wing_stations(comp, etas=()):
    """Rotated LE points (relative to component origin), chord, twist, airfoil names and eta (0..1) incl. extra stations at etas."""
    y, z, xle, chd, twi, afs = wing_local(comp)
    eta = y / y[-1]
    new = np.unique(np.round(np.concatenate([eta, np.clip(np.asarray(etas, float), 0, 1)]), 9))
    idx = np.clip(np.searchsorted(eta, new, side="right") - 1, 0, len(eta) - 2)
    af_new = [afs[int(np.argmin(abs(eta - e)))] if np.min(abs(eta - e)) < 1e-8 else afs[i + 1] for e, i in zip(new, idx)]
    pts = np.column_stack([np.interp(new, eta, xle), new * y[-1], np.interp(new, eta, z)])
    pts = pts @ rot(comp["rx"], comp["ry"], comp["rz"]).T
    return pts, np.interp(new, eta, chd), np.interp(new, eta, twi), af_new, new

def is_vertical(comp):
    p = wing_stations(comp)[0]
    return abs(p[-1, 2] - p[0, 2]) > abs(p[-1, 1] - p[0, 1])

def wing_geom(comp):
    """Planform area [m2], span [m], MAC [m], aerodynamic-centre position (global, 3-vector) of a wing component."""
    y, z, xle, chd, twi, afs = wing_local(comp)
    from TAIR import integrals
    area, c2, ym = integrals(y, chd, y)
    _, _, xm = integrals(y, chd, xle)
    _, _, zm = integrals(y, chd, z)
    k = 2.0 if comp['symmetric'] else 1.0
    mac = c2 / area
    ac = np.array([comp['x'], comp['y'], comp['z']]) + rot(comp['rx'], comp['ry'], comp['rz']) @ np.array([xm / area + 0.25 * mac, 0.0 if k == 2.0 else ym / area, zm / area])
    return k * area, k * (y[-1]-y[0]), mac, ac

def fuselage_stations(comp):
    """x, yc, zc, equivalent radius of every fuselage station (polygon stations -> equal-area circle)."""
    st = comp["stations"]
    x = np.array([k["x"] for k in st], float)
    yc, zc, rq = [], [], []
    for k in st:
        if k["kind"] == "points" and len(k["ys"]) > 2:
            y, z = np.array(k["ys"], float), np.array(k["zs"], float)
            a = 0.5 * abs(np.dot(y, np.roll(z, -1)) - np.dot(z, np.roll(y, -1)))
            yc.append(k["yc"] + y.mean())
            zc.append(k["zc"] + z.mean())
            rq.append(np.sqrt(a / np.pi))
        else:
            yc.append(k["yc"])
            zc.append(k["zc"])
            rq.append(k["r"])
    return x, np.array(yc), np.array(zc), np.array(rq)

def nacelle_stations(comp):
    s = np.linspace(0, 1, 9)
    return s * comp["length"], np.zeros(9), np.zeros(9), np.maximum(comp["radius"] * (1 - (2 * s - 1) ** 2) ** 0.35, 0.03 * comp["radius"])

def body_stations(comp):
    return fuselage_stations(comp) if comp["type"] == "Fuselage" else nacelle_stations(comp)

def component_roles(comps):
    """wing (largest horizontal surface), htail (other horizontal), vtail, fuselage, nacelle, other."""
    area = [wing_geom(c)[0] if c["type"] == "Wing" and not is_vertical(c) else -1.0 for c in comps]
    main = int(np.argmax(area)) if max(area) > 0 else -1
    return ["fuselage" if c["type"] == "Fuselage" else "nacelle" if c["type"] == "Nacelle" else "other" if c["type"] != "Wing" else "vtail" if is_vertical(c) else "wing" if i == main else "htail" for i, c in enumerate(comps)]

def ref_geometry(comps, roles, x_cg=None, z_cg=None):
    """[S_ref, c_ref, b_ref, x_cg, y_cg, z_cg] from the main wing (fallback: fuselage)."""
    if "wing" in roles:
        c = comps[roles.index("wing")]
        s, b, mac, ac = wing_geom(c)
        return [s, mac, b, ac[0] if x_cg is None else x_cg, 0.0, c["z"] if z_cg is None else z_cg]
    xs = [fuselage_stations(c) for c, r in zip(comps, roles) if r == "fuselage"]
    ln = max([x[0][-1] - x[0][0] for x in xs]) if xs else 1.0
    rm = max([x[3].max() for x in xs]) if xs else 0.5
    return [np.pi * rm**2, ln, ln, 0.5 * ln if x_cg is None else x_cg, 0.0, 0.0 if z_cg is None else z_cg]

def valid_cs(names, cs):
    """Keep only control surfaces whose parent component exists in the geometry. cs = [name, comp, eta_in, eta_out, hinge, sym]."""
    ok = [i for i in range(len(cs[0])) if cs[1][i] in names]
    return [[col[i] for i in ok] for col in cs]

def build_airplane(comps, keep, ref, cs, cs_defl):
    """asb.Airplane with only the components listed in keep; cs_defl = deflection of every control surface [deg]."""
    wings, fuses = [], []
    for i in keep:
        c = comps[i]
        if c["type"] == "Wing":
            js = [j for j in range(len(cs[0])) if cs[1][j] == c["name"]]
            pts, chd, twi, afs, eta = wing_stations(c, [e for j in js for e in (cs[2][j], cs[3][j])])
            xs = [asb.WingXSec(xyz_le=pts[k], chord=chd[k], twist=twi[k], airfoil=asb.Airfoil(afs[k]), control_surfaces=[asb.ControlSurface(name=cs[0][j], symmetric=bool(cs[5][j]), hinge_point=cs[4][j], deflection=float(cs_defl[j])) for j in js if cs[2][j] - 1e-9 <= eta[k] < cs[3][j] - 1e-9]) for k in range(len(eta))]
            wings.append(asb.Wing(name=c["name"], xsecs=xs, symmetric=bool(c["symmetric"])).translate([c["x"], c["y"], c["z"]]))
        elif c["type"] in ("Fuselage", "Nacelle"):
            x, yc, zc, rr = body_stations(c)
            sgns = [1, -1] if (c["type"] == "Nacelle" and c["symmetric"] and abs(c["y"]) > 1e-9) else [1]
            for sg in sgns:
                fuses.append(asb.Fuselage(name=c["name"], xsecs=[asb.FuselageXSec(xyz_c=[x[k], yc[k], zc[k]], radius=rr[k]) for k in range(len(x))]).translate([c["x"], sg * c["y"], c["z"]]))
    return asb.Airplane(name="aircraft", xyz_ref=[ref[3], ref[4], ref[5]], wings=wings, fuselages=fuses, s_ref=ref[0], c_ref=ref[1], b_ref=ref[2])

STEP_FRAC = 0.75  # width of the flap-edge transition strip as a fraction of the first regular strip of the next segment (0.25 and 0.5 gave unstable CD/Cl at 10 deg ailerons; 1.0 would create a zero-width strip)

def _seg_defl(xs_i, sign):
    """Effective deflections [deg] of the control surfaces of the segment that starts at xsec xs_i: (hinge, deflection) tuples, nonzero only; sign flips antisymmetric surfaces on the mirrored half."""
    return tuple((float(c.hinge_point), float(c.deflection) * (1.0 if (c.symmetric or sign > 0) else -1.0)) for c in (xs_i.control_surfaces or []) if abs(float(c.deflection)) > 1e-12)

def _station_airfoil(a, b, s, defl):
    """Airfoil at fraction s of the segment a -> b: the same linear blend of the two end airfoils that AeroSandbox uses, then the control-surface deflections of the segment built into its camber line (hinge_point_x = fraction of the chord)."""
    af = a.airfoil
    if a.airfoil != b.airfoil and s > 0:
        af = b.airfoil if s >= 1 else a.airfoil.blend_with_another_airfoil(airfoil=b.airfoil, blend_fraction=float(s))
    for h, d in defl:
        af = af.add_control_surface(deflection=d, hinge_point_x=h)
    return af

def _wing_halves(w, ny):
    """Rebuild one wing so that the deflection is part of the geometry (VLM only). Every segment between two xsecs is split into ny spanwise strips (cosine spacing, the AeroSandbox default) and gets the deflected airfoil of its starting xsec on all of its stations. Where two neighbouring segments have different airfoils (flap edge), the first station of the next segment is moved tip-ward by a quarter of its first strip width, so only one narrow strip carries the transition. The rebuilt wing is then meshed with 1 strip per section (the strips are already made here), so the user's spanwise count is unchanged. Antisymmetric surfaces (ailerons) on a symmetric wing are built as two explicit halves with opposite signs."""
    xs = w.xsecs  # wings without any deflection are rebuilt too (no deflected segment), so every wing keeps the user's spanwise strip count
    anti = bool(w.symmetric) and any((not c.symmetric) and abs(float(c.deflection)) > 1e-12 for x in xs for c in (x.control_surfaces or []))
    sf = _asbnp.cosspace(0.0, 1.0, int(ny) + 1)
    def build(sign, mirror):
        res, prev = [], None
        for i in range(len(xs) - 1):
            a, b = xs[i], xs[i + 1]
            defl = _seg_defl(a, sign)
            for k, s in enumerate(sf):
                if k == 0 and prev is not None and defl == prev:
                    continue  # the previous segment's last station already sits here with the same deflection
                ss = float(s)
                if k == 0 and prev is not None and defl != prev:
                    ss = STEP_FRAC * float(sf[1])  # one narrow strip carries the flap-edge step
                xyz = np.asarray(a.xyz_le, float) * (1 - ss) + np.asarray(b.xyz_le, float) * ss
                if mirror:
                    xyz = xyz * np.array([1.0, -1.0, 1.0])
                res.append(asb.WingXSec(xyz_le=list(xyz), chord=a.chord * (1 - ss) + b.chord * ss, twist=a.twist * (1 - ss) + b.twist * ss, airfoil=_station_airfoil(a, b, float(s), defl), control_surfaces=[]))
            prev = defl
        return res
    if not anti:
        return [asb.Wing(name=w.name, xsecs=build(1, False), symmetric=bool(w.symmetric))]
    right = build(1, False)
    left = build(-1, True)[::-1]  # tip -> root keeps the panel normals of the mirrored half pointing up
    return [asb.Wing(name=w.name + "_right", xsecs=right, symmetric=False), asb.Wing(name=w.name + "_left", xsecs=left, symmetric=False)]

def _key(af):
    return (af.name, tuple(np.round(np.asarray(af.coordinates).ravel()[:400], 9)))

def vlm_airplane(ap, ny):
    """Airplane for the VLM solver: control-surface deflections are built into the camber of the wing airfoils, because AeroSandbox VortexLatticeMethod ignores ControlSurface.deflection (verified, issue B8). Returns ap itself when nothing is deflected. AeroBuildup keeps reading the attribute of the original airplane, so use this ONLY for VortexLatticeMethod calls (through VLM below)."""
    if not any(abs(float(c.deflection)) > 1e-12 for w in ap.wings for x in w.xsecs for c in (x.control_surfaces or [])):
        return ap
    wings = []
    for w in ap.wings:
        wings += _wing_halves(w, ny)
    return asb.Airplane(name=ap.name, xyz_ref=ap.xyz_ref, wings=wings, fuselages=ap.fuselages, s_ref=ap.s_ref, c_ref=ap.c_ref, b_ref=ap.b_ref)

def VLM(airplane, op_point, spanwise_resolution=10, chordwise_resolution=10, **kw):
    """asb.VortexLatticeMethod that honours control-surface deflections (see vlm_airplane)."""
    ap2 = vlm_airplane(airplane, spanwise_resolution)
    sr = spanwise_resolution if ap2 is airplane else 1
    return asb.VortexLatticeMethod(airplane=ap2, op_point=op_point, spanwise_resolution=sr, chordwise_resolution=chordwise_resolution, **kw)

# ============================== AERODYNAMICS ==============================
def run_aero(ap, alpha, beta, p, q, r, vel, alt):
    """One vectorised AeroBuildup run. alpha/beta [deg], p/q/r [rad/s], vel [m/s], alt [m]; all broadcast together."""
    a, b, pp, qq, rr, v = np.broadcast_arrays(*[np.atleast_1d(np.asarray(t, float)) for t in (alpha, beta, p, q, r, vel)])
    op = asb.OperatingPoint(atmosphere=asb.Atmosphere(altitude=alt), velocity=v, alpha=a, beta=b, p=pp, q=qq, r=rr)
    return asb.AeroBuildup(airplane=ap, op_point=op).run()

def perturbed_cases(var, sgn, alpha, beta, vel, cref, bref, h_ang, h_nd):
    """Operating-point arrays with ONE variable (alpha,beta,p,q,r,u) perturbed by sgn*step
    around (alpha,beta,vel) with zero body rates; the arithmetic of perturbed_run without the run."""
    a, b, v = np.broadcast_arrays(*[np.atleast_1d(np.asarray(t, float)) for t in (alpha, beta, vel)])
    idx = ["alpha", "beta", "p", "q", "r", "u"].index(var)
    da = sgn * h_ang * (idx == 0)
    db = sgn * h_ang * (idx == 1)
    dp = sgn * h_nd * 2 * v / bref * (idx == 2)
    dq = sgn * h_nd * 2 * v / cref * (idx == 3)
    dr = sgn * h_nd * 2 * v / bref * (idx == 4)
    dv = sgn * h_nd * v * (idx == 5)
    return a + da, b + db, dp, dq, dr, v + dv

def perturbed_run(ap, var, sgn, alpha, beta, vel, alt, cref, bref, h_ang, h_nd):
    """AeroBuildup run with ONE variable (alpha,beta,p,q,r,u) perturbed by sgn*step around (alpha,beta,vel) with zero body rates."""
    return run_aero(ap, *perturbed_cases(var, sgn, alpha, beta, vel, cref, bref, h_ang, h_nd), alt)

def op_slice(res, i0, i1):
    """Per-operating-point slice of a vectorised AeroBuildup result: entries whose leading
    axis spans the op points are sliced; anything else passes through unchanged."""
    out = {}
    for key, val in res.items():
        arr = np.asarray(val) if isinstance(val, (int, float, list, tuple, np.ndarray, np.generic)) else None
        out[key] = arr[i0:i1] if arr is not None and arr.ndim >= 1 and arr.shape[0] > i0 else val
    return out

def perturbed_run_all(ap, alpha, beta, vel, alt, cref, bref, h_ang, h_nd, vars_=("alpha", "beta", "p", "q", "r", "u")):
    """All perturbed condition sets (one per variable x sign) in ONE AeroBuildup run.
    AeroBuildup evaluates operating-point arrays independently (the vectorisation run_aero
    already relies on), so grouping the perturbations changes only the call count, not the
    semantics. Returns [[res_plus, res_minus] per variable], each a per-point result dict."""
    a, b, v = np.broadcast_arrays(*[np.atleast_1d(np.asarray(t, float)) for t in (alpha, beta, vel)])
    n = a.size
    blocks = [perturbed_cases(var, sg, a, b, v, cref, bref, h_ang, h_nd) for var in vars_ for sg in (1, -1)]
    cat = [np.concatenate([blk[i] for blk in blocks]) for i in range(6)]
    res = run_aero(ap, *cat, alt)
    return [[op_slice(res, (2 * vi) * n, (2 * vi + 1) * n), op_slice(res, (2 * vi + 1) * n, (2 * vi + 2) * n)] for vi in range(len(vars_))]

def step_den(var, h_ang, h_nd):
    """Non-dimensional step of the perturbation (rad for alpha/beta, p-hat/q-hat/r-hat/u-hat otherwise)."""
    return np.deg2rad(h_ang) if var in ("alpha", "beta") else h_nd

def coefs(res, keys, n):
    return np.array([np.atleast_1d(res[k]) * np.ones(n) for k in keys])

def deriv(res_p, res_m, key, n, den):
    """Central finite difference of ONE coefficient w.r.t. ONE variable."""
    return (np.atleast_1d(res_p[key]) * np.ones(n) - np.atleast_1d(res_m[key]) * np.ones(n)) / (2 * den)

# ---- quasi-steady lag derivatives (Nelson, Flight Stability & Automatic Control, ch.3; Etkin & Reid, ch.5) ----
def d_eps(cla_w, ar_w):
    return 2.0 * cla_w / (np.pi * ar_w)  # downwash gradient d(eps)/d(alpha) = 2 CLa_w / (pi AR_w)

def cl_adot(cla_t, lt, cref, deps):
    return 2.0 * cla_t * (lt / cref) * deps  # CL_alphadot = 2 CLa_t (lt/c) d_eps/d_alpha  (CLa_t referenced to S_ref)

def cm_adot(cla_t, lt, cref, deps):
    return -2.0 * cla_t * (lt / cref) ** 2 * deps  # Cm_alphadot = -(lt/c) CL_alphadot

def cy_bdot(cyb_v, lv, bref, dsig):
    return 2.0 * cyb_v * (lv / bref) * dsig  # CY_betadot = 2 CYb_v (lv/b) d_sigma/d_beta

def cn_bdot(cyb_v, lv, bref, dsig):
    return -2.0 * cyb_v * (lv / bref) ** 2 * dsig  # Cn_betadot = -(lv/b) CY_betadot

def cl_bdot(cyb_v, lv, hv, bref, dsig):
    return 2.0 * cyb_v * (lv / bref) * (hv / bref) * dsig  # Cl_betadot = (hv/b) CY_betadot

def adot_row(role, dc, lev, cref, deps, keys):
    """(6,n) alpha-dot derivative rows of one component (only horizontal tails behind the CG contribute). dc = (var,coef,n) derivative block."""
    out = np.zeros(dc.shape[1:])
    if role == "htail" and lev[0] > 0:
        cla = dc[0, keys.index("CL")]
        out[keys.index("CL")] = cl_adot(cla, lev[0], cref, deps)
        out[keys.index("Cm")] = cm_adot(cla, lev[0], cref, deps)
    return out

def bdot_row(role, dc, lev, bref, dsig, keys):
    """(6,n) beta-dot derivative rows of one component (only vertical tails behind the CG contribute)."""
    out = np.zeros(dc.shape[1:])
    if role == "vtail" and lev[0] > 0:
        cyb = dc[1, keys.index("CY")]
        out[keys.index("CY")] = cy_bdot(cyb, lev[0], bref, dsig)
        out[keys.index("Cn")] = cn_bdot(cyb, lev[0], bref, dsig)
        out[keys.index("Cl")] = cl_bdot(cyb, lev[0], lev[1], bref, dsig)
    return out

def assemble(d6, ad, bd):
    """d6 (nc+1,6,6,n) [aircraft, comps] x [alpha,beta,p,q,r,u]; ad, bd (nc,6,n) -> (nc+2,8,6,n) with rows [aircraft, comps, interference], vars [alpha,beta,p,q,r,alphadot,betadot,u]."""
    inter = (d6[0] - d6[1:].sum(axis=0))[None]
    rows6 = np.concatenate([d6, inter], axis=0)
    adr = np.concatenate([ad.sum(axis=0)[None], ad, np.zeros_like(ad[:1])], axis=0)
    bdr = np.concatenate([bd.sum(axis=0)[None], bd, np.zeros_like(bd[:1])], axis=0)
    return np.concatenate([rows6[:, :5], adr[:, None], bdr[:, None], rows6[:, 5:6]], axis=1)

# ============================== DRAG BUILD-UP (Raymer, Aircraft Design: A Conceptual Approach, ch.12 "Component Buildup Method") ==============================
def swet(comp):
    """Wetted area [m2]. Wings: S_exposed*(1.977+0.52 t/c) (Raymer); bodies: frustum lateral area; mirrored nacelles x2."""
    if comp["type"] == "Wing":
        y, z, xle, chd, twi, afs = wing_local(comp)
        tc = np.mean([asb.Airfoil(a).max_thickness() for a in afs])
        return (2.0 if comp["symmetric"] else 1.0) * trap(chd, y) * (1.977 + 0.52 * tc)
    x, yc, zc, rr = body_stations(comp)
    k = 2.0 if (comp["type"] == "Nacelle" and comp["symmetric"] and abs(comp["y"]) > 1e-9) else 1.0
    return k * float(np.sum(np.pi * (rr[:-1] + rr[1:]) * np.hypot(np.diff(x), np.diff(rr))))

def char_length(comp):
    if comp["type"] == "Wing":
        return wing_geom(comp)[2]
    x = body_stations(comp)[0]
    return float(x[-1] - x[0])

def form_factor(comp, mach, xcm=0.3):
    """Raymer form factors: wing/tail, fuselage (f=l/d), nacelle."""
    m = np.maximum(np.atleast_1d(np.asarray(mach, float)), 1e-3)
    if comp["type"] == "Wing":
        y, z, xle, chd, twi, afs = wing_local(comp)
        tc = np.mean([asb.Airfoil(a).max_thickness() for a in afs])
        lam = np.arctan(((xle[-1] + 0.25 * chd[-1]) - (xle[0] + 0.25 * chd[0])) / y[-1])
        return (1 + 0.6 / xcm * tc + 100 * tc**4) * np.maximum(1.0, 1.34 * m**0.18 * np.cos(lam) ** 0.28)
    x, yc, zc, rr = body_stations(comp)
    f = (x[-1] - x[0]) / (2 * rr.max())
    return (0.9 + 5.0 / f**1.5 + f / 400.0) * np.ones_like(m) if comp["type"] == "Fuselage" else (1 + 0.35 / f) * np.ones_like(m)

def cf_turb(re, mach):
    return 0.455 / (np.log10(re) ** 2.58 * (1 + 0.144 * mach**2) ** 0.65)  # Schlichting turbulent flat plate with compressibility (Raymer)

def cf_lam(re):
    return 1.328 / np.sqrt(re)  # Blasius laminar flat plate

def cf_mixed(re, mach, f):
    rf = np.maximum(f * re, 1e3)
    return cf_turb(re, mach) - f * cf_turb(rf, mach) + f * cf_lam(rf)  # laminar run f*L then turbulent (Schlichting/White)

def cd_friction(comp, vel, alt, sref, lam):
    """Skin-friction drag coefficient [-] of one component (referenced to S_ref)."""
    v = np.atleast_1d(np.asarray(vel, float))
    if comp["type"] not in ("Wing", "Fuselage", "Nacelle"):
        return np.zeros(v.size)
    atm = asb.Atmosphere(altitude=alt)
    re = atm.density() * v * char_length(comp) / atm.dynamic_viscosity()
    return cf_mixed(re, v / atm.speed_of_sound(), lam) * swet(comp) / sref

def cd_pressure(comp, role, q_int, vel, alt, sref, lam):
    """Viscous pressure (form + interference) drag = Cf*(FF*Q-1)*Swet/S. q_int ordered [wing,htail,vtail,fuselage,nacelle]."""
    v = np.atleast_1d(np.asarray(vel, float))
    if comp["type"] not in ("Wing", "Fuselage", "Nacelle"):
        return np.zeros(v.size)
    q = q_int[["wing", "htail", "vtail", "fuselage", "nacelle"].index(role)]
    mach = v / asb.Atmosphere(altitude=alt).speed_of_sound()
    return cd_friction(comp, v, alt, sref, lam) * (form_factor(comp, mach) * q - 1.0)

def cd_induced(ap, alpha, beta, vel, alt, ny, nx):
    """Induced drag coefficient from a VLM run per operating point (inviscid near-field drag)."""
    a, b, v = np.broadcast_arrays(*[np.atleast_1d(np.asarray(t, float)) for t in (alpha, beta, vel)])
    if len(ap.wings) == 0:
        return np.zeros(a.size)
    out = []
    for ai, bi, vi in zip(a, b, v):
        vlm = VLM(airplane=ap, op_point=asb.OperatingPoint(atmosphere=asb.Atmosphere(altitude=alt), velocity=vi, alpha=ai, beta=bi), spanwise_resolution=ny, chordwise_resolution=nx)
        out.append(float(vlm.run()["CD"]))
    return np.array(out)

# ============================== PRESSURE DISTRIBUTION (VLM) ==============================
def vlm_state(ap, alpha, beta, vel, alt, ny, nx):
    if len(ap.wings) == 0:
        return None
    vlm = VLM(airplane=ap, op_point=asb.OperatingPoint(atmosphere=asb.Atmosphere(altitude=alt), velocity=float(vel), alpha=float(alpha), beta=float(beta)), spanwise_resolution=ny, chordwise_resolution=nx)
    vlm.run()
    return vlm

def panels(vlm, vel, alt):
    """Panel centres, panel corners (n,4,3) and loading dCp = (Cp_lower - Cp_upper) from VLM panel forces."""
    if vlm is None:
        return np.zeros((0, 3)), np.zeros((0, 4, 3)), np.zeros(0)
    L, R, C = (np.asarray(t, float) for t in (vlm.left_vortex_vertices, vlm.right_vortex_vertices, vlm.collocation_points))
    m = 0.5 * (L + R)
    d = C - m
    nrm = np.cross(2 * d, R - L)
    area = np.linalg.norm(nrm, axis=1)
    nrm = nrm / area[:, None]
    up = np.abs(nrm[:, 2]) >= np.abs(nrm[:, 1])
    nrm = nrm * np.where(up, np.sign(nrm[:, 2] + 1e-12), np.sign(nrm[:, 1] + 1e-12))[:, None]
    q = 0.5 * asb.Atmosphere(altitude=alt).density() * vel**2
    dcp = np.sum(np.asarray(vlm.forces_geometry, float) * nrm, axis=1) / (q * area)
    return m, np.stack([L - 0.5 * d, R - 0.5 * d, R + 1.5 * d, L + 1.5 * d], axis=1), dcp

def cp_strips(vlm, pm, corners, dcp, name, requested):
    """Use the solved main-wing panel indices, never a coordinate box shared with tails.

    Requests are signed aircraft y in metres. Each uses the nearest strip on the
    requested side; no interpolation or extrapolation. Preserve request order.
    """
    if vlm is None:
        return []
    nx = vlm.chordwise_resolution
    start = 0
    groups = []
    for wing in vlm.airplane.wings:
        n = (len(wing.xsecs) - 1) * vlm.spanwise_resolution * (2 if wing.symmetric else 1)
        stop = start + n * nx
        if wing.name in (name, name + '_left', name + '_right'):
            indices = np.arange(start, stop).reshape(n, nx)
            for ix in indices:
                ys = pm[ix, 1]
                ys_edge = corners[ix, :, 1]
                groups.append((float(np.mean(ys)), float(np.min(ys_edge)), float(np.max(ys_edge)), ix))
        start = stop
    if start != len(pm) or not groups:
        raise ValueError('Could not identify the main-wing mesh strips.')
    g_lo, g_hi = min(x[1] for x in groups), max(x[2] for x in groups)
    if not requested:
        # Legacy empty list: root and halfway across the main wing's positive or only side.
        root = min(max(0., g_lo), g_hi)
        tip = g_hi if g_hi > root else g_lo
        requested = [root, (root + tip) / 2]
    x = np.asarray(vlm.chordwise_spacing_function(0, 1, nx + 1))
    x = (x[1:] + x[:-1]) / 2
    result = []
    for y in requested:
        eligible = [g for g in groups if g[1] - 1e-8 <= y <= g[2] + 1e-8]
        if not eligible:
            raise ValueError(f'Wing loading station y={y:g} m is outside the main-wing mesh or in a gap (extent {g_lo:.4g} to {g_hi:.4g} m).')
        yc, _, _, ix = min(eligible, key=lambda g: (abs(g[0] - y), -g[0]))
        if not np.all(np.isfinite(dcp[ix])):
            raise ValueError(f'Non-finite VLM loading on the strip for y={y:g} m.')
        result.append((x, dcp[ix], yc, float(y)))
    return result

def fig_3d(comps, corners, dcp, title):
    """Interactive plotly figure: VLM panels coloured by dCp + translucent fuselage/nacelle surfaces."""
    n = corners.shape[0]
    v = corners.reshape(-1, 3)
    b = 4 * np.arange(n)[:, None]
    f = np.concatenate([np.stack([b, b + 1, b + 2], -1), np.stack([b, b + 2, b + 3], -1)]).reshape(-1, 3)
    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2], intensity=np.repeat(dcp, 4), intensitymode="vertex", colorscale="Turbo", colorbar=dict(title="dCp"), name="lifting surfaces"))
    th = np.linspace(0, 2 * np.pi, 25)
    for c in comps:
        if c["type"] in ("Fuselage", "Nacelle"):
            x, yc, zc, rr = body_stations(c)
            for sg in ([1, -1] if (c["type"] == "Nacelle" and c["symmetric"] and abs(c["y"]) > 1e-9) else [1]):
                fig.add_trace(go.Surface(x=c["x"] + x[:, None] + 0 * th, y=sg * c["y"] + yc[:, None] + rr[:, None] * np.cos(th), z=c["z"] + zc[:, None] + rr[:, None] * np.sin(th), showscale=False, opacity=0.45, colorscale=[[0, "lightgray"], [1, "lightgray"]], name=c["name"]))
    fig.update_layout(title=title, scene=dict(aspectmode="data", xaxis_title="x [m] (aft)", yaxis_title="y [m]", zaxis_title="z [m]"))
    return fig

# ============================== VALIDATION (published closed-form benchmarks) ==============================
def helmbold(ar, mach=0.0, sweep_deg=0.0, eta=1.0):
    """Helmbold / DATCOM lift-curve slope [1/rad] (Raymer Eq. 12.6; USAF DATCOM 4.1.3.2): 2 pi A / (2 + sqrt(4 + (A b/eta)^2 (1 + tan^2 L / b^2)))."""
    bt = np.sqrt(1 - mach**2)
    return 2 * np.pi * ar / (2 + np.sqrt(4 + (ar * bt / eta) ** 2 * (1 + np.tan(np.deg2rad(sweep_deg)) ** 2 / bt**2)))





# ============================== TABLES / JSON ==============================
def deriv_table(D, rows, vars_, keys, units, k, alpha, vel):
    recs = []
    for vi, v in enumerate(vars_):
        for ki, key in enumerate(keys):
            recs.append([f"{key}_{v}", key, v, units[vi], alpha, vel] + [float(D[ri, vi, ki, k]) for ri in range(len(rows))])
    return pd.DataFrame(recs, columns=["name", "coefficient", "variable", "unit", "alpha_deg", "velocity_mps"] + rows)

def deriv_json(path, D, rows, vars_, keys, meta):
    flat = {f"{key}_{v}_{r}": (float(D[ri, vi, ki, 0]) if D.shape[-1] == 1 else D[ri, vi, ki].tolist()) for ri, r in enumerate(rows) for vi, v in enumerate(vars_) for ki, key in enumerate(keys)}
    json.dump({"meta": meta, "derivatives": flat}, open(path, "w"), indent=1)
    return flat

# ============================== PLOTS ==============================
def plot_coef_vs_alpha(path, aoa, C, rows, keys):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for k, key in enumerate(keys):
        for i, nm in enumerate(rows):
            ax.flat[k].plot(aoa, C[i, k], "k-" if i == 0 else "--", lw=2.2 if i == 0 else 1.1, label=nm)
        ax.flat[k].set_xlabel("alpha [deg]")
        ax.flat[k].set_ylabel(key)
        ax.flat[k].grid(alpha=0.3)
    ax.flat[0].legend(fontsize=7)
    fig.suptitle("Coefficients vs AoA - aircraft (black) and individual components")
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    return fig

def plot_alpha_derivs(path, aoa, DA, rows, keys):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, key in zip(ax, ("CL", "CD", "Cm")):
        for i, nm in enumerate(rows):
            a.plot(aoa, DA[i, keys.index(key)], "k-" if i == 0 else "--", lw=2.2 if i == 0 else 1.1, label=nm)
        a.set_xlabel("alpha [deg]")
        a.set_ylabel(f"d{key}/dalpha [1/rad]")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle("Alpha derivatives vs AoA")
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    return fig

def plot_polar(path, cl, cdf, cdp, cdi, cd_ab):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(cdf + cdp + cdi, cl, "k-o", label="total = friction + pressure + induced")
    ax.plot(cdf + cdp, cl, "b--", label="parasite (friction + pressure)")
    ax.plot(cd_ab, cl, "r:", label="AeroBuildup CD (reference)")
    ax.set_xlabel("CD [-]")
    ax.set_ylabel("CL [-]")
    ax.set_title("Drag polar")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    return fig

def plot_drag(path, aoa, cdf, cdp, cdi, names):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].stackplot(aoa, cdf.sum(0), cdp.sum(0), cdi, labels=["friction", "pressure (form+interf.)", "induced"])
    ax[0].set_xlabel("alpha [deg]")
    ax[0].set_ylabel("CD [-]")
    ax[0].legend(loc="upper left")
    ax[0].grid(alpha=0.3)
    ax[0].set_title("Drag decomposition vs AoA")
    i0 = int(np.argmin(np.abs(aoa)))
    vals = np.concatenate([cdf[:, i0], cdp[:, i0], [cdi[i0]]])
    labs = [f"friction - {n}" for n in names] + [f"pressure - {n}" for n in names] + ["induced"]
    k = vals > 1e-9
    ax[1].pie(vals[k], labels=np.array(labs)[k], autopct="%1.1f%%", textprops={"fontsize": 7})
    ax[1].set_title(f"Drag breakdown at alpha = {aoa[i0]:.1f} deg (CD = {vals.sum():.4f})")
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    return fig

def plot_pies(path, vals, rows, keys, title):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    for k, key in enumerate(keys):
        v, a = vals[1:, k], ax.flat[k]
        a.set_title(f"{key}   (aircraft = {vals[0, k]:+.4g})", fontsize=10)
        if np.sum(np.abs(v)) < 1e-12:
            a.text(0.5, 0.5, "all contributions = 0", ha="center")
            a.axis("off")
        else:
            w = a.pie(np.abs(v), autopct=lambda s: f"{s:.0f}%" if s > 4 else "", textprops={"fontsize": 7})[0]
            a.legend(w, [f"{r}: {x:+.3g}" for r, x in zip(rows[1:], v)], fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    fig.suptitle(title + "  (slice size = |contribution|, legend = signed value)")
    fig.tight_layout()
    fig.savefig(path, dpi=120); plt.close(fig)
    return fig

def plot_cs(path, sweep, cs_sw, names, keys):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for k, key in enumerate(keys):
        for j, nm in enumerate(names):
            ax.flat[k].plot(sweep, cs_sw[j, :, k], "-o", ms=3, label=nm)
        ax.flat[k].set_xlabel("deflection [deg]")
        ax.flat[k].set_ylabel(key)
        ax.flat[k].grid(alpha=0.3)
    ax.flat[0].legend(fontsize=8)
    fig.suptitle("Aircraft coefficients vs control-surface deflection (one surface at a time)")
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    return fig

def plot_cp(path, strips):
    cols = min(len(strips), 3)
    rows = (len(strips) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.5 * rows), squeeze=False)
    for a, (xn, dc, yt, y) in zip(ax.flat, strips):
        a.plot(xn, dc, "b-o", ms=3)
        a.set_xlabel("x/c [-]")
        a.set_ylabel("VLM loading ΔCp [-]")
        a.set_title(f"Requested y = {y:.3g} m | strip y = {yt:.3g} m", fontsize=10)
        a.grid(alpha=0.3)
    for a in list(ax.flat)[len(strips):]:
        a.set_visible(False)
    fig.suptitle('Main wing: pressure difference across the VLM lattice, not separate surface Cp')
    fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)
    return fig



def spanwise_lift(vlm, alpha_deg, vel, alt):
    """Spanwise lift distribution of ONE wing from a VLM run (I52): panel forces summed per spanwise strip over both halves, folded onto |y|.
    Returns None without a wing. Lift of a panel = Fz cos(alpha) - Fx sin(alpha) (geometry axes x aft, z up). Strip width = mean |y_right - y_left| of the panels in the strip.
    Output: y_m (strip mid |y|, ascending from the root), lift_per_span_n_per_m (both halves added, then divided by 2: one half wing), strip_lift_n, CL_from_strips (sum of panel lift / (q S_ref))."""
    if vlm is None:
        return None
    L = np.asarray(vlm.left_vortex_vertices, float); R = np.asarray(vlm.right_vortex_vertices, float)
    F = np.asarray(vlm.forces_geometry, float)
    a = np.deg2rad(float(alpha_deg))
    lift = F[:, 2] * np.cos(a) - F[:, 0] * np.sin(a)
    yc = 0.5 * (L[:, 1] + R[:, 1]); wid = np.abs(R[:, 1] - L[:, 1])
    key = np.round(np.abs(yc) / max(float(np.max(np.abs(yc))), 1e-9), 4)
    ks = np.unique(key)
    y = np.array([float(np.mean(np.abs(yc)[key == k])) for k in ks])
    lf = np.array([float(np.sum(lift[key == k])) for k in ks])
    # width of one strip on ONE side = mean panel width times 1 (panels of the same strip across the chord share the same y interval)
    wd1 = np.array([float(np.mean(wid[(key == k)])) for k in ks])
    q = 0.5 * float(asb.Atmosphere(altitude=alt).density()) * float(vel) ** 2
    return {'y_m': y.tolist(), 'strip_lift_n': lf.tolist(), 'strip_width_m': wd1.tolist(),
            'lift_per_span_n_per_m': (lf / 2.0 / wd1).tolist(), 'total_lift_n': float(np.sum(lift)), 'q_pa': q}


def spanwise_side_force(vlm, vel, alt):
    """Side-force distribution of ONE vertical surface (a fin) from a VLM run (I57): panel force component along the geometry +y axis (Fy, signed), summed per strip along the height z (measured from the lowest panel edge, the fin root), per height.
    The fin is one surface (no mirrored half), so there is no division by 2. Returns None without panels. Output: z_m (strip mid height above the root, ascending), strip_side_force_n, strip_height_m, side_force_per_height_n_per_m (signed), total_side_force_n (signed sum of Fy), q_pa."""
    if vlm is None:
        return None
    L = np.asarray(vlm.left_vortex_vertices, float); R = np.asarray(vlm.right_vortex_vertices, float)
    F = np.asarray(vlm.forces_geometry, float)
    zc = 0.5 * (L[:, 2] + R[:, 2]); hgt = np.abs(R[:, 2] - L[:, 2])
    z0 = float(min(np.min(L[:, 2]), np.min(R[:, 2])))
    h = zc - z0
    key = np.round(h / max(float(np.max(h)), 1e-9), 4)
    ks = np.unique(key)
    z = np.array([float(np.mean(h[key == k])) for k in ks])
    fs = np.array([float(np.sum(F[key == k, 1])) for k in ks])
    hd = np.array([float(np.mean(hgt[key == k])) for k in ks])
    q = 0.5 * float(asb.Atmosphere(altitude=alt).density()) * float(vel) ** 2
    return {'z_m': z.tolist(), 'strip_side_force_n': fs.tolist(), 'strip_height_m': hd.tolist(), 'side_force_per_height_n_per_m': (fs / hd).tolist(), 'total_side_force_n': float(np.sum(F[:, 1])), 'q_pa': q}

def _load_core():
    import sys
    return sys.modules[__name__]
def _json_safe(x):
    """Recursively encode non-finite floats as None so outputs stay JSON-safe (contract).
    A NaN/inf here is an external-solver result (e.g. AeroBuildup Oswald e at CL ~= 0, a 0/0
    evaluation); it is reported as null, never altered."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def fit_induced_drag_k(CL, CD):
    """Induced-drag factor K of CD = CD0 + K CL^2 by least squares on the calculated polar of this run.
    Same rule as the airfoil module (compute_derived_specs): points are ordered, only points with 0 < CD < 3 x minimum CD are
    used, and CD is regressed on [1, CL^2]. Differences from the airfoil module: fewer than 3 usable points returns
    k = None with a reason (the airfoil module returns K = 0), and the points used, CL range and RMS error are reported.
    Source of the data: total CL and total CD over this run's alpha sweep. Nothing is assumed about the polar being parabolic;
    the RMS error and CL range say how well it was."""
    import numpy as _np
    CL = _np.asarray(CL, dtype=float).ravel(); CD = _np.asarray(CD, dtype=float).ravel()
    n_total = int(CL.size)
    ok = _np.isfinite(CL) & _np.isfinite(CD)
    CL, CD = CL[ok], CD[ok]
    rule = 'least squares CD = CD0 + K CL^2 over points with 0 < CD < 3 x min(CD); total CL and CD of the alpha sweep'
    if CL.size == 0 or not (CD > 0).any():
        return {'K_induced': None, 'CD0': None, 'n_points': 0, 'n_total': n_total, 'cl_min': None, 'cl_max': None, 'rms_error': None, 'rule': rule, 'reason': 'no finite positive drag points'}
    cd_min = float(_np.min(CD[CD > 0]))
    mask = (CD < 3.0 * cd_min) & (CD > 0)
    if int(mask.sum()) < 3:
        return {'K_induced': None, 'CD0': None, 'n_points': int(mask.sum()), 'n_total': n_total, 'cl_min': None, 'cl_max': None, 'rms_error': None, 'rule': rule, 'reason': 'fewer than 3 usable points; no value is invented'}
    A = _np.column_stack([_np.ones(int(mask.sum())), CL[mask] ** 2])
    sol, _, rank, _ = _np.linalg.lstsq(A, CD[mask], rcond=None)
    if rank<2 or sol[1]<=0 or sol[0]<-1e-9:
        return {'K_induced':None,'CD0':None,'n_points':int(mask.sum()),'n_total':n_total,'cl_min':None,'cl_max':None,
                'rms_error':None,'rule':rule,'reason':'rank-deficient or nonphysical aircraft polar fit'}
    sol[0] = max(sol[0],0.0)
    resid = CD[mask] - A @ sol
    return {'K_induced': float(sol[1]), 'CD0': float(sol[0]), 'n_points': int(mask.sum()), 'n_total': n_total, 'cl_min': float(CL[mask].min()), 'cl_max': float(CL[mask].max()), 'rms_error': float(_np.sqrt(_np.mean(resid ** 2))), 'rule': rule, 'reason': ''}


def evaluate(s, out):
    """Source main.py pipeline. s = merged settings; out = output directory. Returns (summary, files, tables)."""
    ac = _load_core()
    import pandas as pd
    import aerosandbox as asb

    geometry_file = s['geometry_file']
    if isinstance(s.get('_geometry_object'), dict):
        geometry_file = 'workbench result cache (connected geometry object, no file read)'
    elif not os.path.isabs(geometry_file) and not os.path.exists(geometry_file):
        candidate = Path(__file__).resolve().parent / geometry_file
        if candidate.exists():
            geometry_file = str(candidate)
    if not isinstance(s.get('_geometry_object'), dict) and not os.path.exists(geometry_file):
        raise ValueError('No aircraft geometry: run or connect a CAD modeller block first (geometry comes from the CAD modeller). Missing file: ' + str(s['geometry_file']))

    comps = s['_geometry_object']['components'] if isinstance(s.get('_geometry_object'), dict) else ac.read_geometry(geometry_file)
    names = [c['name'] for c in comps]
    roles = ac.component_roles(comps)
    ref = ac.ref_geometry(comps, roles, s['x_cg_m'], s['z_cg_m'])
    s['alpha_deriv_deg'] = s['alpha_sweep_deg']
    s['lam_frac'] = 0.0   # fully turbulent, fixed: transition cannot be derived from geometry; never asked
    def _qnum(key, fallback):
        v = s.get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else fallback
    s['q_by_role'] = [_qnum('q_wing', 1.0), _qnum('q_htail', 1.05), _qnum('q_vtail', 1.03), _qnum('q_fuselage', 1.0), _qnum('q_nacelle', 1.3)]   # one labeled field per component
    cs = ac.valid_cs(names, [s['cs_name'], s['cs_comp'], s['cs_eta_in'], s['cs_eta_out'], s['cs_hinge'], s['cs_sym']])
    ncs = len(cs[0]); nc = len(comps)
    ROWS = ['aircraft'] + [ac.safe(n) for n in names] + ['interference']
    ROWS_AC = ROWS[:-1]
    if len(s['cs_defl_deg']) != len(s['cs_name']): raise ValueError('cs_defl_deg must have one entry per control surface (%d).' % len(s['cs_name']))
    # control surfaces whose parent component is absent from the geometry are dropped by valid_cs; drop their baseline deflections the same way
    cs_base = np.asarray([s['cs_defl_deg'][i] for i in range(len(s['cs_name'])) if s['cs_comp'][i] in names], float)
    if cs_base.shape != (ncs,): raise ValueError('cs_defl_deg must have one entry per control surface (%d).' % ncs)
    aps = [ac.build_airplane(comps, range(nc), ref, cs, cs_base)] + [ac.build_airplane(comps, [i], ref, cs, cs_base) for i in range(nc)]
    a0, b0, v0 = np.broadcast_arrays(np.atleast_1d(s['alpha_deriv_deg']).astype(float), s['beta_sweep_deg'], s['velocity_mps'])
    n0 = a0.size
    # Batched derivative runs: AeroSandbox AeroBuildup natively evaluates operating-point
    # arrays (the vectorisation the source's run_aero already relies on), so all 12 perturbed
    # condition sets (6 variables x 2 signs) of one component evaluate in ONE AeroBuildup
    # run and are sliced back per perturbation. Control-surface cases stay per deflection:
    # a deflection changes the airplane geometry, not the operating point.
    runs = [ac.perturbed_run_all(ap, a0, b0, v0, s['altitude_m'], ref[1], ref[2], s['h_ang_deg'], s['h_rate_nd']) for ap in aps]
    den = [ac.step_den(v, s['h_ang_deg'], s['h_rate_nd']) for v in AERO_VARS]
    D6 = np.array([[[ac.deriv(runs[ci][vi][0], runs[ci][vi][1], k, n0, den[vi]) for k in COEFS] for vi in range(6)] for ci in range(nc + 1)])
    geoms = [ac.wing_geom(c) if c['type'] == 'Wing' else None for c in comps]
    lev = np.array([[g[3][0] - ref[3], g[3][2] - ref[5]] if g is not None else [0.0, 0.0] for g in geoms])
    iw = roles.index('wing') if 'wing' in roles else -1
    deps = ac.d_eps(D6[1 + iw, 0, COEFS.index('CL')], geoms[iw][1] ** 2 / geoms[iw][0]) if iw >= 0 else np.zeros(n0)
    AD = np.array([ac.adot_row(roles[i], D6[1 + i], lev[i], ref[1], deps, COEFS) for i in range(nc)])
    BD = np.array([ac.bdot_row(roles[i], D6[1 + i], lev[i], ref[2], s['dsigma_dbeta'], COEFS) for i in range(nc)])
    DALL = ac.assemble(D6, AD, BD)
    a_sw, b_sw, v_sw = np.broadcast_arrays(np.atleast_1d(s['alpha_sweep_deg']).astype(float), s['beta_sweep_deg'], s['velocity_mps'])
    n_sw = a_sw.size
    C_sw = np.array([ac.coefs(ac.run_aero(ap, a_sw, b_sw, 0.0, 0.0, 0.0, v_sw, s['altitude_m']), COEFS, n_sw) for ap in aps])
    # Alpha-sweep perturbation signs share one AeroBuildup run per component (2*n_sw op points).
    n_sw_pts = len(a_sw)
    res_a = []
    for ap in aps:
        blk = [ac.perturbed_cases('alpha', sg, a_sw, b_sw, v_sw, ref[1], ref[2], s['h_ang_deg'], s['h_rate_nd']) for sg in (1, -1)]
        cat = [np.concatenate([blk[0][i], blk[1][i]]) for i in range(6)]
        res_ab = ac.run_aero(ap, *cat, s['altitude_m'])
        res_a.append([ac.op_slice(res_ab, 0, n_sw_pts), ac.op_slice(res_ab, n_sw_pts, 2 * n_sw_pts)])
    DA = np.array([[ac.deriv(r[0], r[1], k, n_sw, den[0]) for k in COEFS] for r in res_a])
    cdf = np.array([ac.cd_friction(c, v_sw, s['altitude_m'], ref[0], s['lam_frac']) for c in comps])
    cdp = np.array([ac.cd_pressure(c, r, s['q_by_role'], v_sw, s['altitude_m'], ref[0], s['lam_frac']) for c, r in zip(comps, roles)])
    if s.get('enable_drag_buildup', True) is False:   # toggle OFF: no friction/pressure drag
        cdf, cdp = np.zeros_like(cdf), np.zeros_like(cdp)
    cdi = ac.cd_induced(aps[0], a_sw, b_sw, v_sw, s['altitude_m'], s['panels_spanwise'], s['panels_chordwise'])
    cd_total = cdf.sum(0) + cdp.sum(0) + cdi
    mach_sw = v_sw / asb.Atmosphere(altitude=s['altitude_m']).speed_of_sound()
    cs_res = [[ac.run_aero(ac.build_airplane(comps, range(nc), ref, cs, np.eye(ncs)[j] * sg * s['delta_step_deg']), a0, b0, 0.0, 0.0, 0.0, v0, s['altitude_m']) for sg in (1, -1)] for j in range(ncs)]
    CSD = np.array([[ac.deriv(r[0], r[1], k, n0, np.deg2rad(s['delta_step_deg'])) for k in COEFS] for r in cs_res]).reshape(ncs, 6, n0)
    CS_SW = np.array([[ac.coefs(ac.run_aero(ac.build_airplane(comps, range(nc), ref, cs, np.eye(ncs)[j] * d), a0[:1], b0[:1], 0.0, 0.0, 0.0, v0[:1], s['altitude_m']), COEFS, 1)[:, 0] for d in s['delta_sweep_deg']] for j in range(ncs)]).reshape(ncs, len(s['delta_sweep_deg']), 6)
    vel1 = float(np.atleast_1d(s['velocity_mps'])[0])
    vlm_direct = None
    if aps[0] is not None and len(aps[0].wings) > 0:
        _h = 1.0
        _r = []
        for _da in (-_h, _h):
            _v = ac.VLM(airplane=aps[0], op_point=asb.OperatingPoint(atmosphere=asb.Atmosphere(altitude=s['altitude_m']), velocity=vel1, alpha=float(s['cp_alpha_deg']) + _da, beta=0.0), spanwise_resolution=s['panels_spanwise'], chordwise_resolution=s['panels_chordwise'])
            _r.append(_v.run())
        _cla = float((_r[1]['CL'] - _r[0]['CL']) / np.deg2rad(2 * _h))
        # Numerical-failure detection (general): finite values, and a linearity/conditioning check: the central difference at +-1 deg must agree with the one at +-0.5 deg.
        _rh = [ac.VLM(airplane=aps[0], op_point=asb.OperatingPoint(atmosphere=asb.Atmosphere(altitude=s['altitude_m']), velocity=vel1, alpha=float(s['cp_alpha_deg']) + _da, beta=0.0), spanwise_resolution=s['panels_spanwise'], chordwise_resolution=s['panels_chordwise']).run() for _da in (-0.5 * _h, 0.5 * _h)]
        _cla_h = float((_rh[1]['CL'] - _rh[0]['CL']) / np.deg2rad(_h))
        if not (np.isfinite(_cla) and np.isfinite(_cla_h)) or abs(_cla - _cla_h) > 0.05 * max(abs(_cla), abs(_cla_h)):
            raise ValueError('Direct VLM derivative-step consistency check failed (this is not a conditioning or mesh-convergence proof): CL_alpha from +-1 deg (%.4g) and +-0.5 deg (%.4g) differ by more than 5%% or are not finite; the panel layout is probably ill-conditioned. No result is reported.' % (_cla, _cla_h))
        _lim = s.get('vlm_direct_cl_alpha_max_per_rad')  # OPTIONAL study-domain plausibility bound (null = off); not a general solver rule
        if _lim is not None and not (0.0 < _cla < float(_lim)): raise ValueError('Direct VLM CL_alpha = %.4g /rad is outside the user-set plausibility bound (0, %s).' % (_cla, _lim))
        vlm_direct = {'CL_alpha_per_rad': float((_r[1]['CL'] - _r[0]['CL']) / np.deg2rad(2 * _h)), 'CD_alpha_per_rad': float((_r[1]['CD'] - _r[0]['CD']) / np.deg2rad(2 * _h)), 'Cm_alpha_per_rad': float((_r[1]['Cm'] - _r[0]['Cm']) / np.deg2rad(2 * _h)), 'components_modelled': [w.name for w in aps[0].wings], 'components_not_modelled_by_vlm': [f.name for f in aps[0].fuselages], 'method': 'AeroSandBox VortexLatticeMethod (lifting surfaces only; fuselages/nacelles are not modelled by the VLM) central difference in alpha (+-1 deg), whole airplane, spanwise_resolution=panels_spanwise, chordwise_resolution=panels_chordwise', 'panels_spanwise': int(s['panels_spanwise']), 'panels_chordwise': int(s['panels_chordwise']), 'control_surface_deflection_applied': False, 'control_surface_note': ('NOT RESPONSIVE: the direct VLM ignores cs_defl_deg (verified: flap 0 vs 20 gives identical CL_alpha). Nonzero baseline deflection %s applies to AeroBuildup only.' % list(s['cs_defl_deg'])) if any(abs(float(x)) > 0 for x in s['cs_defl_deg']) else 'baseline deflection zero'}
        if 'wing' in roles and abs(vlm_direct['CL_alpha_per_rad']) > 1e-9:   # the aero modules produce the aerodynamic centre - moment transfer about the run CG, x_ac = x_cg - (Cm_alpha/CL_alpha)*c_ref; MAC fraction from the main-wing MAC leading edge (low-speed limit 0.25)
            _wg = ac.wing_geom(comps[roles.index('wing')])
            _xac_m = float(ref[3] - (vlm_direct['Cm_alpha_per_rad'] / vlm_direct['CL_alpha_per_rad']) * ref[1])
            vlm_direct['x_ac_m'] = _xac_m
            vlm_direct['x_ac_mac_fraction'] = float((_xac_m - (_wg[3][0] - 0.25 * _wg[2])) / _wg[2])
            vlm_direct['x_ac_method'] = 'x_ac = x_cg - (Cm_alpha/CL_alpha) * c_ref (direct-VLM central difference, moments about the run CG); MAC fraction from the main-wing MAC leading edge; low-speed limit 0.25 MAC'
    panel_cases=[]
    vlm_sweep = []
    if aps[0] is not None and len(aps[0].wings) > 0:
        for _a in np.atleast_1d(s['alpha_sweep_deg']).astype(float):
            vlm = ac.VLM(airplane=aps[0], op_point=asb.OperatingPoint(atmosphere=asb.Atmosphere(altitude=s['altitude_m']), velocity=vel1, alpha=float(_a), beta=float(s["beta_sweep_deg"])), spanwise_resolution=s['panels_spanwise'], chordwise_resolution=s['panels_chordwise'])
            _rr=vlm.run()
            if s['enable_cp']:
                pm,pc,pdcp=ac.panels(vlm,vel1,s['altitude_m'])
                F=np.asarray(vlm.forces_geometry,float)
                fx,fy,fz=vlm.op_point.convert_axes(*F.T,from_axes='geometry',to_axes='wind')
                qbar=float(vlm.op_point.dynamic_pressure())
                contours=dict(corners=pc.tolist(),speed=vel1,alpha=float(_a),beta=float(s['beta_sweep_deg']),fields={label:np.asarray(values).tolist() for label,values in [('Pressure jump [Pa]',pdcp*qbar),('ΔCp',pdcp),('Lift [N]',-fz),('Induced drag [N]',-fx),('Side force [N]',fy),('Resultant [N]',np.linalg.norm(F,axis=1))]})
                panel_cases.append(contours)
            vlm_sweep.append({'alpha_deg': float(_a), 'beta_deg': float(s['beta_sweep_deg']), 'CL': float(_rr['CL']), 'CD': float(_rr['CD']), 'Cm': float(_rr['Cm']), 'Cl': float(_rr['Cl']), 'Cn': float(_rr['Cn']), 'CY': float(_rr['CY']), 'solver': 'VLM surfaces only, CD induced only'})
    spanwise_load = None  # I52: spanwise lift of the MAIN WING alone at cp_alpha (wing-only VLM, same mesh settings); status/scope are stated in the record
    if iw >= 0:
        try:
            _wv = ac.vlm_state(aps[1 + iw], s['cp_alpha_deg'], 0.0, vel1, s['altitude_m'], s['panels_spanwise'], s['panels_chordwise'])
            _sl = ac.spanwise_lift(_wv, s['cp_alpha_deg'], vel1, s['altitude_m'])
            if _sl is not None and all(np.isfinite(_sl['lift_per_span_n_per_m'])):
                _sl.update({'alpha_deg': float(s['cp_alpha_deg']), 'velocity_mps': float(vel1), 'panels_spanwise': int(s['panels_spanwise']), 'panels_chordwise': int(s['panels_chordwise']), 'n_strips': len(_sl['y_m']),
                            'CL_wing_from_strips': float(_sl['total_lift_n'] / (_sl['q_pa'] * float(ref[0]))), 'scope': 'main wing alone (no fuselage, tail or interference), VLM at cp_alpha_deg, one half wing, inviscid; only the SHAPE is meant to be passed on; software testing only, not validated'})
                spanwise_load = _sl
        except Exception as _x:
            spanwise_load = None
    # I55: spanwise lift of the HORIZONTAL TAIL alone (role htail), same convention as spanwise_load: its own VLM run at cp_alpha_deg (no downwash from the wing, no elevator trim, tail incidence as in the geometry file), both halves added then /2, folded onto |y|.
    # total_lift_n keeps its SIGN (negative = download); lift_per_span is signed. This is a component force, not an aircraft trim result.
    spanwise_load_tail = None
    _ih = [i for i, r in enumerate(roles) if r == 'htail']
    if _ih:
        try:
            _hv = ac.vlm_state(aps[1 + _ih[0]], s['cp_alpha_deg'], 0.0, vel1, s['altitude_m'], s['panels_spanwise'], s['panels_chordwise'])
            _tl = ac.spanwise_lift(_hv, s['cp_alpha_deg'], vel1, s['altitude_m'])
            if _tl is not None and all(np.isfinite(_tl['lift_per_span_n_per_m'])):
                _tl.update({'component': names[_ih[0]], 'alpha_deg': float(s['cp_alpha_deg']), 'velocity_mps': float(vel1), 'panels_spanwise': int(s['panels_spanwise']), 'panels_chordwise': int(s['panels_chordwise']), 'n_strips': len(_tl['y_m']),
                            'sign_convention': 'positive = upward lift on the tail, negative = download; total_lift_n is the sum over both halves, lift_per_span_n_per_m is one half',
                            'scope': 'horizontal tail alone (no wing downwash, no fuselage, no elevator trim, not an equilibrium), VLM at cp_alpha_deg, inviscid; software testing only, not validated'})
                spanwise_load_tail = _tl
        except Exception as _x:
            spanwise_load_tail = None
    # I57: side-force distribution of the VERTICAL TAIL (role vtail) alone at sideslip cp_beta_deg (alpha = cp_alpha_deg): own VLM run, one fin, signed Fy along the geometry +y axis (no rudder, no fuselage/wing interference, no propeller slipstream, not a yaw equilibrium).
    spanwise_load_vtail = None
    _iv = [i for i, r in enumerate(roles) if r == 'vtail']
    if _iv:
        try:
            _vv = ac.vlm_state(aps[1 + _iv[0]], s['cp_alpha_deg'], s['cp_beta_deg'], vel1, s['altitude_m'], s['panels_spanwise'], s['panels_chordwise'])
            _fl = ac.spanwise_side_force(_vv, vel1, s['altitude_m'])
            if _fl is not None and abs(_fl['total_side_force_n']) < 1e-6 and max(abs(x) for x in _fl['strip_side_force_n']) < 1e-6:  # numerical noise at zero sideslip: report an exact zero load (documented in scope)
                _fl.update({'total_side_force_n': 0.0, 'strip_side_force_n': [0.0] * len(_fl['z_m']), 'side_force_per_height_n_per_m': [0.0] * len(_fl['z_m']), 'zero_load_note': 'all strip forces were below 1e-6 N (numerical noise); reported as exactly zero'})
            if _fl is not None and all(np.isfinite(_fl['side_force_per_height_n_per_m'])):
                _fl.update({'component': names[_iv[0]], 'alpha_deg': float(s['cp_alpha_deg']), 'beta_deg': float(s['cp_beta_deg']), 'velocity_mps': float(vel1), 'panels_spanwise': int(s['panels_spanwise']), 'panels_chordwise': int(s['panels_chordwise']), 'n_strips': len(_fl['z_m']),
                            'sign_convention': 'signed LATERAL force: panel force component along the geometry +y axis (frame: aircraft geometry axes, x aft, y to the right looking forward, z up); a vertical surface is loaded sideways, so this is not lift; z_m is height above the fin root',
                            'scope': 'vertical tail alone (no rudder deflection, no wing or fuselage interference, no yaw equilibrium), VLM at cp_alpha_deg and cp_beta_deg, inviscid; software testing only, not validated'})
                spanwise_load_vtail = _fl
        except Exception as _x:
            spanwise_load_vtail = None
    contours={}
    strips, loading_note, loading_panels = [], '', None
    if s['enable_cp']:
        try:
            vlm = ac.vlm_state(aps[0], s['cp_alpha_deg'], s['cp_beta_deg'], vel1, s['altitude_m'], s['panels_spanwise'], s['panels_chordwise'])
            pm, pc, pdcp = ac.panels(vlm, vel1, s['altitude_m'])
            if not len(pm) or not np.all(np.isfinite(pdcp)):
                raise ValueError('No finite solved lifting-surface panels.')
            loading_panels = pm, pc, pdcp
            # VLM force projections in wind axes at the specified panel condition.
            F=np.asarray(vlm.forces_geometry,float)
            fx,fy,fz=vlm.op_point.convert_axes(*F.T,from_axes='geometry',to_axes='wind')
            qbar=float(vlm.op_point.dynamic_pressure())
            contours=dict(corners=pc.tolist(),speed=vel1,alpha=s['cp_alpha_deg'],beta=s['cp_beta_deg'],fields={label:np.asarray(values).tolist() for label,values in [('Pressure jump [Pa]',pdcp*qbar),('ΔCp',pdcp),('Lift [N]',-fz),('Induced drag [N]',-fx),('Side force [N]',fy),('Resultant [N]',np.linalg.norm(F,axis=1))]})
            if iw < 0:
                raise ValueError('No main wing is available for chordwise strips.')
            strips = ac.cp_strips(vlm, pm, pc, pdcp, comps[iw]['name'], s['cp_spanwise_y_m'])
        except (ValueError, IndexError, AttributeError, np.linalg.LinAlgError) as exc:
            loading_note = 'VLM loading: chordwise strips unavailable: ' + str(exc)

    files = []
    P = lambda f: str(out / f)
    def _plot(fn, path, *args, caption=None):
        fn(path, *args)  # source plot functions return the figure; the path is what we track
        files.append({'path': str(Path(path).resolve()), 'caption': caption or Path(path).name})
    _plot(ac.plot_coef_vs_alpha, P('01_coefficients_vs_alpha.png'), a_sw, C_sw, ROWS_AC, COEFS, caption='Coefficient curves vs AoA')
    _plot(ac.plot_alpha_derivs, P('02_alpha_derivatives_vs_alpha.png'), a_sw, DA, ROWS_AC, COEFS, caption='Alpha-derivative curves')
    _plot(ac.plot_polar, P('03_drag_polar.png'), C_sw[0, COEFS.index('CL')], cdf.sum(0), cdp.sum(0), cdi, C_sw[0, COEFS.index('CD')], caption='Drag polar')
    _plot(ac.plot_drag, P('04_drag_decomposition.png'), a_sw, cdf, cdp, cdi, [ac.safe(n) for n in names], caption='Drag decomposition')
    for vi, v in enumerate(VARS):
        _plot(ac.plot_pies, P('05_pie_' + v + '.png'), DALL[:, vi, :, 0], ROWS, COEFS, 'Derivatives w.r.t. %s (%s), point 0' % (v, UNITS[vi]), caption='Derivative decomposition ' + v)
    if ncs > 0:
        _plot(ac.plot_cs, P('06_control_surfaces.png'), s['delta_sweep_deg'], CS_SW, cs[0], COEFS, caption='Control-surface coefficient curves')
    if strips:
        _plot(ac.plot_cp, P('07_cp_wing_strips.png'), strips, caption='Main-wing VLM loading ΔCp by spanwise station')
    if loading_panels is not None:
        fig3d = ac.fig_3d(comps, pc, pdcp, 'VLM loading ΔCp at α=%g°, β=%g°, V=%g m/s' % (s['cp_alpha_deg'], s['cp_beta_deg'], vel1))
        html3d = P('09_pressure_3D.html'); fig3d.write_html(html3d, include_plotlyjs='cdn')
        files.append({'path': str(Path(html3d).resolve()), 'caption': 'Interactive 3D VLM loading ΔCp'})

    dtab = pd.concat([ac.deriv_table(DALL, ROWS, VARS, COEFS, UNITS, k, a0[k], v0[k]) for k in range(n0)])
    dpath = P('derivatives.csv'); dtab.to_csv(dpath, index=False)
    files.append({'path': str(Path(dpath).resolve()), 'caption': 'Derivative table (every point)'})
    meta = {'geometry': geometry_file, 'altitude_m': s['altitude_m'], 'velocity_mps': v0.tolist(), 'alpha_deg': a0.tolist(), 'beta_deg': b0.tolist(), 'S_ref_m2': ref[0], 'c_ref_m': ref[1], 'b_ref_m': ref[2], 'xyz_cg_m': [ref[3], ref[4], ref[5]], 'units': UNITS, 'variables': VARS}
    jpath = P('derivatives.json'); ac.deriv_json(jpath, DALL, ROWS, VARS, COEFS, meta)
    files.append({'path': str(Path(jpath).resolve()), 'caption': 'Derivatives JSON (aircraft, components, interference)'})
    cols = ['alpha_deg', 'velocity_mps', 'mach'] + [k + '_' + r for r in ROWS_AC for k in COEFS] + ['d' + k + '_dalpha_' + r for r in ROWS_AC for k in COEFS] + ['CD_friction', 'CD_pressure', 'CD_induced', 'CD_total_decomposed']
    spath = P('sweep_results.csv')
    pd.DataFrame(np.vstack([a_sw, v_sw, mach_sw, C_sw.reshape(-1, n_sw), DA.reshape(-1, n_sw), cdf.sum(0), cdp.sum(0), cdi, cd_total]).T, columns=cols).to_csv(spath, index=False)
    files.append({'path': str(Path(spath).resolve()), 'caption': 'Coefficient sweep table'})
    dcols = ['alpha_deg', 'velocity_mps'] + ['CD_friction_' + ac.safe(n) for n in names] + ['CD_pressure_' + ac.safe(n) for n in names] + ['CD_induced', 'CD_total']
    dpath2 = P('drag_decomposition.csv')
    pd.DataFrame(np.vstack([a_sw, v_sw, cdf, cdp, cdi, cd_total]).T, columns=dcols).to_csv(dpath2, index=False)
    files.append({'path': str(Path(dpath2).resolve()), 'caption': 'Drag decomposition table'})
    cs_tab = pd.DataFrame([[cs[0][j], cs[1][j], k, float(CSD[j, ki, 0]), float(CSD[j, ki, 0]) * np.pi / 180] for j in range(ncs) for ki, k in enumerate(COEFS)], columns=['control_surface', 'component', 'coefficient', 'per_rad', 'per_deg'])
    cpath = P('control_surface_derivatives.csv'); cs_tab.to_csv(cpath, index=False)
    # coefficient control derivatives as flat named leaves so the shared pool serves
    # stability (CL_de, Cm_de, Cl_da, Cl_dr, Cn_da, Cn_dr, CY_dr), flying_qualities (Cm_delta_e, Cl_delta_a,
    # Cn_delta_r via aliases) and the simulations (C_Lde, C_mde, ... via aliases). Per rad, point 0.
    _CS_TAG = {'aileron': 'da', 'elevator': 'de', 'rudder': 'dr', 'flap': 'df'}
    # Null is intentional: disabling a surface withdraws its old canonical
    # result instead of leaving it available to downstream check/model inputs.
    points=[]
    for idx,alpha in enumerate(a0):
        cs_flat = dict.fromkeys(('CL_de', 'Cm_de', 'Cl_da', 'Cn_da', 'Cl_dr', 'Cn_dr', 'CY_dr'))
        for _j, _surf in enumerate(cs[0]):
            _tag = _CS_TAG.get(s.get('control_surfaces',{}).get(_surf,{}).get('role',str(_surf).strip().lower()))
            if _tag:
                _sgn = -1.0 if _tag in ('da', 'dr') else 1.0   # house convention (stability sign checks, FQ/sim defaults): Cl_da > 0, Cn_dr < 0 - the solver's positive aileron is right-TE-down (rolls left, Cl_da < 0) and its positive rudder is TE-to-starboard (yaws right, Cn_dr > 0), so lateral surfaces are sign-flipped when publishing
                for _ki, _k in enumerate(COEFS):
                    if np.isfinite(CSD[_j, _ki, idx]): cs_flat['%s_%s' % (_k, _tag)] = (cs_flat.get('%s_%s' % (_k,_tag)) or 0.) + float(_sgn * CSD[_j, _ki, idx])
        slopes={f'{c}_{v}':DALL[0,j,l,idx] for j,v in enumerate(VARS) for l,c in enumerate(COEFS)}
        points.append(dict(speed=v0[idx],alpha=alpha,beta=float(b0[idx]),rho=float(asb.Atmosphere(altitude=s['altitude_m']).density()),derivatives={**slopes,**cs_flat},coefficients=dict(zip(COEFS,C_sw[0,:,idx]))))
    cs_flat={k:points[0]['derivatives'][k] for k in cs_flat}

    files.append({'path': str(Path(cpath).resolve()), 'caption': 'Control-surface derivative table'})
    if loading_panels is not None:
        ppath = P('panel_loading.csv')
        pd.DataFrame(np.column_stack([pm, pdcp]), columns=['x_m', 'y_m', 'z_m', 'dCp']).to_csv(ppath, index=False)
        files.append({'path': str(Path(ppath).resolve()), 'caption': 'VLM panel loading ΔCp'})

    # the VLM also publishes cl0, cm0 and the drag polar in the approved
    # parabolic form (2*K*CL_alpha*CL0 + K*CL_alpha^2), the same
    # leaves aero_3d_panels publishes, so the three aero modules are interchangeable producers.
    # Reuse the zero-alpha sweep sample only when one exists. Otherwise evaluate
    # exactly 0 deg at the same beta/speed; do not change the user's sweep.
    _zeros = np.flatnonzero(np.isclose(a_sw, 0.0, atol=1e-12, rtol=0.0))
    if _zeros.size:
        _at_zero = C_sw[0, :, _zeros[0]]
    else:
        _at_zero = ac.coefs(ac.run_aero(aps[0], 0.0, b_sw[0], 0.0, 0.0, 0.0, v_sw[0], s['altitude_m']), COEFS, 1)[:, 0]
    _cl0, _cm0 = (float(v) if np.isfinite(v) else None for v in (_at_zero[COEFS.index('CL')], _at_zero[COEFS.index('Cm')]))
    _fixed = np.allclose(v_sw, v_sw[0]) and np.allclose(b_sw,b_sw[0])
    _fit_v = fit_induced_drag_k(C_sw[0, COEFS.index('CL')], cd_total) if _fixed else {'K_induced':None}
    if _fit_v['K_induced'] is None:
        # A single-point or mixed-condition display run still gets a dedicated fixed-condition polar.
        angles = np.array([-4.,-2.,0.,2.,4.,6.])
        speed,beta = np.full(angles.shape,vel1),np.full(angles.shape,float(b_sw[0]))
        polar = ac.coefs(ac.run_aero(aps[0],angles,beta,0.,0.,0.,speed,s['altitude_m']),COEFS,len(angles))
        induced = ac.cd_induced(aps[0],angles,beta,speed,s['altitude_m'],s['panels_spanwise'],s['panels_chordwise'])
        _fit_v=fit_induced_drag_k(polar[COEFS.index('CL')],induced+float((cdf.sum(0)+cdp.sum(0))[0]))
        _fit_v['source']='Dedicated fixed-speed, fixed-sideslip polar'
    else:_fit_v['source']='Fixed-condition alpha sweep'
    _k = _fit_v.get('K_induced')
    _dflat = {str(r['name']): float(r['aircraft']) for r in dtab[dtab['alpha_deg'] == dtab['alpha_deg'].iloc[0]][['name', 'aircraft']].to_dict('records')}
    _cla = _dflat.get('CL_alpha')
    _cd_alpha_form = {'rule': 'CD_alpha = 2*K*CL_alpha*CL0 + K*CL_alpha^2 (approved form; K from this run induced-drag fit - VLM drag is induced only, CL0 at alpha = 0 deg, CL_alpha finite-difference at point 0)',
                      'K_polar': _k, 'cl0': _cl0, 'cl_alpha_per_rad': _cla,   # K_polar, not K_induced: the leaf name must not collide with the bound induced_drag_fit.K_induced in the shared pool
                      'linear_per_rad': (2.0 * _k * _cla * _cl0) if None not in (_k, _cla, _cl0) else None,
                      'quadratic_per_rad2': (_k * _cla * _cla) if None not in (_k, _cla) else None}
    ac_tab = dtab[dtab['alpha_deg'] == dtab['alpha_deg'].iloc[0]][['name', 'unit', 'aircraft']]
    # The source's independent HTML report (write_report/df_html/img_html, removed from the preserved
    # aero_core.py) is not built here: workbench reporting goes through the shared
    # report_payload path. All CSV/JSON exports above and the interactive Plotly artifacts
    # remain this module's saved report assets.

    summary = {
        'S_ref_m2': float(ref[0]), 'c_ref_m': float(ref[1]), 'b_ref_m': float(ref[2]),
        'cg_m': [float(ref[3]), float(ref[4]), float(ref[5])],
        'components': [{'name': n, 'role': r, 'area_m2': (float(g[0]) if g else None), 'span_m': (float(g[1]) if g else None), 'MAC_m': (float(g[2]) if g else None)} for n, r, g in zip(names, roles, geoms)],
        'points':points,'CL0':_cl0,'n_derivative_points': int(n0), 'n_control_surfaces': int(ncs),
        'aircraft_derivatives_point0': ac_tab.to_dict('records'),
        'derivatives_aircraft_point0': {str(r['name']): float(r['aircraft']) for r in ac_tab.to_dict('records')},   # flat key-value form for shared-data bindings
        'control_surface_derivatives': cs_tab.to_dict('records'),
        'control_derivatives': cs_flat,   # flat per-rad leaves for the shared pool
        'spanwise_load': spanwise_load,
        'spanwise_load_tail': spanwise_load_tail,
        'spanwise_load_vtail': spanwise_load_vtail,
        'induced_drag_fit': _fit_v,
        'cd_alpha_form': _cd_alpha_form,
        'cm0': _cm0,
        'vlm_direct': vlm_direct,
        'cs_baseline_deflection_deg': {str(n): float(d) for n, d in zip(cs[0], cs_base)},
        'alpha_sweep_aerobuildup': [{'alpha_deg': float(a_sw[j]), 'CL': float(C_sw[0, COEFS.index('CL')][j]), 'CD': float(C_sw[0, COEFS.index('CD')][j]), 'Cm': float(C_sw[0, COEFS.index('Cm')][j]), 'solver': 'AeroBuildup, whole airplane, total CD'} for j in range(n_sw)],
        'alpha_sweep_vlm': vlm_sweep,
    }
    # cd_delta_elevator_quadratic, DATCOM-style two parts: induced K*CL_de^2
    # (the approved cd_alpha_form construction applied to the elevator) + the profile drag of the deflected
    # elevator from the digitized Roskam fig 4.44 plain-flap chart, scaled by S_e/S_ref (bound from CAD).
    try:
        import sys as _s2
        _p2 = str(Path(__file__).resolve().parent.parent / 'common')
        if _p2 not in _s2.path: _s2.path.insert(0, _p2)
        _cdeq=cd_delta_elevator_quadratic
        _elevs = {str(n): d for n, d in (s.get('control_surfaces') or {}).items() if isinstance(d, dict) and d.get('role',str(n).lower())=='elevator'}
        _cde = _cdeq(_k, cs_flat.get('CL_de'), _elevs, s.get('_elevator_area_m2'), float(ref[0]))
    except Exception:
        _cde = None
    summary['cd_delta_elevator_form'] = _cde
    if isinstance(_cde, dict) and _cde.get('quadratic_per_rad2') is not None: cs_flat['CD_de2'] = _cde['quadratic_per_rad2']
    summary['cruise_drag_N'] = _cruise_drag(summary['induced_drag_fit'], float(ref[0]), vel1, float(s['altitude_m']), float(s.get('total_mass') or 0.0))
    summary['panel_cases']=panel_cases
    summary['panels']=contours
    summary['cp_loading'] = {'enabled': s['enable_cp'], 'note': loading_note, 'stations': [{'requested_y_m': y, 'strip_y_m': yt, 'x_over_c': xn.tolist(), 'dCp': dc.tolist()} for xn, dc, yt, y in strips]}
    summary['CL_trim'] = _trim_cl(float(ref[0]), vel1, float(s['altitude_m']), float(s.get('total_mass') or 0.0))   # level-flight trim CL, serves flying_qualities
    return _json_safe(summary), files


def _trim_cl(S_ref, V, altitude_m, mass_kg):
    """Trim lift coefficient for steady level flight (L = W): CL_trim = m g / (q S) at the run speed and altitude (Nelson, Flight Stability and Automatic Control, ch. 2; same q as _cruise_drag). None without a positive mass. Owner 77392432."""
    if not mass_kg > 0 or not S_ref > 0 or not V or not V > 0:
        return None
    try:
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent.parent / 'common'))
        from TAIR import load as _load
        g = float(_load().get('g0', 9.80665))
    except Exception:
        g = 9.80665
    import aerosandbox as asb
    rho = float(asb.Atmosphere(altitude=altitude_m).density())
    return float(mass_kg * g / (0.5 * rho * V * V * S_ref))


def _cruise_drag(fit, S_ref, V, altitude_m, mass_kg):
    """Drag in level flight at the run speed and altitude with lift equal to weight: CL = m g / (q S), CD = CD0 + K CL^2 from this run's polar fit, D = q S CD.
    None when no mass is given or the polar fit has no CD0 and K."""
    import aerosandbox as asb
    if not mass_kg > 0 or not fit or fit.get('CD0') is None or fit.get('K_induced') is None or not S_ref > 0 or not V > 0:
        return None
    try:
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent.parent / 'common'))
        from TAIR import load as _load
        g = float(_load().get('g0', 9.80665))
    except Exception:
        g = 9.80665
    rho = float(asb.Atmosphere(altitude=altitude_m).density())
    q = 0.5 * rho * V * V
    cl = mass_kg * g / (q * S_ref)
    return float(q * S_ref * (fit['CD0'] + fit['K_induced'] * cl * cl))

def _merge_cad_control_surfaces(s):
    """CAD defines WHICH movable surfaces exist and their geometry; this module detects
    them automatically through the bound input settings._cad_control_surfaces. CAD owns the geometry
    (component, span band, hinge, symmetry); the user keeps deflection_deg and enable. No deflection is
    ever taken from CAD. A leading_edge (slat-like) surface is detected and published but defaults to
    enable False, because the deflection model here is a trailing-edge hinge."""
    cad = s.get('_cad_control_surfaces')
    if not isinstance(cad, list) or not cad:
        return
    cs = s.get('control_surfaces')
    cs = {str(k): dict(v) for k, v in cs.items() if isinstance(v, dict)} if isinstance(cs, dict) else {}
    for d in cad:
        if not isinstance(d, dict):
            continue
        name = str(d.get('name') or '').strip()
        if not name:
            continue
        surf = cs.setdefault(name, {})
        for k in ('component', 'eta_in', 'eta_out'):   # CAD owns the geometry
            if d.get(k) is not None:
                surf[k] = d[k]
        try:
            cf = float(d.get('chord_fraction'))
            surf['hinge'] = cf if d.get('leading_edge') else 1.0 - cf   # hinge as x/c from LE of the aft part; LE device hinges at its aft edge
        except (TypeError, ValueError):
            pass
        surf['symmetric'] = bool(d.get('symmetric', True)) and not bool(d.get('flaperon', False))   # a flaperon is differential by definition
        surf.setdefault('deflection_deg', 0.0)
        surf.setdefault('enable', not bool(d.get('leading_edge', False)))
    s['control_surfaces'] = cs


def validate(inputs):
    issues = []
    s = inputs.get('settings', {})
    if not isinstance(s, dict):
        issues.append('Settings: an object is required.')
        s = {}
    s = _copy.deepcopy(s)   # never mutate the caller's inputs (the run input snapshot is compared)
    _merge_cad_control_surfaces(s)   # auto-detect CAD movable surfaces

    def _num(key, default=None):
        v = s.get(key, default)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            issues.append(key + ': finite number required.')
            return None
        return float(v)

    def _numlist(key):
        v = s.get(key, SETTINGS_DEFAULTS.get(key))
        if not isinstance(v, list) or not v or any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in v):
            issues.append(key + ': a nonempty list of finite numbers is required.')

    geometry = inputs.get('geometry')
    if not str(s.get('geometry_file', '') or '').strip() and not (isinstance(geometry, dict) and geometry):
        issues.append('geometry_file: an aircraft geometry file or a connected CAD geometry is required.')   # blank required field
    _v = s.get('velocity_mps', SETTINGS_DEFAULTS.get('velocity_mps'))
    if not isinstance(_v, (int, float)) or isinstance(_v, bool) or not math.isfinite(_v):
        issues.append('velocity_mps: finite number required.')   # blank required field
    def _sweep(prefix):
        st = _num(prefix + '_start_deg', SETTINGS_DEFAULTS.get(prefix + '_start_deg'))
        sp = _num(prefix + '_step_deg', SETTINGS_DEFAULTS.get(prefix + '_step_deg'))
        en = _num(prefix + '_end_deg', SETTINGS_DEFAULTS.get(prefix + '_end_deg'))
        if sp is not None and sp <= 0:
            issues.append(prefix + '_step_deg: enter a positive step.')
        if en is not None and st is not None and en < st:
            issues.append(prefix + '_end_deg: enter an angle at or above ' + prefix + '_start_deg.')

    if s.get('enable_beta') is not False:
        _num('beta_sweep_deg', SETTINGS_DEFAULTS.get('beta_sweep_deg'))
    if s.get('enable_alpha_sweep') is False:
        _num('alpha_single_deg', SETTINGS_DEFAULTS.get('alpha_single_deg'))
    elif 'alpha_sweep_deg' in s and 'alpha_sweep_start_deg' not in s:
        _numlist('alpha_sweep_deg')   # legacy saved file: a point-by-point alpha list still runs
    else:
        _sweep('alpha_sweep')
    _cs = s.get('control_surfaces');_cs = _cs if isinstance(_cs, dict) and _cs else SETTINGS_DEFAULTS.get('control_surfaces', {})
    _any_surface = any(isinstance(x, dict) and x.get('enable', True) is not False for x in _cs.values())
    if not _any_surface:
        pass   # every control surface is switched off: no deflection sweep is asked
    elif 'delta_sweep_deg' in s and 'delta_sweep_start_deg' not in s:
        _numlist('delta_sweep_deg')   # legacy saved file: a point-by-point deflection list still runs
    else:
        _sweep('delta_sweep')
    for key in ('altitude_m', 'h_ang_deg', 'h_rate_nd', 'dsigma_dbeta', 'delta_step_deg'):
        _num(key, SETTINGS_DEFAULTS.get(key))
    enable_cp = s.get('enable_cp', True)
    if not isinstance(enable_cp, bool):issues.append('enable_cp: expected true or false.')
    if enable_cp is True:
        for key in ('cp_alpha_deg','cp_beta_deg'):_num(key, SETTINGS_DEFAULTS[key])
        ys = s.get('cp_spanwise_y_m', [])
        if not isinstance(ys,list) or len(ys)>24 or any(not isinstance(y,(int,float)) or isinstance(y,bool) or not math.isfinite(y) for y in ys):
            issues.append('cp_spanwise_y_m: enter up to 24 signed y stations in metres as [y1, y2, ...].')
    _m = _num('total_mass', SETTINGS_DEFAULTS.get('total_mass'))
    if _m is not None and _m < 0:
        issues.append('total_mass: zero or a positive mass required.')
    for key in ('panels_spanwise', 'panels_chordwise'):
        v = s.get(key, SETTINGS_DEFAULTS.get(key))
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not (1 <= v <= 200):
            issues.append(key + ': panel count between 1 and 200 required.')
    if s.get('enable_drag_buildup', True) is not False:   # gated fields are not asked while the section toggle is off
        for key in ('q_wing', 'q_htail', 'q_vtail', 'q_fuselage', 'q_nacelle'):
            _num(key, SETTINGS_DEFAULTS.get(key))
    cs = s.get('control_surfaces')
    if isinstance(cs, dict) and cs:
        for name, surf in cs.items():
            if not isinstance(surf, dict):
                issues.append('control_surfaces.' + str(name) + ': an object is required.')
                continue
            if surf.get('enable') is False:
                continue   # a switched-off surface is not asked and not run
            for key in ('eta_in', 'eta_out', 'hinge', 'deflection_deg'):
                v = surf.get(key)
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
                    issues.append('control_surfaces.' + str(name) + '.' + key + ': finite number required.')
    elif 'cs_name' in s:   # legacy saved file: combined per-surface lists still run
        ncs = len(s.get('cs_name') or [])
        for key in ('cs_comp', 'cs_eta_in', 'cs_eta_out', 'cs_hinge', 'cs_sym', 'cs_defl_deg'):
            v = s.get(key)
            if not isinstance(v, list) or len(v) != ncs:
                issues.append(key + ' must be a list with one entry per control surface (' + str(ncs) + ').')
    import importlib.util
    if importlib.util.find_spec('aerosandbox') is None:
        issues.append('The external AeroSandbox solver stack is not installed in this environment; the VLM workflow cannot run here. Install aerosandbox to use this module.')
    return issues

def _run_single(inputs, progress=None, cancel=None):
    issues = validate(inputs)
    if issues:
        raise ValueError('; '.join(issues))
    out = Path(os.environ.get('WB_OUTPUT_DIR', Path.cwd() / 'aero_vlm_Results'))
    out.mkdir(parents=True, exist_ok=True)
    raw = _copy.deepcopy(inputs.get('settings') or {})   # a copy: the run input snapshot is compared against the submitted inputs
    _merge_cad_control_surfaces(raw)   # auto-detect CAD movable surfaces
    s = _copy.deepcopy(SETTINGS_DEFAULTS)
    s.update(raw)
    s['beta_deriv_deg'] = 0.0  # derivative reference only; flight and pressure-loading beta are independent
    if not s['enable_cp']:
        # Keep legacy operating points for independent VLM derivatives/structural loads.
        for k in ('cp_alpha_deg','cp_beta_deg'):
            v=s.get(k)
            if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v):s[k]=SETTINGS_DEFAULTS[k]

    if not s.get('enable_alpha_sweep', True):
        s['alpha_sweep_deg'] = [float(s.get('alpha_single_deg', 0.0))]   # one alpha point only
    elif 'alpha_sweep_start_deg' in raw:   # start/step/end sweep (the legacy point-by-point list passes through untouched)
        st, sp, en = (float(s[k]) for k in ('alpha_sweep_start_deg', 'alpha_sweep_step_deg', 'alpha_sweep_end_deg'))
        s['alpha_sweep_deg'] = [float(v) for v in np.arange(st, en + 0.5 * sp, sp)]
    if 'delta_sweep_start_deg' in raw:
        st, sp, en = (float(s[k]) for k in ('delta_sweep_start_deg', 'delta_sweep_step_deg', 'delta_sweep_end_deg'))
        s['delta_sweep_deg'] = [float(v) for v in np.arange(st, en + 0.5 * sp, sp)]
    cs = raw.get('control_surfaces', None if 'cs_name' in raw else s.get('control_surfaces'))
    if isinstance(cs, dict):   # an empty modern selection means no movable surfaces
        names, comps, ei, eo, hg, sy, df = [], [], [], [], [], [], []
        for name, surf in cs.items():
            if not isinstance(surf, dict) or surf.get('enable') is False:
                continue
            names.append(str(name)); comps.append(str(surf.get('component') or ''))
            ei.append(float(surf.get('eta_in'))); eo.append(float(surf.get('eta_out')))
            hg.append(float(surf.get('hinge'))); sy.append(bool(surf.get('symmetric')))
            df.append(float(surf.get('deflection_deg') or 0.0))
        s['cs_name'], s['cs_comp'], s['cs_eta_in'], s['cs_eta_out'], s['cs_hinge'], s['cs_sym'], s['cs_defl_deg'] = names, comps, ei, eo, hg, sy, df
    if not s.get('enable_beta', False):
        s['beta_sweep_deg'] = 0.0   # sideslip off
    if isinstance(inputs.get('geometry'), dict) and inputs.get('geometry'):
        s['_geometry_object'] = inputs['geometry']
    for _k in ('panels_spanwise', 'panels_chordwise'):
        if float(s[_k]) != int(round(float(s[_k]))): raise ValueError(_k + ': a whole number of panels is required.')
        s[_k] = int(round(float(s[_k])))  # a design-table value arrives as 8.0
    if progress:
        progress(10, 'Building aircraft and running AeroSandbox finite differences.')
    summary, files = evaluate(s, out)
    if progress:
        progress(90, 'Preparing report.')
    warnings = ['External solver results (AeroSandbox AeroBuildup + VLM) reproduced from the source pipeline; integration review only, not scientific validation.',
                'Drag build-up has no wave drag term; the source notes Mach should stay below about 0.7.',
                'alpha-dot/beta-dot use the source tail-lag model with the input d(sigma)/d(beta).']
    if summary['cp_loading']['note']:warnings.append(summary['cp_loading']['note'])
    _le = [str(d.get('name')) for d in ((inputs.get('settings') or {}).get('_cad_control_surfaces') or []) if isinstance(d, dict) and d.get('leading_edge')]
    if _le:
        warnings.append('Leading-edge devices from CAD (' + ', '.join(_le) + ') are detected and their geometry is published, but the deflection model here is a trailing-edge hinge, so they stay switched off (model limitation, no slat physics is claimed).')
    return {'meta': {}, 'inputs': inputs, 'outputs': {'aircraft': summary}, 'files': files, 'warnings': warnings, 'errors': [], 'status': 'completed', 'timing': {}, 'provenance': {}}


def run(inputs, progress=None, cancel=None):
    """One configuration (settings) or, when `cases` is given, several independent configurations as isolated sequential lanes.
    Operating-point axes (alpha, beta, speed, finite-difference perturbations) are batched inside each configuration's solver call;
    the configuration axis is a sequential multiple-case API, not array math and not process parallelism."""
    cases = inputs.get('cases') or []
    if not cases:
        single = _run_single(inputs, progress, cancel)
        if isinstance(single.get('outputs'), dict):
            single['outputs'].setdefault('cases', [])
        return single
    if not isinstance(cases, list) or any(not isinstance(c, dict) for c in cases):
        raise ValueError('cases: a list of objects (settings overrides, optional name) is required.')
    base = inputs.get('settings') or {}
    out = Path(os.environ.get('WB_OUTPUT_DIR', Path.cwd() / (MODULE_ID + '_Results')))
    out.mkdir(parents=True, exist_ok=True)
    lanes, files, warnings = [], [], []
    previous = os.environ.get('WB_OUTPUT_DIR')
    try:
        for i, case in enumerate(cases):
            if cancel and cancel():
                return {'meta': {}, 'inputs': inputs, 'outputs': {'cases': lanes}, 'files': files, 'warnings': warnings, 'errors': [], 'status': 'cancelled', 'timing': {}, 'provenance': {}}
            name = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in str(case.get('name') or 'case%d' % (i + 1)))
            overrides = {k: v for k, v in case.items() if k != 'name'}
            folder = out / ('%02d_%s' % (i + 1, name))
            os.environ['WB_OUTPUT_DIR'] = str(folder)
            if progress:
                progress(int(100 * i / len(cases)), 'Configuration ' + str(i + 1) + ' of ' + str(len(cases)) + '.')
            try:
                r = _run_single({'settings': {**base, **overrides}, 'geometry': inputs.get('geometry') or {}})
                lanes.append({'name': name, 'status': 'completed', 'aircraft': r['outputs']['aircraft']})
                files.extend(r['files'])
                warnings.extend(w for w in r['warnings'] if w not in warnings)
            except Exception as exc:
                lanes.append({'name': name, 'status': 'failed', 'error': str(exc)})
    finally:
        if previous is None:
            os.environ.pop('WB_OUTPUT_DIR', None)
        else:
            os.environ['WB_OUTPUT_DIR'] = previous
    failed = [l['name'] for l in lanes if l['status'] != 'completed']
    if failed:
        warnings.append('Failed configurations: ' + ', '.join(failed))
    first = next((l['aircraft'] for l in lanes if l['status'] == 'completed'), {})
    warnings.append('Multiple configurations ran as independent sequential lanes (not parallel, not array-vectorized across configurations); outputs.aircraft shows the first completed configuration, outputs.cases lists all.')
    return {'meta': {}, 'inputs': inputs, 'outputs': {'aircraft': first, 'cases': lanes}, 'files': files, 'warnings': warnings, 'errors': [], 'status': 'completed', 'timing': {}, 'provenance': {}}


def result_view(result):
    a = result['outputs']['aircraft']
    summary = [{'name': 'Reference area S_ref', 'value': a['S_ref_m2'], 'unit': 'm^2'},
               {'name': 'Reference chord c_ref', 'value': a['c_ref_m'], 'unit': 'm'},
               {'name': 'Reference span b_ref', 'value': a['b_ref_m'], 'unit': 'm'}] + ([{'name': 'Induced-drag K (polar fit)', 'value': a['induced_drag_fit']['K_induced'], 'unit': '-'}, {'name': 'Zero-lift drag CD0 (polar fit)', 'value': a['induced_drag_fit']['CD0'], 'unit': '-'}] if a.get('induced_drag_fit') else []) + ([{'name': 'Trim lift coefficient CL_trim (cruise value, m*g/(q*S))', 'value': a['CL_trim'], 'unit': '-'}, {'name': 'Cruise drag', 'value': a['cruise_drag_N'], 'unit': 'N'}] if a.get('CL_trim') is not None else [])   # trim needs a total mass; without one there is no trim value to show
    groups = [{'title': 'Components', 'columns': ['Name', 'Role', 'Area (m^2)', 'Span (m)', 'MAC (m)'],
               'rows': [[c['name'], c['role'], c['area_m2'], c['span_m'], c['MAC_m']] for c in a['components']]}]
    # everything the run produced must be reachable in the right panel, grouped by analysis type
    if a.get('alpha_sweep_vlm'):
        first = a['alpha_sweep_vlm'][0]
        groups.append({'title': 'Alpha sweep | VLM (lifting surfaces, induced CD only)', 'columns': list(first.keys()),
                       'rows': [[row[k] for k in first.keys()] for row in a['alpha_sweep_vlm']]})
    if a.get('alpha_sweep_aerobuildup'):
        first = a['alpha_sweep_aerobuildup'][0]
        groups.append({'title': 'Alpha sweep | Drag build-up (whole aircraft, total CD)', 'columns': list(first.keys()),
                       'rows': [[row[k] for k in first.keys()] for row in a['alpha_sweep_aerobuildup']]})
    if a.get('induced_drag_fit'):
        groups.append({'title': 'Drag polar fit (CD = CD0 + K CL^2)', 'columns': ['Quantity', 'Value'],
                       'rows': [[k, v] for k, v in a['induced_drag_fit'].items()]})
    if a.get('vlm_direct'):
        vd = a['vlm_direct']
        groups.append({'title': 'VLM direct derivative check', 'columns': ['Quantity', 'Value'],
                       'rows': [[k, v] for k, v in vd.items() if not isinstance(v, (list, dict))] +
                               [['components_modelled', ', '.join(vd.get('components_modelled') or [])],
                                ['components_not_modelled_by_vlm', ', '.join(vd.get('components_not_modelled_by_vlm') or []) or '-']]})
    if a.get('control_derivatives'):
        groups.append({'title': 'Control derivatives (flat, per rad, point 0; house sign convention)', 'columns': ['Leaf', 'per rad'],
                       'rows': [[k, v] for k, v in a['control_derivatives'].items()]})
    def _span_table(rec, xname):
        sc = [[k, v] for k, v in rec.items() if not isinstance(v, (list, dict))]
        x = rec.get(xname) or []
        arr = []
        if x:
            keys = [k for k, v in rec.items() if isinstance(v, list) and len(v) == len(x)]
            rows = [[x[i]] + [rec[k][i] for k in keys] for i in range(len(x))]
            return sc, [xname] + keys, rows
        return sc, None, None
    for _key, _title, _x in (('spanwise_load', 'Spanwise load (main wing, one half)', 'y_m'),
                             ('spanwise_load_tail', 'Spanwise load (horizontal tail, one half)', 'y_m'),
                             ('spanwise_load_vtail', 'Spanwise side force (vertical tail)', 'z_m')):
        if a.get(_key):
            _sc_rows, _cols, _rows = _span_table(a[_key], _x)
            groups.append({'title': _title + ' | scalars', 'columns': ['Quantity', 'Value'], 'rows': _sc_rows})
            if _cols:
                groups.append({'title': _title + ' | strips', 'columns': _cols, 'rows': _rows})
    if a['aircraft_derivatives_point0']:
        first = a['aircraft_derivatives_point0'][0]
        groups.append({'title': 'Aircraft stability derivatives (point 0)', 'columns': list(first.keys()),
                       'rows': [[row[k] for k in first.keys()] for row in a['aircraft_derivatives_point0']]})
    if a['control_surface_derivatives']:
        groups.append({'title': 'Control-surface derivatives', 'columns': ['Control surface', 'Component', 'Coefficient', 'per rad', 'per deg'],
                       'rows': [[r['control_surface'], r['component'], r['coefficient'], r['per_rad'], r['per_deg']] for r in a['control_surface_derivatives']]})
    return {'summary': summary, 'details': groups}


def report_payload(result):
    view = result_view(result)
    sections = [ReportSection(title='Reference geometry', tables=[ReportTable(['Quantity', 'Value', 'Unit'], [[r['name'], r['value'], r['unit']] for r in view['summary']])])]
    sections.extend(ReportSection(title=g['title'], tables=[ReportTable(g['columns'], g['rows'])]) for g in view['details'])
    sections.extend([ReportSection(title='Plots', images=[ReportAsset(f['path'], caption=f['caption']) for f in result['files'] if f['path'].endswith('.png')]),
                     ReportSection(title='Report files', text_files=[ReportAsset(f['path'], title=Path(f['path']).name) for f in result['files'] if not f['path'].endswith('.png')]),
                     ReportSection(title='Method and limitations', paragraphs=[METHODOLOGY, *LIMITATIONS, *ASSUMPTIONS, *REFERENCES])])
    return ReportPayload('VLM AeroSandBox Report', 'Source engineering expressions retained; external solver (AeroSandbox) results, no independent physical verification', alerts=[ReportAlert(w, 'warning') for w in result['warnings']], sections=sections)


def _metadata(kind, unit, description):
    return {'type': kind, 'unit': unit, 'description': description, 'required': True, 'canonical_id': 'TO BE CONFIRMED', 'aircraft_path': None, 'conventions': {'source': 'Supplied VLM AeroSandBox core/main', 'datum': 'TO BE CONFIRMED'}}


@dataclass
class Inputs:
    geometry: dict = field(default_factory=dict, metadata={**_metadata('object', 'm', 'Aircraft geometry object delivered by the workbench result cache (connected CAD block). When present it replaces settings.geometry_file and no file is read.'), 'required': False})
    settings: dict = field(default_factory=lambda: _copy.deepcopy(SETTINGS_DEFAULTS), metadata=_metadata('object', 'declared per field', 'All source main.py inputs: geometry file, flight condition, finite-difference steps, VLM panels, control surfaces.'))
    cases: list = field(default_factory=list, metadata={**_metadata('array', '-', 'Optional configurations: each item is a settings-override object (optional name). Empty runs the single configuration in settings. Sequential lanes, not parallel.'), 'required': False})


@dataclass
class Outputs:
    aircraft: dict = field(default_factory=dict, metadata=_metadata('object', 'mixed', 'Reference geometry, component list, aircraft derivative table, control-surface derivatives.'))
    cases: list = field(default_factory=list, metadata=_metadata('array', '-', 'Per-configuration lanes (name, status, aircraft or error) when cases is given; sequential, not parallel.'))


INPUTS = dataclass_inputs(Inputs)
OUTPUTS = dataclass_inputs(Outputs)
# the demo geometry and flight speed start blank; the Demo_twin demo lives in EXAMPLE_INPUTS (the geometry file stays selectable as a demo). Altitude, sweep study settings and panel counts stay (judgment calls, audit list).
_DEMO_SETTINGS = _copy.deepcopy(SETTINGS_DEFAULTS)
SETTINGS_DEFAULTS.update({'geometry_file': '', 'velocity_mps': ''})
EXAMPLE_INPUTS = {'settings': _copy.deepcopy(_DEMO_SETTINGS)}
BASELINE_INPUTS = _copy.deepcopy(EXAMPLE_INPUTS)
def _surface_component_choices():
    """Control-surface component choices: the component names in the module's geometry file. A saved file may name a component outside this list; the dropdown keeps it selectable."""
    try:
        import json as _json
        d = _json.load(open(Path(__file__).resolve().parent / SETTINGS_DEFAULTS['geometry_file']))
        comps = d.get('components') or (d.get('aircraft') or {}).get('components') or []
        names = [str(c.get('name')) for c in comps if isinstance(c, dict) and c.get('name')]
        return [[n, n] for n in names] or None
    except Exception:
        return None

_SURF_FIELDS = {'enable': {'label': 'Enable', 'description': 'Off: this surface is not run and its inputs stay hidden.'},
                'component': {'label': 'Component', 'description': 'Component this control surface belongs to (components found in the geometry file).', 'choices': _surface_component_choices()},
                'eta_in': {'label': 'Eta in [-]', 'description': 'Inner span fraction of the surface.'},
                'eta_out': {'label': 'Eta out [-]', 'description': 'Outer span fraction of the surface.'},
                'hinge': {'label': 'Hinge [chord fraction]', 'description': 'Hinge-line chord fraction of the surface.'},
                'symmetric': {'label': 'Symmetric', 'description': 'True: the surface deflects symmetrically on both sides.'},
                'deflection_deg': {'label': 'Deflection [deg]', 'description': 'Baseline deflection of this surface for all derivative/sweep runs (positive = trailing edge down); 0 = clean.'}}
_SURF_NESTED = {name: {'label': name.replace('_', ' ').title(), 'nested': {k: ({**v, 'visible_if': {'field': 'enable', 'equals': True}} if k != 'enable' else v) for k, v in _SURF_FIELDS.items()}} for name in SETTINGS_DEFAULTS['control_surfaces']}
UI_SPEC = {'labels': {'settings': 'Analysis settings', 'geometry': 'CAD geometry object (delivered by the connected CAD modeller at Calculate; shown read-only in the CAD geometry panel)', 'cases': 'Batch cases (advanced)'},
           'collapsed': ['cases'],
           'visible_if': {'geometry': {'field': 'geometry', 'equals': '__never_shown__'}},
           'hidden_inputs': ['cases'],   # one case only: the advanced batch lane is not offered
           'nested_visible_if': {'settings': {'alpha_sweep_start_deg': {'field': 'settings.enable_alpha_sweep', 'equals': True}, 'alpha_sweep_step_deg': {'field': 'settings.enable_alpha_sweep', 'equals': True}, 'alpha_sweep_end_deg': {'field': 'settings.enable_alpha_sweep', 'equals': True},
                                              'alpha_single_deg': {'field': 'settings.enable_alpha_sweep', 'equals': False}, 'beta_sweep_deg': {'field': 'settings.enable_beta', 'equals': True},
                                              'alpha_deriv_deg': {'any': []}, 'geometry_file': {'any': []}, 'x_cg_m': {'any': []}, 'z_cg_m': {'any': []},
                                              'h_ang_deg': {'any': []}, 'h_rate_nd': {'any': []}, 'delta_step_deg': {'any': []}, 'vlm_direct_cl_alpha_max_per_rad': {'any': []}}},   # geometry file and CG come from the connected CAD modeller; the FD step knobs are numerics, not analysis inputs; stored values still apply
           'nested': {'settings': {'geometry_file': {'label': 'Geometry file', 'description': 'Aircraft geometry JSON used when no connected CAD object is delivered.'},
                                   'altitude_m': {'label': 'Altitude [m]'},
                                   'velocity_mps': {'label': 'True airspeed [m/s]'},
                                   'total_mass': {'label': 'Aircraft mass for cruise drag [kg]', 'tooltip': 'Mass used to find the drag in level flight at this speed and altitude (lift equal to weight). Zero means no cruise drag is calculated.'},
                                   'alpha_deriv_deg': {'label': 'Derivative alpha points [deg]', 'description': 'Angles of attack where the finite-difference derivatives are evaluated.'},
                                   'beta_deriv_deg': {'label': 'Derivative beta [deg]', 'description': 'Fixed at 0 degrees for lateral derivatives.', 'visible_if': {'field': 'beta_deriv_deg', 'equals': '__never_shown__'}},
                                   'enable_alpha_sweep': {'label': 'Alpha sweep', 'description': 'On: sweep alpha from start to end in steps. Off: one angle of attack only.'},
                                   'alpha_sweep_start_deg': {'label': 'Sweep start [deg]', 'description': 'First angle of attack of the sweep.'},
                                   'alpha_sweep_step_deg': {'label': 'Sweep step [deg]', 'description': 'Angle-of-attack increment of the sweep.'},
                                   'alpha_sweep_end_deg': {'label': 'Sweep end [deg]', 'description': 'Last angle of attack of the sweep.'},
                                   'alpha_single_deg': {'label': 'Alpha [deg]', 'description': 'Single angle of attack when the sweep is off.'},
                                   'enable_beta': {'label': 'Sideslip (beta)', 'description': 'On: run with the sideslip angle below. Off: beta stays 0.'},
                                   'beta_sweep_deg': {'label': 'Beta [deg]', 'description': 'Sideslip angle for the run.'},
                                   'x_cg_m': {'label': 'CG x [m]', 'description': 'CG x-position; empty means 25% MAC of the main wing.'},
                                   'z_cg_m': {'label': 'CG z [m]', 'description': 'CG z-position; empty means the reference plane.'},
                                   'h_ang_deg': {'label': 'Rate step [deg]', 'description': 'Angular perturbation step for the rate derivatives.'},
                                   'h_rate_nd': {'label': 'Nondim rate [-]', 'description': 'Nondimensional rate for the rate derivatives.'},
                                   'enable_drag_buildup': {'label': 'Drag build-up', 'description': 'Friction and pressure drag of every component (Raymer build-up). OFF: only the VLM induced drag is calculated and the inputs below stay greyed out.'},
                                   'q_wing': {'visible_if': {'field': 'enable_drag_buildup', 'equals': True}, 'label': 'Interference factor Q, wing [-]', 'description': 'Raymer drag build-up interference factor for the wing. Empirical, it cannot be calculated from the geometry alone, so a standard value is pre-filled (typically 1.0 for a well-filleted wing).'},
                                   'q_htail': {'visible_if': {'field': 'enable_drag_buildup', 'equals': True}, 'label': 'Interference factor Q, horizontal tail [-]', 'description': 'Raymer drag build-up interference factor for the horizontal tail. Empirical; typical 1.05.'},
                                   'q_vtail': {'visible_if': {'field': 'enable_drag_buildup', 'equals': True}, 'label': 'Interference factor Q, vertical tail [-]', 'description': 'Raymer drag build-up interference factor for the vertical tail. Empirical; typical 1.03.'},
                                   'q_fuselage': {'visible_if': {'field': 'enable_drag_buildup', 'equals': True}, 'label': 'Interference factor Q, fuselage [-]', 'description': 'Raymer drag build-up interference factor for the fuselage. Empirical; typical 1.0.'},
                                   'q_nacelle': {'visible_if': {'field': 'enable_drag_buildup', 'equals': True}, 'label': 'Interference factor Q, nacelle [-]', 'description': 'Raymer drag build-up interference factor for a nacelle. Empirical; typical 1.3 (external nacelle in the flow).'},
                                   'dsigma_dbeta': {'visible_if': {'field': 'enable_drag_buildup', 'equals': True}, 'label': 'Sidewash gradient d(sigma)/d(beta) [-]', 'description': 'Change of sidewash angle per sideslip angle at the vertical tail; the beta-dot (tail-lag) rate derivatives use it. Dimensionless, typical 0.1.'},
                                   'panels_spanwise': {'label': 'Panels spanwise [-]', 'description': 'VLM panel count across the span (1-200).'},
                                   'panels_chordwise': {'label': 'Panels chordwise [-]', 'description': 'VLM panel count along the chord (1-200).'},
                                   'enable_cp': {'label': 'VLM pressure loading (ΔCp)', 'description': 'Show the optional chordwise strips, 3D loading and panel CSV. This is a pressure jump, not separate surface Cp.'},
                                   'cp_alpha_deg': {'label': 'Loading alpha [deg]', 'visible_if': {'field': 'enable_cp', 'equals': True}},
                                   'cp_beta_deg': {'label': 'Loading beta [deg]', 'visible_if': {'field': 'enable_cp', 'equals': True}},
                                   'cp_spanwise_y_m': {'label': 'Main-wing stations y [m]', 'description': 'Up to 24 signed aircraft spanwise coordinates [y1, y2, ...]; empty list uses root and mid-span. The result shows the nearest solved strip on that side.', 'visible_if': {'field': 'enable_cp', 'equals': True}},
                                   'vlm_direct_cl_alpha_max_per_rad': {'label': 'CL_alpha bound [1/rad]', 'description': 'Optional plausibility bound for the direct-VLM lift-curve slope; empty = off.'},
                                   'control_surfaces': {'label': 'Surfaces', 'description': 'One block per control surface; enable a surface to edit its inputs.', 'nested': _SURF_NESTED},
                                   'delta_step_deg': {'label': 'Derivative step [deg]', 'description': 'Deflection step for the control-surface derivatives. Applies only while at least one control surface is enabled.', 'visible_if': {'surfaces_enabled': 'control_surfaces'}},
                                   'delta_sweep_start_deg': {'label': 'Sweep start [deg]', 'description': 'First deflection angle of the control-surface sweep. Applies only while at least one control surface is enabled.', 'visible_if': {'surfaces_enabled': 'control_surfaces'}},
                                   'delta_sweep_step_deg': {'label': 'Sweep step [deg]', 'description': 'Deflection increment of the control-surface sweep. Applies only while at least one control surface is enabled.', 'visible_if': {'surfaces_enabled': 'control_surfaces'}},
                                   'delta_sweep_end_deg': {'label': 'Sweep end [deg]', 'description': 'Last deflection angle of the control-surface sweep. Applies only while at least one control surface is enabled.', 'visible_if': {'surfaces_enabled': 'control_surfaces'}},
                                   '__groups__': [
                                       {'title': 'Flight condition', 'keys': ['altitude_m', 'velocity_mps', 'total_mass', 'beta_deriv_deg', 'enable_alpha_sweep', 'alpha_sweep_start_deg', 'alpha_sweep_step_deg', 'alpha_sweep_end_deg', 'alpha_single_deg', 'enable_beta', 'beta_sweep_deg']},
                                       {'title': 'Geometry and centre of gravity', 'keys': ['geometry_file', 'x_cg_m', 'z_cg_m']},
                                       {'title': 'VLM solver', 'keys': ['panels_spanwise', 'panels_chordwise', 'vlm_direct_cl_alpha_max_per_rad'], 'collapsed': True},
                                       {'title': 'VLM pressure loading (ΔCp)', 'keys': ['enable_cp', 'cp_alpha_deg', 'cp_beta_deg', 'cp_spanwise_y_m']},
                                       {'title': 'Drag build-up', 'keys': ['enable_drag_buildup', 'q_wing', 'q_htail', 'q_vtail', 'q_fuselage', 'q_nacelle', 'dsigma_dbeta'], 'collapsed': True},
                                       {'title': 'Rate derivatives', 'keys': ['h_ang_deg', 'h_rate_nd'], 'collapsed': True},
                                       {'title': 'Control surfaces', 'keys': ['control_surfaces', 'delta_step_deg', 'delta_sweep_start_deg', 'delta_sweep_step_deg', 'delta_sweep_end_deg'], 'collapsed': True}]}}}

"""Elevator drag-due-to-deflection.

DATCOM-style two-part composition (USAF DATCOM sec 6.1: D(CD MIN) profile + D(CDI) induced):
  induced part:  K * CL_de^2   - the parabolic-polar construction (same as cd_alpha_form) applied to the elevator lift derivative; identical
                 physics to Roskam's induced flap-drag term K^2 * (delta_CL)^2.
  profile part:  the plain-flap profile drag increment of Roskam, Airplane Design Part VI, fig 4.44,
                 as digitized by the FAST-GA project (delta_cd at 15 and 60 deg vs chord ratio,
                 quadratic through the origin in deflection), scaled by S_e / S_ref to reference area.

Chart data points (chord_ratio, delta_cd at 15 deg) and (chord_ratio, delta_cd at 60 deg):
FAST-GA repository, src/fastga/models/aerodynamics/components/resources/delta_drag_plain_flap.csv
(https://github.com/supaero-aircraft-design/FAST-GA). Chart range: chord ratio 0.1-0.3, deflection 0-60 deg.
"""
import math as _math

_X15 = (0.1, 0.12534246575342467, 0.1506849315068493, 0.17534246575342466, 0.2, 0.2253424657534246, 0.24931506849315066, 0.27397260273972596, 0.3)
_Y15 = (0.008152173913043487, 0.010326086956521735, 0.012499999999999983, 0.015217391304347822, 0.01739130434782607, 0.02065217391304347, 0.02282608695652172, 0.02608695652173912, 0.02989130434782608)
_X60 = (0.10068493150684932, 0.12602739726027395, 0.1506849315068493, 0.17602739726027394, 0.20068493150684932, 0.2253424657534246, 0.24999999999999994, 0.27397260273972596, 0.3)
_Y60 = (0.0625, 0.08043478260869566, 0.09782608695652173, 0.11630434782608698, 0.13532608695652176, 0.1548913043478261, 0.17608695652173917, 0.1972826086956522, 0.21956521739130438)


def _interp(x, xs, ys):
    x = min(max(float(x), xs[0]), xs[-1])
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


def profile_delta_cd(chord_fraction, deflection_deg):
    """Roskam fig 4.44 plain-flap profile drag increment (2-D, per the flapped surface's own area):
    quadratic in deflection through (0,0), (15, y15(cf)), (60, y60(cf)) - the FAST-GA model."""
    y15 = _interp(chord_fraction, _X15, _Y15); y60 = _interp(chord_fraction, _X60, _Y60)
    a2 = (y60 / 60.0 - y15 / 15.0) / 45.0; a1 = y15 / 15.0 - a2 * 15.0
    d = min(max(abs(float(deflection_deg)), 0.0), 60.0)
    return a2 * d * d + a1 * d


def cd_delta_elevator_quadratic(K_induced, CL_de_per_rad, elevator_surfaces, elevator_area_m2, s_ref_m2):
    """Compose the per-rad^2 coefficient. elevator_surfaces: the module's merged control_surfaces entries
    whose names contain 'elevator' (hinge = 1 - chord_fraction). Returns None when neither part is computable."""
    cf = None
    for _n, d in (elevator_surfaces or {}).items():
        try:
            cf = 1.0 - float(d.get('hinge')); break
        except (TypeError, ValueError):
            continue
    induced = float(K_induced) * float(CL_de_per_rad) ** 2 if K_induced is not None and CL_de_per_rad is not None else None
    profile = None
    try:
        if cf is not None and float(elevator_area_m2) > 0 and float(s_ref_m2) > 0:
            y15 = _interp(cf, _X15, _Y15); y60 = _interp(cf, _X60, _Y60)
            a2 = (y60 / 60.0 - y15 / 15.0) / 45.0
            profile = a2 * (180.0 / _math.pi) ** 2 * float(elevator_area_m2) / float(s_ref_m2)
    except (TypeError, ValueError):
        profile = None
    if induced is None and profile is None:
        return None
    return {'quadratic_per_rad2': (induced or 0.0) + (profile or 0.0),
            'induced_per_rad2': induced, 'profile_per_rad2': profile, 'elevator_chord_fraction': cf,
            'method': ('two parts: induced K*CL_de^2 (approved parabolic form; '
                       'same physics as Roskam K^2*(delta_CL)^2) + profile drag of the deflected elevator '
                       'from the Roskam fig 4.44 plain-flap chart (FAST-GA digitization), scaled by S_e/S_ref. '
                       'Constant-alpha coefficient; the trimmed (constant-lift) increment is smaller (ESDU 87024).'),
            'sources': ['USAF DATCOM sec 6.1 two-part structure (D(CD MIN) + D(CDI))',
                        'Roskam Airplane Design Part VI fig 4.44, digitized by FAST-GA (github.com/supaero-aircraft-design/FAST-GA)',
                        'ESDU 87024 (constant-lift alternative)']}
