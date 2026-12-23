# SPDX-License-Identifier: GPL-3.0-only
"""Aircraft Studio (CAD modeller) module core: workbench wrapper around the supplied aircraft_studio.py data model.
The supplied source was adapted for headless use and cumulative wing stations.
The interactive editor is the PySide6 window cad_modeler_editor.py beside this file (the Tkinter program it replaces is not shipped)."""
import os, copy, hashlib
# ----------------------------------------------------------------------------- SOURCE BEGIN (sha256 of the uploaded file 556fbec5c563e5b4d55563b55b4f708cc2d25350c2bcda129ef9eaf2c813e76a; lines 1-312, tkinter imports omitted)
"""aircraft_studio.py - parametric aircraft builder (wings, fuselage, nacelles, primitives) with interactive 3D view, JSON I/O, reports and STL export.
GUI = Tkinter + matplotlib 3D only (no Qt / VTK; matplotlib's Figure is used without pyplot, so it is Spyder-safe).
Conventions: x = aft, y = right (starboard), z = up, SI units (m, deg). Every statement is kept on ONE line."""
# -------- imports --------
import sys, os, json, csv, math, copy, io, base64
from dataclasses import dataclass, field, asdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
try:
    import TAIR as WP
except ModuleNotFoundError:
    from Modules.common import TAIR as WP
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# -------- palette --------
PALETTE = {"bg": "#f5f7fa", "bg_alt": "#eef1f5", "card": "#e3e7ec", "card_hover": "#d7dce2", "border": "#c5ccd4", "accent_dim": "#4b6b7a", "text": "#1f2933", "text_dim": "#6b7c8f", "success": "#34d399", "warning": "#fbbf24", "danger": "#f87171", "accent": "#f59e0b", "accent_hover": "#fbbf24", "violet": "#fb923c"}
P = PALETTE
COLORS = {"Wing": P["accent_dim"], "Fuselage": "#9db2bf", "Nacelle": P["violet"], "Primitive": P["success"]}

# -------- airfoil generation (NACA 4/5-digit) and reading --------
K5 = {"210": (0.0580, 361.4, 0.0), "220": (0.1260, 51.64, 0.0), "230": (0.2025, 15.957, 0.0), "240": (0.2900, 6.643, 0.0), "250": (0.3910, 3.230, 0.0), "221": (0.1300, 51.99, 0.000764), "231": (0.2170, 15.793, 0.00677), "241": (0.3180, 6.520, 0.0303), "251": (0.4410, 3.191, 0.1355)}  # (m, k1, k2/k1) Abbott & von Doenhoff
def thick(x, t): return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)  # NACA thickness, closed TE
def camber(code, x):
    """Mean-line height and slope for a 4- or 5-digit NACA code."""
    if len(code) == 4:
        m, p = int(code[0]) / 100, int(code[1]) / 10
        if m == 0 or p == 0: return np.zeros_like(x), np.zeros_like(x)
        return np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2)), np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p)**2 * (p - x))
    m, k1, r = K5["2" + code[1] + code[2]]
    sc = int(code[0]) / 2  # design CL = 0.15*L, tables are for L=2
    if r == 0: return sc * np.where(x < m, k1 / 6 * (x**3 - 3 * m * x**2 + m**2 * (3 - m) * x), k1 * m**3 / 6 * (1 - x)), sc * np.where(x < m, k1 / 6 * (3 * x**2 - 6 * m * x + m**2 * (3 - m)), -k1 * m**3 / 6 + 0 * x)
    return sc * np.where(x < m, k1 / 6 * ((x - m)**3 - r * (1 - m)**3 * x - m**3 * x + m**3), k1 / 6 * (r * (x - m)**3 - r * (1 - m)**3 * x - m**3 * x + m**3)), sc * np.where(x < m, k1 / 6 * (3 * (x - m)**2 - r * (1 - m)**3 - m**3), k1 / 6 * (3 * r * (x - m)**2 - r * (1 - m)**3 - m**3))
def naca_xy(code, n=161):
    """Selig-ordered coordinates (upper TE -> LE -> lower TE) of a NACA 4/5-digit airfoil."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yc, dy = camber(code, x)
    th, yt = np.arctan(dy), thick(x, int(code[-2:]) / 100)
    xu, yu, xl, yl = x - yt * np.sin(th), yc + yt * np.cos(th), x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.column_stack([np.r_[xu[::-1], xl[1:]], np.r_[yu[::-1], yl[1:]]])
def read_xy(path):
    """Read x,y pairs from .dat/.csv/.txt (Selig or Lednicer ordering; text lines skipped)."""
    rows = []
    for ln in Path(path).read_text().splitlines():
        try: rows.append([float(v) for v in ln.replace(",", " ").split()[:2]])
        except ValueError: pass
    a = np.array([r for r in rows if len(r) == 2])
    a = a[~(a > 1.5).all(axis=1)]  # drop the Lednicer point-count line
    if a[0, 0] < 0.5:  # Lednicer: upper LE->TE then lower LE->TE -> convert to Selig
        i = int(np.argmin(a[1:, 0])) + 1
        a = np.vstack([a[:i][::-1], a[i:][1:]])
    return a
@lru_cache(maxsize=None)
def af_xy(spec):
    """Airfoil coordinates from a file path or 'naca2412' / 'naca23012' style name."""
    s = spec.strip()
    if os.path.isfile(s): return read_xy(s)
    d = s.lower().replace("naca", "").strip()
    if d.isdigit() and len(d) in (4, 5) and (len(d) == 4 or "2" + d[1] + d[2] in K5): return naca_xy(d)
    raise ValueError(f"unknown airfoil '{spec}' (use naca####, naca##### or a file)")
@lru_cache(maxsize=None)
def af_ul(spec, n):
    """Upper/lower surface heights resampled on a common cosine x/c grid (so different airfoils can be lofted together)."""
    a = af_xy(spec)
    c = np.ptp(a[:, 0])
    x, y = (a[:, 0] - a[:, 0].min()) / c, a[:, 1] / c
    i = int(np.argmin(x))
    xs = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    return xs, np.interp(xs, x[:i + 1][::-1], y[:i + 1][::-1]), np.interp(xs, x[i:], y[i:])
def af_ring(spec, n, te=0.002):
    """Closed section ring (upper TE->LE->lower TE) with a small finite trailing-edge thickness."""
    xs, yu, yl = af_ul(spec, n)
    return np.column_stack([np.r_[xs[::-1], xs[1:]], np.r_[yu[::-1] + te / 2 * xs[::-1], yl[1:] - te / 2 * xs[1:]]])

# -------- mesh utilities: loft, orientation, area/volume, transforms, STL --------
def vol(V, F): return float(np.einsum("ij,ij->", V[F][:, 0], np.cross(V[F][:, 1], V[F][:, 2])) / 6)  # signed volume (divergence theorem)
def area(V, F): return float(0.5 * np.linalg.norm(np.cross(V[F][:, 1] - V[F][:, 0], V[F][:, 2] - V[F][:, 0]), axis=1).sum())
def loft(rings, cap0=True, cap1=True, wrap=False):
    """Skin through closed rings (S,N,3) -> (vertices, triangles); optional fan caps; wrap=True also closes the span direction (torus)."""
    S, N, _ = rings.shape
    V, j, F = rings.reshape(-1, 3), np.arange(rings.shape[1]), []
    jn = (j + 1) % N
    for i in range(S if wrap else S - 1):
        i2 = (i + 1) % S
        F += [np.c_[i * N + j, i * N + jn, i2 * N + jn], np.c_[i * N + j, i2 * N + jn, i2 * N + j]]
    if cap0 and not wrap:
        V = np.vstack([V, rings[0].mean(0)])
        F.append(np.c_[np.full(N, len(V) - 1), jn, j])  # root cap
    if cap1 and not wrap:
        V = np.vstack([V, rings[-1].mean(0)])
        F.append(np.c_[np.full(N, len(V) - 1), (S - 1) * N + j, (S - 1) * N + jn])  # tip cap
    F = np.vstack(F)
    F = F[np.linalg.norm(np.cross(V[F][:, 1] - V[F][:, 0], V[F][:, 2] - V[F][:, 0]), axis=1) > 1e-14]  # drop zero-area triangles at pinched poles/apex
    return V, (F if vol(V, F) >= 0 else F[:, ::-1])  # outward-facing normals
def rot(rx, ry, rz):
    """Rotation matrix Rz*Ry*Rx (right-handed, degrees); +ry = nose-up for x-aft axes."""
    a, b, c = np.radians([rx, ry, rz])
    return np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]) @ np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]) @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
def write_stl(path, meshes, scale=1.0):
    """Binary STL of all (V,F) meshes, coordinates multiplied by scale."""
    t = np.vstack([(V * scale)[F] for V, F in meshes]).astype(np.float32)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    rec = np.zeros(len(t), dtype=[("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20), t
    Path(path).write_bytes(b"aircraft_studio".ljust(80, b" ") + np.uint32(len(t)).tobytes() + rec.tobytes())
def integ(f, x): return float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(x)))  # trapezoid rule

# -------- component classes (data objects) --------
@dataclass
class Component:
    """Base: name, placement (origin + Euler rotations about own origin), mirror flag, visibility."""
    name: str = "Component"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    symmetric: bool = False
    visible: bool = True
    def smooth(self): return True
    def meshes(self, ac):
        """World-space meshes: local geometry rotated, translated and (optionally) mirrored about the XZ plane."""
        R, out = rot(self.rx, self.ry, self.rz), []
        for V, F in self.local(ac):
            V = V @ R.T + np.array([self.x, self.y, self.z])
            out.append((V, F))
            if self.symmetric: out.append((V * np.array([1, -1, 1]), F[:, ::-1]))
        return out
    def props(self, ac):
        ms = self.meshes(ac)
        lo, hi = np.min([V.min(0) for V, F in ms], 0), np.max([V.max(0) for V, F in ms], 0)
        return [("Wetted area (m2)", f"{sum(area(V, F) for V, F in ms):.4g}"), ("Volume (m3)", f"{sum(vol(V, F) for V, F in ms):.4g}"), ("Bounding box dx, dy, dz (m)", f"{hi[0]-lo[0]:.4g}, {hi[1]-lo[1]:.4g}, {hi[2]-lo[2]:.4g}")]
@dataclass
class WingSection:
    """Root-relative projected station, chord, and incoming panel sweep, dihedral and section twist."""
    station_y_m: float = 0.0
    chord: float = 1.0
    sweep: float = 0.0
    sweep_loc: float = 25.0
    dihedral: float = 0.0
    twist: float = 0.0
    airfoil: str = "naca2412"
@dataclass
class Wing(Component):
    """Multi-section wing / tail. Row 0 of `sections` is the root (only chord, twist, airfoil used)."""
    name: str = "Wing"
    symmetric: bool = True
    twist_ref: float = 25.0
    sections: list = field(default_factory=lambda: [WingSection(chord=1.4), WingSection(station_y_m=3.0, chord=0.7, sweep=8.0)])
    def __post_init__(self):
        self.sections = [WingSection(**r) for r in WP.station_rows([asdict(r) if isinstance(r,WingSection) else r for r in self.sections])]
    def layout(self):
        """Local leading-edge coordinates (x, projected y, z), from root to tip."""
        return np.asarray(WP.geometry([asdict(r) for r in self.sections])[1])
    def root_cap(self): return not (self.symmetric and abs(self.y) < 1e-9 and abs(self.rx) < 1e-9 and abs(self.rz) < 1e-9)  # halves share the root plane -> no cap
    def local(self, ac):
        rings, f = [], self.twist_ref / 100
        for s, p in zip(self.sections, self.layout()):
            r, t = af_ring(s.airfoil, ac.n_af), math.radians(s.twist)
            u, v = (r[:, 0] - f) * s.chord, r[:, 1] * s.chord  # coordinates about the twist axis
            rings.append(np.column_stack([u * math.cos(t) + v * math.sin(t) + f * s.chord + p[0], np.full(len(u), p[1]), -u * math.sin(t) + v * math.cos(t) + p[2]]))
        return [loft(np.array(rings), cap0=self.root_cap())]
    def props(self, ac):
        p, k = self.layout(), (2 if self.symmetric else 1)
        y, xle, c = p[:, 1], p[:, 0], np.array([s.chord for s in self.sections])
        sh, c2, ym = WP.integrals(y, c, y)
        _, _, xm = WP.integrals(y, c, xle)
        mac, ym, xm = c2/sh, ym/sh, xm/sh + self.x
        return [("Span (m)", f"{k*y[-1]:.4g}"), ("Planform area (m2)", f"{k*sh:.4g}"), ("Aspect ratio", f"{(k*y[-1])**2/(k*sh):.4g}"), ("Taper ratio", f"{c[-1]/c[0]:.4g}"), ("MAC (m)", f"{mac:.4g}"), ("MAC y (m)", f"{ym:.4g}"), ("MAC leading edge x (m)", f"{xm:.4g}"), ("MAC quarter-chord x (m)", f"{xm+0.25*mac:.4g}"), ("LE sweep (deg)", f"{math.degrees(math.atan2(xle[-1]-xle[0], y[-1])):.4g}"), ("Quarter-chord sweep (deg)", f"{math.degrees(math.atan2(xle[-1]+0.25*c[-1]-xle[0]-0.25*c[0], y[-1])):.4g}")] + super().props(ac)
@dataclass
class Station:
    """Fuselage cross-section at axial position x: 'circle' (center yc,zc + radius r) or 'points' (closed polygon ys[], zs[])."""
    x: float = 0.0
    kind: str = "circle"
    yc: float = 0.0
    zc: float = 0.0
    r: float = 0.5
    ys: list = field(default_factory=list)
    zs: list = field(default_factory=list)
    def ring(self, n):
        """Closed section as n points (y,z): counter-clockwise, starting at the top, uniformly spaced in arc length (so stations loft cleanly)."""
        if self.kind == "circle":
            t = np.linspace(0, 2 * np.pi, n, endpoint=False)
            return np.column_stack([self.yc - self.r * np.sin(t), self.zc + self.r * np.cos(t)])
        y, z = np.array(self.ys, float), np.array(self.zs, float)
        if len(y) < 3 or len(y) != len(z): raise ValueError("a 'points' station needs >= 3 points with equal y and z counts")
        if 0.5 * (np.dot(y, np.roll(z, -1)) - np.dot(z, np.roll(y, -1))) < 0: y, z = y[::-1], z[::-1]  # force CCW
        i0 = int(np.argmin(np.arctan2(-(y - y.mean()), z - z.mean()) % (2 * np.pi)))
        y, z = np.roll(y, -i0), np.roll(z, -i0)  # start at the top
        y, z = np.r_[y, y[0]], np.r_[z, z[0]]
        s = np.r_[0, np.cumsum(np.hypot(np.diff(y), np.diff(z)))]
        q = np.linspace(0, s[-1], n, endpoint=False)
        return np.column_stack([np.interp(q, s, y), np.interp(q, s, z)])
def parea(r): return 0.5 * abs(np.dot(r[:, 0], np.roll(r[:, 1], -1)) - np.dot(r[:, 1], np.roll(r[:, 0], -1)))
def stations_from_csv(path):
    """Read 'x,y,z' rows; consecutive rows with the same x form one cross-section (y vector, z vector)."""
    st = []
    for r in csv.reader(Path(path).read_text().splitlines()):
        try: x, y, z = [float(v) for v in r[:3]]
        except ValueError: continue  # header / blank
        if st and abs(st[-1].x - x) < 1e-9:
            st[-1].ys.append(y)
            st[-1].zs.append(z)
        else: st.append(Station(x, "points", ys=[y], zs=[z]))
    return sorted(st, key=lambda s: s.x)
@dataclass
class Fuselage(Component):
    """Fuselage lofted through x-stations (circles and/or 3-D point cross-sections)."""
    name: str = "Fuselage"
    stations: list = field(default_factory=lambda: [Station(0.0, r=0.05), Station(0.8, r=0.42), Station(3.5, r=0.45), Station(5.0, r=0.2, zc=0.1), Station(5.6, r=0.04, zc=0.15)])
    def __post_init__(self): self.stations = [s if isinstance(s, Station) else Station(**s) for s in self.stations]
    def local(self, ac):
        rings = []
        for s in sorted(self.stations, key=lambda s: s.x):
            r = s.ring(ac.n_phi)
            rings.append(np.column_stack([np.full(len(r), s.x), r[:, 0], r[:, 1]]))
        return [loft(np.array(rings))]
    def props(self, ac):
        st = sorted(self.stations, key=lambda s: s.x)
        A = max(parea(s.ring(ac.n_phi)) for s in st)
        L = st[-1].x - st[0].x
        return [("Length (m)", f"{L:.4g}"), ("Max cross-section area (m2)", f"{A:.4g}"), ("Fineness ratio L/D_eq", f"{L/math.sqrt(4*A/math.pi):.4g}")] + super().props(ac)
@dataclass
class Nacelle(Component):
    """Body of revolution about the local x axis built from an airfoil. Ring: the airfoil is revolved at `radius` (annular cowl/duct); solid: half-thickness is revolved (max radius = radius)."""
    name: str = "Nacelle"
    length: float = 1.5
    radius: float = 0.3
    airfoil: str = "naca0012"
    solid: bool = False
    def local(self, ac):
        xs, yu, yl = af_ul(self.airfoil, ac.n_af)
        ph = np.linspace(0, 2 * np.pi, ac.n_phi, endpoint=False)
        if self.solid:
            r = self.radius * (yu - yl) / (yu - yl).max()
            return [loft(np.array([np.column_stack([np.full(len(ph), x * self.length), ri * np.cos(ph), ri * np.sin(ph)]) for x, ri in zip(xs, r)]), False, False)]
        ring = af_ring(self.airfoil, ac.n_af)
        R = self.radius + ring[:, 1] * self.length  # airfoil height offsets the radius: upper surface = outer cowl
        return [loft(np.array([np.column_stack([ring[:, 0] * self.length, R * np.cos(p), R * np.sin(p)]) for p in ph]), wrap=True)]
SHAPES = ["sphere", "box", "cylinder", "prism", "cone"]
@dataclass
class Primitive(Component):
    """Standard solids along local x: sphere/ellipsoid, box, cylinder, n-sided prism, cone/frustum (end scale `taper`)."""
    name: str = "Primitive"
    shape: str = "box"
    sx: float = 1.0
    sy: float = 0.5
    sz: float = 0.5
    n_sides: int = 6
    taper: float = 1.0
    def smooth(self): return self.shape in ("sphere", "cylinder", "cone")
    def local(self, ac):
        h, n = self.sx / 2, ac.n_phi
        if self.shape == "sphere":
            t, ry, rz = np.linspace(0, 2 * math.pi, n, endpoint=False), (self.sy if self.sy != self.sz else self.sx) / 2, (self.sz if self.sy != self.sz else self.sx) / 2  # equal sy,sz -> true sphere
            return [loft(np.array([np.column_stack([np.full(n, -h * math.cos(p)), ry * math.sin(p) * np.cos(t), rz * math.sin(p) * np.sin(t)]) for p in np.linspace(0, math.pi, 25)]), False, False)]
        m, off, k = {"box": (4, math.pi / 4, math.sqrt(2)), "prism": (max(3, self.n_sides), 0, 1), "cylinder": (n, 0, 1), "cone": (n, 0, 1)}[self.shape]
        t = np.linspace(0, 2 * math.pi, m, endpoint=False) + off
        return [loft(np.array([np.column_stack([np.full(m, xx), k * self.sy / 2 * sc * np.cos(t), k * self.sz / 2 * sc * np.sin(t)]) for xx, sc in ((-h, 1.0), (h, 0.0 if self.shape == "cone" else self.taper))]))]
TYPES = {"Wing": Wing, "Fuselage": Fuselage, "Nacelle": Nacelle, "Primitive": Primitive}
MAKERS = {"Wing": lambda n: Wing(name=n), "Horizontal tail": lambda n: Wing(name=n, x=5.0, z=0.25, sections=[WingSection(chord=0.8, airfoil="naca0012"), WingSection(station_y_m=1.3, chord=0.45, sweep=15, airfoil="naca0012")]), "Vertical tail": lambda n: Wing(name=n, x=4.8, z=0.35, rx=90, symmetric=False, sections=[WingSection(chord=1.0, airfoil="naca0012"), WingSection(station_y_m=1.1, chord=0.55, sweep=30, airfoil="naca0012")]), "Fuselage": lambda n: Fuselage(name=n), "Nacelle": lambda n: Nacelle(name=n, x=1.5, y=1.5, symmetric=True), "Sphere": lambda n: Primitive(name=n, shape="sphere", sx=0.6, sy=0.6, sz=0.6), "Box": lambda n: Primitive(name=n, shape="box"), "Cylinder": lambda n: Primitive(name=n, shape="cylinder", sy=0.4, sz=0.4), "Prism": lambda n: Primitive(name=n, shape="prism", sy=0.5, sz=0.5), "Cone": lambda n: Primitive(name=n, shape="cone", sy=0.5, sz=0.5)}

# -------- aircraft container: JSON, report, example --------
@dataclass
class Aircraft:
    """Top-level data object holding global settings and the component list."""
    name: str = "Aircraft"
    n_af: int = 60
    n_phi: int = 48
    view_n_af: int = 14
    view_n_phi: int = 12
    stl_scale: float = 1000.0
    components: list = field(default_factory=list)
    initial_density_kg_m3: float | None = None
    def to_json(self, path):
        d = asdict(self)
        if d.get('initial_density_kg_m3') is None:d.pop('initial_density_kg_m3',None)
        for dc, c in zip(d["components"], self.components): dc["type"] = type(c).__name__  # type tag for reloading
        Path(path).write_text(json.dumps(d, indent=1))
    @staticmethod
    def from_json(path):
        d = json.loads(Path(path).read_text())
        d.pop("initial_mass_estimate",None)
        d.pop("reference", None)   # Calculate results carry the CAD reference numbers for downstream consumers; they are not part of the model
        comps = [TYPES[c.pop("type")](**c) for c in d.pop("components", [])]
        return Aircraft(**d, components=comps)
def report(ac, tables=True):
    """Plain-text report: per-component placement, computed properties and (optionally) the defining tables."""
    L = [f"AIRCRAFT REPORT: {ac.name}", f"Components: {len(ac.components)}   (x aft, y right, z up; metres, degrees)", ""]
    tot = 0.0
    for c in ac.components:
        L += [f"== {type(c).__name__}: {c.name} ==", f"  origin ({c.x:g}, {c.y:g}, {c.z:g}) m   rotation ({c.rx:g}, {c.ry:g}, {c.rz:g}) deg   mirrored: {c.symmetric}"]
        try: pr = c.props(ac)
        except Exception as e: pr = [("error", str(e))]
        L += [f"  {k}: {v}" for k, v in pr]
        tot += sum(float(v) for k, v in pr if k.startswith("Wetted"))
        if tables and isinstance(c, Wing): L += ["  #  station_y_m  chord  sweep  sweep@%c  dihedral  twist  airfoil"] + [f"  {i}  {s.station_y_m:g}  {s.chord:g}  {s.sweep:g}  {s.sweep_loc:g}  {s.dihedral:g}  {s.twist:g}  {s.airfoil}" for i, s in enumerate(c.sections)]
        if tables and isinstance(c, Fuselage): L += ["  x  kind  yc  zc  r  (points: y | z)"] + [f"  {s.x:g}  {s.kind}  {s.yc:g}  {s.zc:g}  {s.r:g}  {s.ys} | {s.zs}" if s.kind == "points" else f"  {s.x:g}  {s.kind}  {s.yc:g}  {s.zc:g}  {s.r:g}" for s in c.stations]
        L.append("")
    return "\n".join(L + [f"Total wetted area (sum of components, overlaps not removed): {tot:.4g} m2"])
def example():
    """Small twin-engine demo aircraft."""
    fus = Fuselage(name="Fuselage", stations=[Station(0.0, r=0.04), Station(0.5, r=0.30), Station(1.5, r=0.48), Station(3.0, "points", ys=[0, .45, .5, .42, 0, -.42, -.5, -.45], zs=[.5, .4, 0, -.4, -.5, -.4, 0, .4]), Station(4.5, r=0.42, zc=0.02), Station(6.2, r=0.16, zc=0.18), Station(6.9, r=0.04, zc=0.25)])
    wing = Wing(name="Main wing", x=2.2, z=-0.15, symmetric=True, sections=[WingSection(chord=1.7), WingSection(station_y_m=3.2 * math.cos(math.radians(2)), chord=1.0, sweep=4, dihedral=2, twist=-1), WingSection(station_y_m=3.2 * math.cos(math.radians(2)) + 1.6 * math.cos(math.radians(4)), chord=0.55, sweep=12, dihedral=4, twist=-2, airfoil="naca0012")])
    return Aircraft(name="Demo twin", components=[fus, wing, MAKERS["Horizontal tail"]("H-tail"), MAKERS["Vertical tail"]("V-tail")])

# ----------------------------------------------------------------------------- SOURCE END
# ----------------------------------------------------------------------------- SUPPLIED EDITOR DATA RULES BEGIN (supplied lines 485-513 and 533-538: section-insert rules and field specs, no Tk)
def wing_new(rows, i, side):
    """Insert a wing section: between two sections it splits the segment (planform unchanged); at the ends it extends the wing."""
    j = i if side < 0 else i + 1
    if 0 < j < len(rows):
        a, b = rows[j - 1], rows[j]
        new = copy.deepcopy(b)
        new.station_y_m, new.chord, new.twist = (a.station_y_m + b.station_y_m)/2, (a.chord + b.chord)/2, (a.twist + b.twist)/2
        return j, new
    if j == 0:  # extend the root inboard; existing gaps stay unchanged
        new, old = copy.deepcopy(rows[0]), rows[0]
        for r in rows: r.station_y_m += 0.2
        old.sweep, old.dihedral, old.sweep_loc = 0.0, 0.0, 25.0
        return 0, new
    new = copy.deepcopy(rows[-1])
    new.station_y_m += (rows[-1].station_y_m - rows[-2].station_y_m)/2
    new.chord *= 0.7
    return j, new
def fus_new(rows, i, side):
    """Insert a fuselage station halfway between neighbours (circles interpolate), or beyond the ends at half size."""
    j = i if side < 0 else i + 1
    if 0 < j < len(rows):
        a, b = rows[j - 1], rows[j]
        new = copy.deepcopy(b)
        new.x = (a.x + b.x) / 2
        if a.kind == b.kind == "circle": new.yc, new.zc, new.r = (a.yc + b.yc) / 2, (a.zc + b.zc) / 2, (a.r + b.r) / 2
        return j, new
    new = copy.deepcopy(rows[0] if j == 0 else rows[-1])
    new.x += -0.5 if j == 0 else 0.5
    new.r *= 0.5
    return j, new
WCOLS = [("station_y_m", "Station y [m]", "f"), ("chord", "Chord", "f"), ("sweep", "Sweep", "f"), ("sweep_loc", "Sweep @%c", "f"), ("dihedral", "Dihedral", "f"), ("twist", "Twist", "f"), ("airfoil", "Airfoil", "a")]
FCOLS = [("x", "X", "f"), ("kind", "Type", "k"), ("yc", "Yc", "f"), ("zc", "Zc", "f"), ("r", "Radius", "f"), ("ys", "Y vector", "v"), ("zs", "Z vector", "v")]
BASE = [("name", "Name", "s"), ("symmetric", "Mirror about XZ plane", "b"), ("x", "X origin (m)", "f"), ("y", "Y origin (m)", "f"), ("z", "Z origin (m)", "f"), ("rx", "Rotate X (deg) [90 = fin]", "f"), ("ry", "Rotate Y = incidence (deg)", "f"), ("rz", "Rotate Z = yaw (deg)", "f")]
EXTRA = {"Wing": [("twist_ref", "Twist axis (% chord)", "f")], "Fuselage": [], "Nacelle": [("length", "Length / chord (m)", "f"), ("radius", "Radius of revolution (m)", "f"), ("airfoil", "Airfoil", "a"), ("solid", "Solid (revolve half-thickness)", "b")], "Primitive": [("shape", "Shape", SHAPES), ("sx", "Length X / diameter (m)", "f"), ("sy", "Width Y (m)", "f"), ("sz", "Height Z (m)", "f"), ("n_sides", "Prism sides", "i"), ("taper", "End scale (cone=0)", "f")]}
LIGHT = np.array([0.35, 0.25, 0.9]) / np.linalg.norm([0.35, 0.25, 0.9])  # headlight direction for simple shading
VIEWS = {"isometric": (22, -125), "top": (90, -90), "front": (0, 180), "side": (0, -90)}  # (elev, azim) camera presets
# ----------------------------------------------------------------------------- SUPPLIED EDITOR DATA RULES END
from TAIR import dataclass_inputs, ReportPayload, ReportSection, ReportTable, ReportAsset, ReportAlert
from dataclasses import dataclass as _dc, field as _field
from pathlib import Path

MODULE_ID = 'cad_modeler'
META = {'id': MODULE_ID, 'name': 'CAD modeller (Aircraft Studio)', 'version': '1.0.0', 'capability': 'parametric-aircraft-geometry', 'status': 'experimental', 'priority': 0}
DESCRIPTION = 'Parametric aircraft builder (wings, fuselage, nacelles, primitives). This window reads an aircraft definition, reports every component, and exports the geometry JSON, STL files and a preview. Edit the aircraft interactively in the Qt editor (Run menu, Open interactive editor: component tree, forms, section tables, 3D view, airfoils, report, images, STL), save its JSON, and point this module at the saved file. The unchanged Tkinter original stays in the module folder.'
METHODOLOGY = 'The supplied Aircraft Studio data model is retained unchanged: NACA 4/5-digit or file airfoils, lofted wing sections, fuselage stations, nacelles and primitives are meshed, and wetted area, volume and bounding box come from the triangle meshes (divergence theorem). The geometry JSON is the same format the supplied Aircraft Studio saves and Aero 3D reads.'
LIMITATIONS = ['Software integration of the supplied geometry model. No scientific validation is claimed.', 'Total wetted area is the sum of components with overlaps not removed (as in the supplied report).', 'The Qt editor was tested offscreen only (no real desktop session). The former Tkinter program is no longer shipped.']
ASSUMPTIONS = ['Coordinates: x aft, y right, z up, metres and degrees, as in the supplied source.', 'With no aircraft file given, the supplied demo twin-engine aircraft is used.']
REFERENCES = ['Supplied aircraft_studio.py (NACA formulas as coded in the source; bibliographic details TO BE CONFIRMED).']
DEPENDENCIES = ['numpy', 'matplotlib']
ALIASES = {'aircraft_studio': 'cad_modeler', 'cad': 'cad_modeler'}
REPORT_SPEC = {'sections': ['Geometry summary', 'Components', 'Preview', 'Report text', 'Method and limitations'], 'renderer': 'shared rep_core'}

INTERACTIVE_APP = 'cad_modeler_editor.py'

SETTINGS = {
    'aircraft_file': ('Aircraft JSON saved by Aircraft Studio (empty = built-in demo twin)', 'path', '', 'text'),
    'export_stl_each_component': ('Also write one STL per component', 'switch', False, 'bool'),
    'make_preview': ('Write the preview image', 'switch', True, 'bool'),
    'initial_density_kg_m3': ('Initial estimate: uniform effective density [kg/m³] (optional)', 'kg/m^3', '', 'text'),
}
DEFAULTS = {'settings': {k: v[2] for k, v in SETTINGS.items()}}


def ac_geometry_dict(ac):
    """The aircraft as the plain dict that to_json writes (components carry their type tag)."""
    d = asdict(ac)
    if d.get('initial_density_kg_m3') is None:d.pop('initial_density_kg_m3',None)
    for dc, c in zip(d['components'], ac.components): dc['type'] = type(c).__name__
    return d


def wing_reference(ac):
    """Exact CAD reference numbers of the largest wing, in metres: projected span, planform area and mean aerodynamic chord (the same trapezoidal math the calculator publishes as wing_span_m/wing_area_m2/wing_mac_m). None when the aircraft has no wing."""
    main = main_wing(ac)
    if main is None:
        return None
    span, area, mac = planform_numbers(main)
    return {'wing_span_m': span, 'wing_area_m2': area, 'wing_mac_m': mac}


def planform_numbers(w):
    y = w.layout()[:, 1]; chords = [r.chord for r in w.sections]
    area, c2, _ = WP.integrals(y, chords)
    sides = 2 if w.symmetric else 1
    return float(sides * (y[-1]-y[0])), sides * area, c2 / area


def main_wing(ac):
    # Use the largest horizontal wing, excluding fins (the aero role convention).
    wings = []
    for w in ac.components:
        if isinstance(w, Wing):
            pts = w.layout(); tip = rot(w.rx,w.ry,w.rz) @ (pts[-1]-pts[0])
            if abs(tip[1]) >= abs(tip[2]):
                wings.append(w)
    return max(wings, key=lambda w: planform_numbers(w)[1], default=None)


def side_outline(geo):
    """Outline in aircraft x/z, without silently choosing among fuselages or discarding rotation."""
    fs=[c for c in geo.get('components',[]) if c.get('type')=='Fuselage']
    if len(fs)!=1:return [],[],'CAD needs exactly one fuselage for the side outline.'
    f=fs[0]
    if any(abs(f.get(k,0.0))>1e-10 for k in ('rx','ry','rz')):
        return [],[],'A rotated CAD fuselage has no supported station-based side outline; enter an aircraft-frame outline.'
    st=sorted(f.get('stations',[]),key=lambda q:q['x'])
    if len(st)<2:return [],[],'CAD fuselage needs at least two stations.'
    fx,fz=f.get('x',0.0),f.get('z',0.0)
    def extremes(q):
        if q.get('kind')!='circle' and q.get('zs'):return min(q['zs']),max(q['zs'])
        return q.get('zc',0.)-q.get('r',0.),q.get('zc',0.)+q.get('r',0.)
    xx=[q['x']+fx for q in st]
    zz=[extremes(q) for q in st]
    z=[k[1]+fz for k in zz]+[k[0]+fz for k in reversed(zz)]
    if not all(math.isfinite(n) for n in xx+z):return [],[],'CAD outline contains invalid coordinates.'
    return xx+xx[::-1],z,''


def mass_reference_from_geometry(geo):
    """Estimate quarter-MAC in the same aircraft coordinate frame as the outline."""
    wings=[Wing(**{k:v for k,v in c.items() if k!='type'}) for c in geo.get('components',[]) if c.get('type')=='Wing']
    wing=main_wing(Aircraft(components=wings))
    if wing is None:return {}
    pts=wing.layout();x,y,z=pts.T;chord=[q.chord for q in wing.sections]
    area,c2,xm=WP.integrals(y,chord,x);_,_,ym=WP.integrals(y,chord,y);_,_,zm=WP.integrals(y,chord,z)
    mac=c2/area
    xyz=rot(wing.rx,wing.ry,wing.rz)@np.array([xm/area+mac/4,ym/area,zm/area])+np.array([wing.x,wing.y,wing.z])
    return {'mac':mac,'x_ac':float(xyz[0])}


def reference_payload(ac):
    """The CAD reference numbers as they ride inside a geometry dict: keys prefixed so they can never collide with a bound pool leaf. None when the aircraft has no wing."""
    ref = wing_reference(ac)
    if not ref or ref['wing_area_m2'] <= 0:
        return None
    return {'reference_area_m2': ref['wing_area_m2'], 'reference_span_m': ref['wing_span_m'], 'reference_mac_m': ref['wing_mac_m'],
            'source': 'Aircraft Studio CAD model: projected span, planform area and mean aerodynamic chord of the largest horizontal wing (exact panel integration), metres'}


def load_aircraft(path):
    if not path:
        return example()
    try:
        import wb_cache as _wbc
    except ImportError:
        _wbc = None
    if _wbc is not None and _wbc.is_handle(path):   # in-memory geometry delivered by the workbench session cache: same JSON parse as Aircraft.from_json
        try:
            d = json.loads(_wbc.read_text(path))
            d.pop("initial_mass_estimate",None)
            d.pop("reference", None)
            comps = [TYPES[c.pop("type")](**c) for c in d.pop("components", [])]
            return Aircraft(**d, components=comps)
        except FileNotFoundError as exc:
            raise ValueError(str(exc))
        except Exception as exc:
            raise ValueError('Aircraft geometry could not be read (' + type(exc).__name__ + ': ' + str(exc) + ')')
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parent / p
    if not p.exists():
        raise ValueError('Aircraft file not found: ' + str(path))
    try:
        ac = Aircraft.from_json(p)
    except Exception as exc:
        raise ValueError('Aircraft file could not be read (' + type(exc).__name__ + ': ' + str(exc) + ')')
    return ac


def validate(inputs):
    s = inputs.get('settings', {}) if isinstance(inputs, dict) else {}
    issues = []
    density=s.get('initial_density_kg_m3','')
    if density not in ('',None) and (isinstance(density,bool) or not isinstance(density,(int,float)) or not math.isfinite(density) or density<=0):
        issues.append('settings.initial_density_kg_m3: enter a positive effective density, or leave blank.')
    if not isinstance(s.get('aircraft_file', ''), str):
        issues.append('aircraft_file must be text')
    for k in ('export_stl_each_component', 'make_preview'):
        if not isinstance(s.get(k, False), bool):
            issues.append(k + ' must be true or false')
    cs = inputs.get('control_surfaces', []) if isinstance(inputs, dict) else []
    if cs is None:
        cs = []
    if not isinstance(cs, list):
        issues.append('control_surfaces must be a list of surface rows')
    if not issues:
        try:
            ac = load_aircraft(s.get('aircraft_file', ''))
            if not ac.components:
                issues.append('the aircraft has no components')
            else:
                comp_names = [c.name for c in ac.components]
                for i, row in enumerate(cs):
                    if not isinstance(row, dict):
                        issues.append('control_surfaces row ' + str(i + 1) + ' must be an object')
                        continue
                    name = str(row.get('name') or '').strip()
                    comp = str(row.get('component') or '').strip()
                    label = name or ('row ' + str(i + 1))
                    if not name:
                        issues.append('control_surfaces row ' + str(i + 1) + ': name must not be blank')
                    if not comp:
                        issues.append('control_surfaces ' + label + ': parent component must not be blank')
                    elif comp not in comp_names:
                        issues.append('control_surfaces ' + label + ': parent component "' + comp + '" is not in the aircraft (' + ', '.join(comp_names) + ')')
                    for k in ('eta_in', 'eta_out', 'chord_fraction'):
                        if row.get(k) is None:
                            issues.append('control_surfaces ' + label + ': ' + k + ' must be typed')
                    try:
                        ei, eo = float(row.get('eta_in')), float(row.get('eta_out'))
                        if not (0.0 <= ei < eo <= 1.0):
                            issues.append('control_surfaces ' + label + ': need 0 <= eta_in < eta_out <= 1 (fraction of the parent surface semi-span)')
                    except (TypeError, ValueError):
                        pass
                    try:
                        cf = float(row.get('chord_fraction'))
                        if not (0.0 < cf < 1.0):
                            issues.append('control_surfaces ' + label + ': chord_fraction must be in (0, 1) (fraction of the local chord)')
                    except (TypeError, ValueError):
                        pass
                    for k in ('leading_edge', 'flaperon', 'symmetric'):
                        if k in row and not isinstance(row.get(k), bool):
                            issues.append('control_surfaces ' + label + ': ' + k + ' must be true or false')
        except ValueError as exc:
            issues.append(str(exc))
    return issues


def _num(text):
    return float(str(text).split(',')[0])



def _mass_props(meshes):
    """Geometric (unit-density) mass properties of a closed triangulated solid set, divergence-theorem integration over tetrahedra (origin, a, b, c). Returns (volume [m3], centroid [m], inertia about the centroid for density 1 kg/m3 [m5 = kg m2 per kg/m3]): Ixx, Iyy, Izz, Ixy, Ixz, Iyz. the CAD modeller publishes everything it computes; these are GEOMETRIC values (no mass distribution assumed), named so they can never masquerade as mass inertias."""
    Vt = 0.0; Ct = np.zeros(3); S2 = np.zeros(3); SP = np.zeros(3)
    for V, F in meshes:
        a,b,c=V[F].transpose(1,0,2)
        w=np.einsum('ij,ij->i',a,np.cross(b,c))/6
        Vt+=w.sum()
        Ct+=w@(a+b+c)/4
        S2+=w@(a*a+b*b+c*c+a*b+a*c+b*c)/10
        SP+=w@sum(q*np.roll(q,-1,axis=1) for q in (a,b,c,a+b+c))/20
    if abs(Vt) < 1e-15: return 0.0, [0.0, 0.0, 0.0], {'Ixx_m5': 0.0, 'Iyy_m5': 0.0, 'Izz_m5': 0.0, 'Ixy_m5': 0.0, 'Ixz_m5': 0.0, 'Iyz_m5': 0.0}
    cen = Ct / Vt
    jx = (S2[1] + S2[2]) - Vt * (cen[1]**2 + cen[2]**2)
    jy = (S2[0] + S2[2]) - Vt * (cen[0]**2 + cen[2]**2)
    jz = (S2[0] + S2[1]) - Vt * (cen[0]**2 + cen[1]**2)
    jxy = -SP[0] + Vt * cen[0] * cen[1]; jxz = -SP[2] + Vt * cen[0] * cen[2]; jyz = -SP[1] + Vt * cen[1] * cen[2]   # SP = (xy, yz, zx) from a*np.roll(a,-1) = (ax ay, ay az, az ax)
    return float(Vt), [float(v) for v in cen], {'Ixx_m5': float(jx), 'Iyy_m5': float(jy), 'Izz_m5': float(jz), 'Ixy_m5': float(jxy), 'Ixz_m5': float(jxz), 'Iyz_m5': float(jyz)}

def initial_mass_estimate(ac,density,meshes_by_component=None):
    """An explicit approximate solid-density model, not a physical mass model inferred from geometry."""
    if density in (None,''):return {}
    if isinstance(density,bool) or not isinstance(density,(int,float)) or not math.isfinite(density) or density<=0:
        raise ValueError('Initial effective density must be positive, or left blank.')
    rows=[]
    for i,c in enumerate(ac.components):
        mesh=c.meshes(ac) if meshes_by_component is None else meshes_by_component[i]
        # Identify closed triangulations by coordinates (a mirrored wing shares root vertices
        # across its two mesh pieces). Only polygon boundary edges have odd incidence.
        from collections import Counter
        edges=Counter()
        for V,F in mesh:
            verts=[tuple(round(float(x),9) for x in xyz) for xyz in V]
            for a,b,d in F:
                for u,v in ((a,b),(b,d),(d,a)):
                    if verts[u]!=verts[v]:edges[tuple(sorted((verts[u],verts[v])))]+=1
        if not edges or any(n%2 for n in edges.values()):return {}
        volume,cg,tensor=_mass_props(mesh)
        if volume<=0 or not all(math.isfinite(v) for v in [volume,*cg,*tensor.values()]):return {}
        rows.append((volume,np.array(cg),tensor))
    if not rows:return {}
    volume=sum(r[0] for r in rows);cg=sum(r[0]*r[1] for r in rows)/volume
    keys=['Ixx','Iyy','Izz','Ixy','Ixz','Iyz']; inertia=dict.fromkeys(keys,0.0)
    for v,location,J in rows:
        x,y,z=location-cg
        for k,offset in zip(keys,(y*y+z*z,x*x+z*z,x*x+y*y,-x*y,-x*z,-y*z)):
            inertia[k]+=J[k+'_m5']+v*offset
    result={'mass_kg':float(volume*density),'cg_m':cg.tolist(),'density_kg_m3':float(density),
            **{k+'_kgm2':float(v*density) for k,v in inertia.items()},
            'source':'CAD initial estimate: uniform effective density on solid component volumes; overlaps are not removed; inertia about the estimated CG in aircraft axes.'}
    if not all(math.isfinite(v) and v>0 for v in (result['mass_kg'],result['Ixx_kgm2'],result['Iyy_kgm2'],result['Izz_kgm2'])):return {}
    return result


def component_table(ac):
    rows = []
    for c in ac.components:
        pr = dict(c.props(ac))
        rows.append({'name': c.name, 'type': type(c).__name__, 'x_m': c.x, 'y_m': c.y, 'z_m': c.z, 'mirrored': bool(c.symmetric), 'visible': bool(c.visible),
                     'wetted_area_m2': _num(pr['Wetted area (m2)']), 'volume_m3': _num(pr['Volume (m3)']), 'bbox_m': pr['Bounding box dx, dy, dz (m)'], 'properties': {k: v for k, v in pr.items()}})
    return rows


def _preview(ac, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    ac2 = copy.deepcopy(ac)
    ac2.n_af, ac2.n_phi = ac.view_n_af, ac.view_n_phi
    meshes = [(c, m) for c in ac2.components if c.visible for m in c.meshes(ac2)]
    fig = Figure(figsize=(10, 7.5), dpi=110)
    FigureCanvasAgg(fig)
    allv = np.vstack([V for _, (V, F) in meshes])
    lo, hi = allv.min(0), allv.max(0)
    ctr, r = (lo + hi) / 2, float((hi - lo).max()) / 2 * 1.15  # padded so nothing touches the frame
    views = [('Top view (x aft, y right)', (0, 1), 2, 111, True), ('Side view (x aft, z up)', (0, 2), 1, 224, True), ('Front view (y right, z up)', (1, 2), 0, 223, True)]
    ax3 = fig.add_subplot(2, 2, 1, projection='3d')
    for c, (V, F) in meshes:
        tri = V[F]
        poly = Poly3DCollection(tri, facecolor=COLORS.get(type(c).__name__, '#888888'), edgecolor='none', alpha=0.95)
        ax3.add_collection3d(poly)
    ax3.set_xlim(ctr[0] - r, ctr[0] + r); ax3.set_ylim(ctr[1] - r, ctr[1] + r); ax3.set_zlim(ctr[2] - r, ctr[2] + r)
    ax3.set_box_aspect((1, 1, 1)); ax3.view_init(22, -135); ax3.set_title(ac.name + ' (preview)'); ax3.set_xlabel('x (m)'); ax3.set_ylabel('y (m)'); ax3.set_zlabel('z (m)')
    for i, (title, (a, b), depth, _, _) in enumerate(views):
        ax = fig.add_subplot(2, 2, i + 2)
        items = []
        for c, (V, F) in meshes:
            tri = V[F]
            items += [(float(t[:, depth].mean()), t[:, [a, b]], COLORS.get(type(c).__name__, '#888888')) for t in tri]
        items.sort(key=lambda q: q[0])
        ax.add_collection(PolyCollection([q[1] for q in items], facecolors=[q[2] for q in items], edgecolors='none'))
        ax.set_xlim(ctr[a] - r, ctr[a] + r); ax.set_ylim(ctr[b] - r, ctr[b] + r); ax.set_aspect('equal'); ax.set_title(title, fontsize=9); ax.grid(True, alpha=0.3)
        ax.set_xlabel(('x', 'y', 'z')[a] + ' (m)'); ax.set_ylabel(('x', 'y', 'z')[b] + ' (m)')
        if a == 0:
            ax.invert_xaxis()
    fig.tight_layout()
    fig.savefig(path)


def run(inputs, progress=None, cancel=None):
    issues = validate(inputs)
    if issues:
        raise ValueError('; '.join(issues))
    s = inputs['settings']
    out = Path(os.environ.get('WB_OUTPUT_DIR', Path.cwd() / 'cad_modeler_Results'))
    out.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(10, 'Reading the aircraft definition.')
    if 'aircraft_file' not in s:
        raise ValueError('cad_modeler: settings.aircraft_file was not typed or loaded. Enter the path of the aircraft JSON saved by Aircraft Studio (an empty entry means the built-in demo twin and must be typed on purpose), or use File > Load preset example in the block. No file is chosen silently.')
    ac = load_aircraft(s['aircraft_file'])
    if progress:
        progress(30, 'Meshing components and computing properties.')
    rows = component_table(ac)
    _mp_rows = []
    for _c in ac.components:
        _v, _cen, _j = _mass_props(_c.meshes(ac))
        _mp_rows.append({'name': _c.name, 'volume_m3': _v, 'centroid_m': _cen, 'inertia_unit_density': _j})
    _V_tot = sum(r['volume_m3'] for r in _mp_rows)
    if abs(_V_tot) > 1e-15:
        _cg = [sum(r['volume_m3'] * r['centroid_m'][k] for r in _mp_rows) / _V_tot for k in range(3)]
    else:
        _cg = [0.0, 0.0, 0.0]
    _J_tot = {k: 0.0 for k in ('Ixx_m5', 'Iyy_m5', 'Izz_m5', 'Ixy_m5', 'Ixz_m5', 'Iyz_m5')}
    for r in _mp_rows:
        d = [r['centroid_m'][k] - _cg[k] for k in range(3)]; v = r['volume_m3']
        _J_tot['Ixx_m5'] += r['inertia_unit_density']['Ixx_m5'] + v * (d[1]**2 + d[2]**2)
        _J_tot['Iyy_m5'] += r['inertia_unit_density']['Iyy_m5'] + v * (d[0]**2 + d[2]**2)
        _J_tot['Izz_m5'] += r['inertia_unit_density']['Izz_m5'] + v * (d[0]**2 + d[1]**2)
        _J_tot['Ixy_m5'] += r['inertia_unit_density']['Ixy_m5'] - v * d[0] * d[1]
        _J_tot['Ixz_m5'] += r['inertia_unit_density']['Ixz_m5'] - v * d[0] * d[2]
        _J_tot['Iyz_m5'] += r['inertia_unit_density']['Iyz_m5'] - v * d[1] * d[2]
    if cancel and cancel():
        return {'meta': {}, 'inputs': inputs, 'outputs': {}, 'files': [], 'warnings': [], 'errors': [], 'status': 'cancelled', 'timing': {}, 'provenance': {}}
    files = []
    gj, stl, rep = out / 'aircraft_geometry.json', out / (ac.name.replace(' ', '_') + '.stl'), out / 'aircraft_report.txt'
    geometry_doc = ac_geometry_dict(ac)
    ref = reference_payload(ac)
    if ref: geometry_doc['reference'] = ref
    gj.write_text(json.dumps(geometry_doc, indent=1), encoding='utf-8')
    files.append({'path': str(gj.resolve()), 'caption': 'Aircraft geometry JSON (Aircraft Studio and Aero 3D format)'})
    vis = [m for c in ac.components if c.visible for m in c.meshes(ac)]
    if vis:
        write_stl(stl, vis, ac.stl_scale)
        files.append({'path': str(stl.resolve()), 'caption': 'STL of visible components (scaled by stl_scale = ' + format(ac.stl_scale, 'g') + ')'})
    rep.write_text(report(ac))
    files.append({'path': str(rep.resolve()), 'caption': 'Aircraft report (text)'})
    if s['export_stl_each_component'] or os.environ.get('WB_CALCULATE_ALL_OUTPUTS'):   # Calculate writes every file the module can (the input stays as typed)
        for c in ac.components:
            p = out / ('component_' + c.name.replace(' ', '_') + '.stl')
            write_stl(p, c.meshes(ac), ac.stl_scale)
            files.append({'path': str(p.resolve()), 'caption': 'STL of component ' + c.name})
    if s['make_preview'] and vis:
        if progress:
            progress(70, 'Drawing the preview.')
        png = out / 'aircraft_preview.png'
        _preview(ac, str(png))
        files.append({'path': str(png.resolve()), 'caption': 'Preview: 3D view and top, side and front projections'})
    _wings = [c for c in ac.components if isinstance(c, Wing)]
    _mw = main_wing(ac)
    _wref = wing_reference(ac) or {'wing_span_m': 0.0, 'wing_area_m2': 0.0, 'wing_mac_m': 0.0}
    _wspan, _warea, _wmac = _wref['wing_span_m'], _wref['wing_area_m2'], _wref['wing_mac_m']
    _war = _wspan ** 2 / _warea if _warea > 0 else 0.0
    def _surf_nums(w):   # CAD generates and publishes ALL surface geometry
        pl = w.layout()
        yv, cv = pl[:, 1], np.array([sec.chord for sec in w.sections])
        span_m, area_m2, mac = planform_numbers(w)
        xle = pl[:, 0]
        qc = math.degrees(math.atan2(xle[-1] + 0.25 * cv[-1] - xle[0] - 0.25 * cv[0], yv[-1])) if yv[-1] > 1e-12 else 0.0
        le = math.degrees(math.atan2(xle[-1] - xle[0], yv[-1])) if yv[-1] > 1e-12 else 0.0
        return {'span_m': span_m, 'area_m2': area_m2, 'mac_m': float(mac), 'root_chord_m': float(cv[0]), 'tip_chord_m': float(cv[-1]), 'taper_ratio': float(cv[-1] / cv[0]) if abs(cv[0]) > 1e-15 else 0.0, 'sweep_qc_deg': float(qc),
                'sweep_le_deg': float(le), 'aspect_ratio': float(span_m * span_m / area_m2) if area_m2 > 0 else 0.0,   # consumers get sweeps, AR and airfoil sections per surface
                'airfoil_root': str(w.sections[0].airfoil or ''), 'airfoil_tip': str(w.sections[-1].airfoil or '')}
    _others = [c for c in _wings if c is not _mw]
    def _find_tail(*keys):
        for c in _others:
            if any(k in c.name.lower().replace(' ', '_') for k in keys): return c
        return None
    _ht, _vt = _find_tail('h-tail', 'h_tail', 'horizontal'), _find_tail('v-tail', 'v_tail', 'vertical')
    allv = np.vstack([V for V, F in vis]) if vis else np.zeros((1, 3))
    lo, hi = allv.min(0), allv.max(0)
    _geo_out = geometry_doc
    #| Derived fuselage side-view silhouette for the mass module
    #| (the mass window takes the fuselage x/z outline from CAD). Closed polygon: upper
    #| (centerline + radius, or spline top) nose to tail, then lower tail to nose. Circle
    #| stations use zc +/- r; spline stations use their own z extent (assumption: spline
    #| zs are fuselage-local z ordinates).
    _ox,_oz,_outline_note=side_outline(_geo_out)
    density=s.get('initial_density_kg_m3')
    if density in (None,''):density=ac.initial_density_kg_m3
    initial=initial_mass_estimate(ac,density)
    outputs = {'initial_mass_estimate': initial, 'fuselage_outline_x': _ox, 'fuselage_outline_z': _oz, 'aircraft_name': ac.name, 'n_components': len(ac.components), 'total_wetted_area_m2': sum(r['wetted_area_m2'] for r in rows), 'overall_length_m': float(hi[0] - lo[0]), 'overall_span_m': float(hi[1] - lo[1]), 'overall_height_m': float(hi[2] - lo[2]), 'wing_span_m': _wspan, 'wing_area_m2': _warea, 'wing_aspect_ratio': _war, 'wing_mac_m': _wmac, 'geometric_volume_total_m3': float(_V_tot), 'geometric_cg_x_m': float(_cg[0]), 'geometric_cg_y_m': float(_cg[1]), 'geometric_cg_z_m': float(_cg[2]), 'geometric_inertia_unit_density': _J_tot, 'component_mass_properties': _mp_rows, 'components': rows, 'geometry': _geo_out, 'report_text': report(ac)}
    if _mw is not None:   # full wing chord/taper/sweep set
        _snw = _surf_nums(_mw)
        outputs.update({'wing_root_chord_m': _snw['root_chord_m'], 'wing_tip_chord_m': _snw['tip_chord_m'], 'wing_taper_ratio': _snw['taper_ratio'], 'wing_sweep_qc_deg': _snw['sweep_qc_deg'],
                        'wing_sweep_le_deg': _snw['sweep_le_deg'], 'wing_airfoil_root': _snw['airfoil_root'], 'wing_airfoil_tip': _snw['airfoil_tip']})
    else:
        outputs.update({'wing_root_chord_m': None, 'wing_tip_chord_m': None, 'wing_taper_ratio': None, 'wing_sweep_qc_deg': None, 'wing_sweep_le_deg': None, 'wing_airfoil_root': None, 'wing_airfoil_tip': None})
    for _tag, _comp in (('htail', _ht), ('vtail', _vt)):   # absent surface: keys stay None, the commit skips them - no geometry is ever invented
        _sn = _surf_nums(_comp) if _comp is not None else None
        for _k in ('area_m2', 'span_m', 'mac_m', 'root_chord_m', 'tip_chord_m', 'taper_ratio', 'sweep_qc_deg', 'sweep_le_deg', 'aspect_ratio', 'airfoil_root', 'airfoil_tip'):
            outputs[_tag + '_' + _k] = _sn[_k] if _sn is not None else None
    _cs_out = []   # CAD defines WHICH movable surfaces exist and their geometry; deflections are never written here
    for _r in (inputs.get('control_surfaces') or []):
        _cs_out.append({'role':_r.get('role',str(_r['name']).lower()),'name': str(_r.get('name')).strip(), 'component': str(_r.get('component')).strip(),
                        'eta_in': float(_r.get('eta_in')), 'eta_out': float(_r.get('eta_out')), 'chord_fraction': float(_r.get('chord_fraction')),
                        'leading_edge': bool(_r.get('leading_edge', False)), 'flaperon': bool(_r.get('flaperon', False)),
                        'symmetric': bool(_r.get('symmetric', True)) and not bool(_r.get('flaperon', False))})   # a flaperon is differential by definition
    outputs['control_surfaces'] = _cs_out
    def _cs_integrals(w, row):
        y = w.layout()[:, 1]; chords = [r.chord for r in w.sections]
        a, b = row['eta_in'] * y[-1], row['eta_out'] * y[-1]
        band = [a, *[q for q in y if a < q < b], b]
        area, c2, _ = WP.integrals(band, row['chord_fraction'] * np.interp(band, y, chords))
        sides = 2 if w.symmetric and (row['symmetric'] or row['flaperon']) else 1
        return sides * area, sides * c2
    _flap = [_r for _r in _cs_out if _mw is not None and _r['component'] == _mw.name and not _r['leading_edge'] and (_r['role']=='flap' or _r['flaperon'])]   # flaperons count as flap area (they act as flaps)
    _elev = [_r for _r in _cs_out if _ht is not None and _r['component'] == _ht.name and not _r['leading_edge'] and _r['role']=='elevator']
    outputs['flap_area_m2'] = sum(_cs_integrals(_mw, _r)[0] for _r in _flap) if _flap else None
    outputs['elevator_area_m2'] = sum(_cs_integrals(_ht, _r)[0] for _r in _elev) if _elev else None
    # elevator mean chord from the CS definitions (chord set in % of the local parent chord). Standard area-weighted form, the same weighting as a wing MAC: c_e = int c_e(y)^2 dy / int c_e(y) dy, so that S_e * c_e equals the hinge-moment integral; for a rectangular surface it equals S_e/b_e (Atlas of Engineering, control-surface hinge moment and MAC pages).
    outputs['elevator_mean_chord_m'] = (sum(_cs_integrals(_ht, _r)[1] for _r in _elev) / outputs['elevator_area_m2']) if _elev and outputs['elevator_area_m2'] else None
    warnings = ['Total wetted area adds the components and does not remove overlaps.', 'Geometry integration only. No scientific validation is claimed.']
    if _outline_note:warnings.append(_outline_note)
    if density not in ('',None) and not initial:warnings.append('Initial CAD mass estimate omitted: geometry needs finite, positively oriented solid volumes and positive inertia.')
    return {'meta': {}, 'inputs': inputs, 'outputs': outputs, 'files': files, 'warnings': warnings, 'errors': [], 'status': 'completed', 'timing': {}, 'provenance': {}}


def result_view(result):
    o = result['outputs']
    summary = [{'name': 'Aircraft', 'value': o['aircraft_name'], 'unit': '-'}, {'name': 'Components', 'value': o['n_components'], 'unit': '-'}, {'name': 'Total wetted area (overlaps not removed)', 'value': o['total_wetted_area_m2'], 'unit': 'm^2'},
               {'name': 'Overall length (x)', 'value': o['overall_length_m'], 'unit': 'm'}, {'name': 'Overall span (y)', 'value': o['overall_span_m'], 'unit': 'm'}, {'name': 'Overall height (z)', 'value': o['overall_height_m'], 'unit': 'm'}]
    if o.get('initial_mass_estimate'):
        est=o['initial_mass_estimate'];summary.append({'name':'Initial mass estimate (entered effective density)','value':est['mass_kg'],'unit':'kg'})
    details = [{'title': 'Components', 'columns': ['Name', 'Type', 'x (m)', 'y (m)', 'z (m)', 'Mirrored', 'Wetted area (m^2)', 'Volume (m^3)', 'Bounding box dx, dy, dz (m)'],
                'rows': [[c['name'], c['type'], c['x_m'], c['y_m'], c['z_m'], c['mirrored'], c['wetted_area_m2'], c['volume_m3'], c['bbox_m']] for c in o['components']]}]
    if o.get('geometric_volume_total_m3'):
        summary += [{'name': 'Geometric volume total (unit density)', 'value': o['geometric_volume_total_m3'], 'unit': 'm^3'},
                    {'name': 'Geometric centroid x (unit density)', 'value': o['geometric_cg_x_m'], 'unit': 'm'},
                    {'name': 'Geometric centroid y (unit density)', 'value': o['geometric_cg_y_m'], 'unit': 'm'},
                    {'name': 'Geometric centroid z (unit density)', 'value': o['geometric_cg_z_m'], 'unit': 'm'}]
        details.append({'title': 'Geometric mass properties, whole aircraft (unit density 1 kg/m3 - NOT mass inertias; scale linearly with density)', 'columns': ['Quantity', 'Value', 'Unit'],
                        'rows': [['Total enclosed volume', o['geometric_volume_total_m3'], 'm^3'],
                                 ['Centroid x', o['geometric_cg_x_m'], 'm'], ['Centroid y', o['geometric_cg_y_m'], 'm'], ['Centroid z', o['geometric_cg_z_m'], 'm'],
                                 *[[k.replace('_m5', ''), v, 'm^5 = kg m^2 per kg/m^3'] for k, v in o['geometric_inertia_unit_density'].items()]]})
        details.append({'title': 'Geometric mass properties per component (unit density)', 'columns': ['Component', 'Volume (m^3)', 'Centroid x,y,z (m)', 'Ixx', 'Iyy', 'Izz', 'Ixy', 'Ixz', 'Iyz (m^5)'],
                        'rows': [[r['name'], r['volume_m3'], ', '.join('%.4g' % v for v in r['centroid_m']), r['inertia_unit_density']['Ixx_m5'], r['inertia_unit_density']['Iyy_m5'], r['inertia_unit_density']['Izz_m5'], r['inertia_unit_density']['Ixy_m5'], r['inertia_unit_density']['Ixz_m5'], r['inertia_unit_density']['Iyz_m5']] for r in o['component_mass_properties']]})
    for c in o['components']:
        details.append({'title': c['type'] + ': ' + c['name'], 'columns': ['Property', 'Value'], 'rows': [[k, v] for k, v in c['properties'].items()]})
    return {'summary': summary, 'details': details}


def report_payload(result):
    view = result_view(result)
    pngs = [f for f in result['files'] if f['path'].endswith('.png')]
    sections = [ReportSection(title='Geometry summary', tables=[ReportTable(['Quantity', 'Value', 'Unit'], [[r['name'], r['value'], r['unit']] for r in view['summary']])])]
    sections.extend(ReportSection(title=g['title'], tables=[ReportTable(g['columns'], g['rows'])]) for g in view['details'][:1])
    sections.append(ReportSection(title='Preview', images=[ReportAsset(f['path'], caption=f['caption']) for f in pngs]))
    sections.append(ReportSection(title='Report text', paragraphs=result['outputs']['report_text'].split('\n\n')))
    sections.append(ReportSection(title='Method and limitations', paragraphs=[METHODOLOGY, *LIMITATIONS, *ASSUMPTIONS, *REFERENCES]))
    return ReportPayload('CAD modeller Report', 'Supplied geometry model retained; no independent physical verification', alerts=[ReportAlert(w, 'warning') for w in result['warnings']], sections=sections)


def open_interactive_editor():
    """Start the interactive Qt editor (same functions as the supplied Tkinter editor) as a separate process."""
    import subprocess, sys
    path = Path(__file__).resolve().with_name(INTERACTIVE_APP)
    return subprocess.Popen([sys.executable, str(path)], cwd=str(path.parent))


def open_original_tk_editor():
    """Kept under its old name for callers. The interactive editor is now the PySide6 window next to this file (same functions as the former Tkinter program)."""
    import subprocess, sys
    path = Path(__file__).resolve().with_name('cad_modeler_editor.py')
    return subprocess.Popen([sys.executable, str(path)], cwd=str(path.parent))


def _metadata(kind, unit, description):
    return {'type': kind, 'unit': unit, 'description': description, 'required': True, 'canonical_id': 'TO BE CONFIRMED', 'aircraft_path': None, 'conventions': {'source': 'Supplied aircraft_studio.py', 'datum': 'x aft, y right, z up; origin as defined in the aircraft file'}}


@_dc
class Inputs:
    settings: dict = _field(default_factory=lambda: copy.deepcopy(DEFAULTS['settings']), metadata=_metadata('object', 'declared per field', 'Aircraft file and export switches.'))
    control_surfaces: list = _field(default_factory=list, metadata=_metadata('list', 'declared per row', "Movable-surface definitions: name, parent component, span band eta_in..eta_out (fraction of the parent surface semi-span), chord_fraction (fraction of the local chord the surface occupies), leading_edge (starts at the leading edge, like slats), flaperon, symmetric. CAD defines WHAT exists and its geometry only - deflections stay user inputs in the aero modules, which detect these surfaces automatically."))


@_dc
class Outputs:
    initial_mass_estimate: dict = _field(default_factory=dict, metadata=_metadata('object','kg and kg.m^2','Initial geometric estimate only, from explicit effective density; never a Mass-module publication.'))
    fuselage_outline_x: list = _field(default_factory=list, metadata=_metadata('array', 'm', 'Fuselage side-view silhouette longitudinal coordinates (closed polygon, upper nose-to-tail then lower). Derived from the fuselage stations for the mass module.'))
    fuselage_outline_z: list = _field(default_factory=list, metadata=_metadata('array', 'm', 'Fuselage side-view silhouette vertical coordinates (closed polygon).'))
    aircraft_name: str = _field(default='', metadata=_metadata('string', '-', 'Aircraft name.'))
    n_components: int = _field(default=0, metadata=_metadata('integer', '-', 'Component count.'))
    total_wetted_area_m2: float = _field(default=0.0, metadata=_metadata('number', 'm^2', 'Sum of component wetted areas, overlaps not removed.'))
    overall_length_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Overall x extent of visible components.'))
    overall_span_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Overall y extent of visible components.'))
    overall_height_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Overall z extent of visible components.'))
    wing_span_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Main wing span (largest planform wing, mirrored both sides).'))
    wing_area_m2: float = _field(default=0.0, metadata=_metadata('number', 'm^2', 'Main wing planform area.'))
    wing_aspect_ratio: float = _field(default=0.0, metadata=_metadata('number', '-', 'Main wing aspect ratio (span^2 / planform area). Shared for the aero modules.'))
    wing_mac_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Main wing mean aerodynamic chord.'))
    wing_root_chord_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Main wing root chord.'))
    wing_tip_chord_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Main wing tip chord.'))
    wing_taper_ratio: float = _field(default=0.0, metadata=_metadata('number', '-', 'Main wing taper ratio (tip/root chord).'))
    wing_sweep_qc_deg: float = _field(default=0.0, metadata=_metadata('number', 'deg', 'Main wing quarter-chord sweep.'))
    htail_area_m2: float = _field(default=0.0, metadata=_metadata('number', 'm^2', 'Horizontal tail planform area.'))
    htail_span_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Horizontal tail span.'))
    htail_mac_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Horizontal tail mean aerodynamic chord.'))
    htail_root_chord_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Horizontal tail root chord.'))
    htail_tip_chord_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Horizontal tail tip chord.'))
    htail_taper_ratio: float = _field(default=0.0, metadata=_metadata('number', '-', 'Horizontal tail taper ratio.'))
    htail_sweep_qc_deg: float = _field(default=0.0, metadata=_metadata('number', 'deg', 'Horizontal tail quarter-chord sweep.'))
    vtail_area_m2: float = _field(default=0.0, metadata=_metadata('number', 'm^2', 'Vertical tail planform area.'))
    vtail_span_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Vertical tail span.'))
    vtail_mac_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Vertical tail mean aerodynamic chord.'))
    vtail_root_chord_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Vertical tail root chord.'))
    vtail_tip_chord_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Vertical tail tip chord.'))
    vtail_taper_ratio: float = _field(default=0.0, metadata=_metadata('number', '-', 'Vertical tail taper ratio.'))
    vtail_sweep_qc_deg: float = _field(default=0.0, metadata=_metadata('number', 'deg', 'Vertical tail quarter-chord sweep.'))
    wing_sweep_le_deg: float = _field(default=0.0, metadata=_metadata('number', 'deg', 'Main wing leading-edge sweep.'))
    htail_sweep_le_deg: float = _field(default=0.0, metadata=_metadata('number', 'deg', 'Horizontal tail leading-edge sweep.'))
    vtail_sweep_le_deg: float = _field(default=0.0, metadata=_metadata('number', 'deg', 'Vertical tail leading-edge sweep.'))
    htail_aspect_ratio: float = _field(default=0.0, metadata=_metadata('number', '-', 'Horizontal tail aspect ratio span^2/area.'))
    vtail_aspect_ratio: float = _field(default=0.0, metadata=_metadata('number', '-', 'Vertical tail aspect ratio span^2/area.'))
    wing_airfoil_root: str = _field(default='', metadata=_metadata('string', '-', 'Main wing root-section airfoil name.'))
    wing_airfoil_tip: str = _field(default='', metadata=_metadata('string', '-', 'Main wing tip-section airfoil name.'))
    htail_airfoil_root: str = _field(default='', metadata=_metadata('string', '-', 'Horizontal tail root-section airfoil name.'))
    htail_airfoil_tip: str = _field(default='', metadata=_metadata('string', '-', 'Horizontal tail tip-section airfoil name.'))
    vtail_airfoil_root: str = _field(default='', metadata=_metadata('string', '-', 'Vertical tail root-section airfoil name.'))
    vtail_airfoil_tip: str = _field(default='', metadata=_metadata('string', '-', 'Vertical tail tip-section airfoil name.'))
    control_surfaces: list = _field(default_factory=list, metadata=_metadata('array', '-', 'Normalized movable-surface definitions for the aero modules: name, component, eta_in, eta_out, chord_fraction, leading_edge, flaperon, symmetric. No deflection anywhere - deflections stay user inputs in the aero modules.'))
    flap_area_m2: float = _field(default=0.0, metadata=_metadata('number', 'm^2', 'Total wing flap area (flaperons included) from the control-surface definitions: CS chord fraction integrated over the CS span band with the local chord. Null when no flap is defined.'))
    elevator_area_m2: float = _field(default=0.0, metadata=_metadata('number', 'm^2', 'Total h-tail elevator area from the control-surface definitions: CS chord fraction integrated over the CS span band with the local chord. Null when no elevator is defined.'))
    elevator_mean_chord_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'H-tail elevator mean chord from the control-surface definitions: area-weighted, int c^2 dy / int c dy over the CS span band with the CS chord fraction of the local parent chord. Null when no elevator is defined.'))
    components: list = _field(default_factory=list, metadata=_metadata('array', 'mixed', 'One record per component with placement, wetted area, volume, bounding box and properties.'))
    geometric_volume_total_m3: float = _field(default=0.0, metadata=_metadata('number', 'm^3', 'Total enclosed volume, unit density (geometric, NOT mass).'))
    geometric_cg_x_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Geometric centroid x, unit density.'))
    geometric_cg_y_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Geometric centroid y, unit density.'))
    geometric_cg_z_m: float = _field(default=0.0, metadata=_metadata('number', 'm', 'Geometric centroid z, unit density.'))
    geometric_inertia_unit_density: dict = _field(default_factory=dict, metadata=_metadata('object', 'm^5', 'Whole-aircraft inertia tensor at unit density (geometric, NOT mass inertias).'))
    component_mass_properties: list = _field(default_factory=list, metadata=_metadata('array', 'mixed', 'Per-component volume, centroid and unit-density inertia.'))
    report_text: str = _field(default='', metadata=_metadata('string', '-', 'Supplied plain-text aircraft report.'))
    geometry: dict = _field(default_factory=dict, metadata=_metadata('object', 'm', 'The full aircraft geometry model (Aircraft Studio JSON structure, SI metres and degrees) held in the workbench result cache. Connected blocks read this cached object instead of the saved file.'))


INPUTS = dataclass_inputs(Inputs)
OUTPUTS = dataclass_inputs(Outputs)
EXAMPLE_INPUTS = copy.deepcopy(DEFAULTS)
BASELINE_INPUTS = copy.deepcopy(EXAMPLE_INPUTS)
NESTED_FIELDS = {'settings': {k: v[0] for k, v in SETTINGS.items()}}
UI_SPEC = {'labels': {'settings': 'Aircraft and exports', 'control_surfaces': 'Movable surfaces (definitions only - deflections stay in the aero modules)'}, 'collapsed': [], 'nested': {'settings': {k: {'label': v} for k, v in NESTED_FIELDS['settings'].items()}}, 'table_labels': {'control_surfaces': {'name': 'Name', 'component': 'Parent component', 'eta_in': 'Inner span fraction eta_in', 'eta_out': 'Outer span fraction eta_out', 'chord_fraction': 'Chord fraction (of local chord)', 'leading_edge': 'Leading-edge device (slat-like)', 'flaperon': 'Flaperon', 'symmetric': 'Deflects symmetrically'}}, 'row_templates': {'control_surfaces': {'name': '', 'component': '', 'eta_in': 0.0, 'eta_out': 1.0, 'chord_fraction': 0.25, 'leading_edge': False, 'flaperon': False, 'symmetric': True}}, 'row_buttons': {'control_surfaces': ('Add surface', 'Remove selected')}}

"""Interactive Aircraft Studio editor in the shared Qt framework (same functions as the former Tkinter editor, which is no longer shipped).
Component tree with show/hide, per-component editor tabs (forms and section/station tables), rotatable 3D view, airfoil viewer,
report, four-view images, JSON open/save, STL export (whole / each / selected). The data model and every geometry function come
from cad_modeler_core (the supplied source); this file only holds widgets."""
import sys, os, copy, json, io, shutil, tempfile
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
import numpy as np


from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QPixmap, QImage
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QSplitter, QTreeWidget, QTreeWidgetItem, QTabWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLineEdit, QCheckBox,
                               QComboBox, QPushButton, QToolButton, QMenu, QTableWidget, QTableWidgetItem, QPlainTextEdit, QLabel, QFileDialog, QMessageBox, QGroupBox, QScrollArea, QListWidget,
                               QListWidgetItem, QGridLayout, QDockWidget, QSizePolicy)
from matplotlib.figure import Figure
from matplotlib.colors import to_rgb
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
C=sys.modules[__name__]

BG = '#f5f7fa'


def _style3d(ax):
    ax.set_facecolor(BG)
    ax.set_axis_off()


def _fmt(v, k): return ', '.join(f'{q:g}' for q in v) if k == 'v' else (f'{v:g}' if k == 'f' else str(v))


class FormBox(QWidget):
    """Label/widget grid from (attr, label, kind) specs: f float, i int, b bool, s text, a airfoil, list = choices. Invalid text turns red and is not stored."""
    def __init__(self, obj, specs, cb):
        super().__init__()
        lay = QFormLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for a, lab, kind in specs:
            v = getattr(obj, a)
            if kind == 'b':
                w = QCheckBox(); w.setChecked(bool(v)); w.toggled.connect(lambda val, a=a: (setattr(obj, a, bool(val)), cb()))
            elif isinstance(kind, list):
                w = QComboBox(); w.addItems(kind); w.setCurrentText(str(v)); w.currentTextChanged.connect(lambda val, a=a: (setattr(obj, a, val), cb()))
            else:
                w = QLineEdit('' if kind=='optional_density' and v is None else _fmt(v, kind))
                w.setAccessibleName(lab)
                w.textEdited.connect(lambda txt, a=a, kind=kind, w=w: self.store(obj, a, kind, txt, w, cb, w.accessibleName()))
                if kind == 'a':
                    row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0); h.addWidget(w); b = QPushButton('...'); b.setFixedWidth(34); h.addWidget(b)
                    b.clicked.connect(lambda _=False, w=w: self.browse(w)); lay.addRow(lab, row); continue
            lay.addRow(lab, w)

    @staticmethod
    def browse(w):
        p, _ = QFileDialog.getOpenFileName(None, 'Airfoil file', '', 'Airfoil (*.dat *.csv *.txt);;All (*.*)')
        if p:
            w.setText(p); w.textEdited.emit(p)

    @staticmethod
    def store(obj, a, kind, txt, w, cb, label):
        try:
            val = float(txt) if kind == 'f' else int(txt) if kind == 'i' else txt
            if kind in ('f','i') and not np.isfinite(val):raise ValueError('Enter a finite number.')
            if kind=='optional_density':
                val=None if not txt.strip() else float(txt)
                if val is not None and (not np.isfinite(val) or val<=0):
                    raise ValueError('Positive density required')
            if kind == 'a':
                val = val.strip(); C.af_xy(val)
        except Exception:
            if kind=='optional_density':setattr(obj,a,None);cb()
            w.setProperty('invalidInput',label); w.setToolTip(label+' — invalid value'); w.setStyleSheet('background:#f8c8c8'); return
        w.setProperty('invalidInput',None); w.setToolTip(''); w.setStyleSheet(''); setattr(obj, a, val); cb()



def _parse(t, k):
    if k == 'f': return float(t)
    if k == 'v': return [float(q) for q in t.replace(';', ',').split(',') if q.strip()]
    if k == 'a':
        C.af_xy(t.strip()); return t.strip()
    if k == 'k':
        if t.strip().lower() not in ('circle', 'points'): raise ValueError('type must be circle or points')
        return t.strip().lower()
    return t


class RowTable(QWidget):
    """Editable table over a list of dataclass rows with Add before / Add after / Delete (+ extra buttons)."""
    def __init__(self, rows, cols, new, cb, minrows=2, locked=(), sortkey=None, extra=()):
        super().__init__()
        self.rows, self.cols, self.new, self.cb, self.minrows, self.locked, self.sortkey = rows, cols, new, cb, minrows, locked, sortkey
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.t = QTableWidget(0, len(cols)); self.t.setHorizontalHeaderLabels([c[1] for c in cols]); self.t.setSelectionBehavior(QTableWidget.SelectRows); self.t.setSelectionMode(QTableWidget.SingleSelection)
        self.t.setMinimumHeight(190); lay.addWidget(self.t)
        bar = QHBoxLayout()
        for text, fn in [('Add before', lambda: self.add(-1)), ('Add after', lambda: self.add(1)), ('Delete', self.delete)] + [(n, (lambda f=f: f(self))) for n, f in extra]:
            b = QPushButton(text); b.clicked.connect(lambda _=False, fn=fn: fn()); bar.addWidget(b)
        lay.addLayout(bar); self.fill(); self.t.itemChanged.connect(self.edited)

    def cur(self):
        r = self.t.currentRow(); return r if r >= 0 else -1

    def fill(self, sel=None):
        self.t.blockSignals(True); self.t.setRowCount(len(self.rows))
        for r, row in enumerate(self.rows):
            for c, (a, h, k) in enumerate(self.cols):
                it = QTableWidgetItem(_fmt(getattr(row, a), k)); it.setTextAlignment(Qt.AlignCenter)
                if r == 0 and a in self.locked: it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.t.setItem(r, c, it)
        self.t.resizeColumnsToContents(); self.t.blockSignals(False)
        if sel is not None and self.rows: self.t.selectRow(sel)

    def edited(self, it):
        r, c = it.row(), it.column(); a, h, k = self.cols[c]; row = self.rows[r]
        try:
            value = _parse(it.text(), k)
            if a == 'station_y_m' and (not np.isfinite(value) or r == 0 or
                value <= self.rows[r-1].station_y_m or
                (r+1 < len(self.rows) and value >= self.rows[r+1].station_y_m)):
                raise ValueError('Stations must increase from the root.')
            setattr(row, a, value)
        except Exception as exc:
            self.fill(r); QMessageBox.warning(self,'CAD input',f'Row {r+1} · {h} — {exc}'); return
        if self.sortkey: self.rows.sort(key=self.sortkey)
        self.fill(next(i for i, q in enumerate(self.rows) if q is row)); self.cb()

    def add(self, side):
        i = self.cur()
        if i < 0: i = 0 if side < 0 else len(self.rows) - 1
        j, obj = self.new(self.rows, i, side); self.rows.insert(j, obj); self.fill(j); self.cb()

    def delete(self):
        i = self.cur()
        if i < 0 or len(self.rows) <= self.minrows: return
        del self.rows[i]
        if i == 0 and self.cols[0][0] == 'station_y_m':
            origin = self.rows[0].station_y_m
            for row in self.rows: row.station_y_m -= origin
        self.fill(min(i, len(self.rows) - 1)); self.cb()


class _ViewImage(QLabel):
    """Keep a plot visible as the in-app results pane is resized."""
    def __init__(self, data):
        super().__init__(); self.original = QPixmap.fromImage(QImage.fromData(data))
        self.setMinimumSize(95, 68); self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setAlignment(Qt.AlignCenter)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setPixmap(self.original.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class Studio(QMainWindow):
    def __init__(self, aircraft=None, inputs_panel=None):
        super().__init__()
        self.setWindowTitle('Aircraft Studio (CAD modeller)'); self.resize(1750, 960)
        self.inputs_panel = inputs_panel
        self.ac, self.sel, self.box, self.zoom = aircraft or C.Aircraft(name='Untitled'), None, None, 1.0
        self.tabs, self.mcache, self.coll = {}, {}, None
        self.tris, self.rgba = np.zeros((0, 3, 3)), np.zeros((0, 4))
        self.job = QTimer(self); self.job.setSingleShot(True); self.job.setInterval(120); self.job.timeout.connect(self.render)
        self.statusBar().showMessage('Ready'); self._toolbar()
        if inputs_panel is None: self._file_menu()
        self._calculation = None; self._calc_status = ''
        self.progress_log = QPlainTextEdit(); self.progress_log.setReadOnly(True); self.progress_log.setMaximumBlockCount(300)
        self.progress_dock = QDockWidget('Calculate progress', self); self.progress_dock.setObjectName('cadCalculateProgress')
        self.progress_dock.setWidget(self.progress_log); self.addDockWidget(Qt.BottomDockWidgetArea, self.progress_dock)
        self.progress_dock.hide()
        if inputs_panel is None: self.menuBar().addMenu('View').addAction(self.progress_dock.toggleViewAction())
        sp = QSplitter(); self.setCentralWidget(sp)
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True); self.tree_label = QLabel('Component tree'); self.tree.itemSelectionChanged.connect(self.tree_sel); self.tree.itemChanged.connect(self.tree_check)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu); self.tree.customContextMenuRequested.connect(self.tree_menu)
        lw = QWidget(); ll = QVBoxLayout(lw); ll.setContentsMargins(0, 0, 0, 0); ll.setSpacing(2); ll.addWidget(self.tree_label); ll.addWidget(self.tree); sp.addWidget(lw)
        self.center = QTabWidget(); sp.addWidget(self.center)
        self.fig3 = Figure(facecolor=BG); self.ax = self.fig3.add_subplot(111, projection='3d'); _style3d(self.ax); self.fig3.subplots_adjust(left=0, right=1, bottom=0, top=1); self.ax.view_init(elev=22, azim=-125)
        self.cv3 = FigureCanvasQTAgg(self.fig3); self.cv3.mpl_connect('scroll_event', self.on_scroll)
        w3 = QWidget(); l3 = QVBoxLayout(w3); l3.addWidget(self.cv3, 1); l3.addWidget(QLabel('left-drag: rotate   |   scroll: zoom   |   middle-drag: pan')); self.center.addTab(w3, '3D View')
        wa = QWidget(); la = QVBoxLayout(wa); self.af_list = QListWidget(); self.af_list.itemChanged.connect(lambda _i: self.draw_airfoils())   # holds the show/hide state; the drop-down below is its view
        self.af_btn = QToolButton(); self.af_btn.setText('Airfoils (show / hide) \u25be'); self.af_btn.setPopupMode(QToolButton.InstantPopup); self.af_menu = QMenu(self.af_btn); self.af_btn.setMenu(self.af_menu); la.addWidget(self.af_btn, 0, Qt.AlignLeft)
        self.fig_af = Figure(facecolor=BG); self.ax_af = self.fig_af.add_subplot(111); self.cv_af = FigureCanvasQTAgg(self.fig_af); la.addWidget(self.cv_af, 1); self.center.addTab(wa, 'Airfoils')
        self.rep = QPlainTextEdit(); self.rep.setReadOnly(True); self.rep.setStyleSheet('font-family:monospace')
        self.img_area = QScrollArea(); self.img_host = QWidget(); self.img_grid = QGridLayout(self.img_host); self.img_area.setWidget(self.img_host); self.img_area.setWidgetResizable(True)
        if inputs_panel is None:
            self.center.addTab(self.rep, 'Report'); self.center.addTab(self.img_area, 'Images')
        else:
            self.rep.setParent(self); self.rep.hide(); self.img_area.setParent(self); self.img_area.hide()
        for col in (0, 1): self.img_grid.setColumnStretch(col, 1)
        for row in (1, 3): self.img_grid.setRowStretch(row, 1)
        right = QWidget(); rl = QVBoxLayout(right); hd = QHBoxLayout(); add = QToolButton(); add.setText('+ Add'); add.setPopupMode(QToolButton.InstantPopup); m = QMenu(add)
        for k in ['Wing', 'Horizontal tail', 'Vertical tail', 'Fuselage', 'Nacelle']: m.addAction(k, lambda k=k: self.add(C.MAKERS[k](self.uniq(k))))
        sub = m.addMenu('Primitive')
        for k in ['Sphere', 'Box', 'Cylinder', 'Prism', 'Cone']: sub.addAction(k, lambda k=k: self.add(C.MAKERS[k](self.uniq(k))))
        add.setMenu(m); hd.addWidget(add); cl = QPushButton('Close tab'); cl.clicked.connect(lambda: self.close_tab()); hd.addWidget(cl); hd.addStretch(1); rl.addLayout(hd)
        self.right = QTabWidget(); self.right.setTabsClosable(False); rl.addWidget(self.right); sp.addWidget(right); sp.setSizes([230, 825, 670])
        self.t0 = QWidget(); self.right.addTab(self.t0, 'Aircraft'); self.fill_aircraft_tab(); self.render()

    # ---- helpers ----
    def guard(self, fn):
        try: return fn()
        except Exception as e: QMessageBox.critical(self, 'Error', str(e))

    def changed(self):
        if hasattr(self,'on_edit'):self.on_edit()
        self.mark_outputs_stale(); self.job.start()

    def mark_outputs_stale(self):
        """A model edit makes the files of the last Calculate outdated: a STALE.txt in that folder makes the workbench ignore them until Calculate is run again."""
        try:
            for d in Path(os.getcwd()).glob('*_Results'):   # every Calculate folder of this window's working folder, whatever the aircraft was called
                if d.is_dir() and (d / 'calc_stamp.json').is_file(): (d / 'STALE.txt').write_text('The model was edited, replaced or reloaded after the last Calculate. Press Calculate again.', encoding='utf-8')
        except Exception: pass

    def uniq(self, base):
        n = 1
        while any(c.name == f'{base} {n}' for c in self.ac.components): n += 1
        return f'{base} {n}'

    def _file_menu(self):
        fm = self.menuBar().addMenu('File')
        for t, f in [('New', self.new), ('Open JSON...', self.open), ('Save JSON...', self.save), (None, None), ('Load preset example', self.load_preset)]:
            if t is None: fm.addSeparator()
            else: fm.addAction(t, f)

    def _toolbar(self):
        tb = self.addToolBar('Main'); tb.setMovable(False); self.main_toolbar = tb
        if self.inputs_panel is None: hd = QLabel('AIRCRAFT STUDIO  \u25cf'); hd.setStyleSheet('font-weight:bold; color:#f59e0b; padding:0 14px 0 4px'); tb.addWidget(hd)
        for t, f in [('New', self.new), ('Open JSON', self.open), ('Save JSON', self.save), ('Load preset example', self.load_preset), (None, None), ('Calculate', self.calc), ('Generate Report', self.gen_report), ('Generate Images', self.gen_images)]:
            if self.inputs_panel is not None and t in ('Calculate','Generate Report','Generate Images'): continue
            if t is None: tb.addSeparator()
            else:
                act = tb.addAction(t, f)
                if t == 'Calculate': self.calc_action = act
        ex = QToolButton(); ex.setText('Export'); ex.setPopupMode(QToolButton.InstantPopup); m = QMenu(ex)
        for t, f in [('Report (.txt / .md)', self.exp_report), ('Images (folder)', self.exp_images), ('STL - whole aircraft', self.stl_all), ('STL - each component (folder)', self.stl_each), ('STL - selected component', self.stl_sel)]:
            if self.inputs_panel is None or t.startswith('STL'): m.addAction(t, f)
        ex.setMenu(m); tb.addWidget(ex); tb.addSeparator()
        for t, v in [('Iso', 'isometric'), ('Top', 'top'), ('Front', 'front'), ('Side', 'side')]: tb.addAction(t, lambda v=v: self.set_view(*C.VIEWS[v]))
        tb.addAction('Fit', self.fit)
        cb = tb.widgetForAction(self.calc_action) if self.inputs_panel is None else None
        if cb is not None: cb.setStyleSheet('QToolButton { background:#f59e0b; color:#1a1a1a; font-weight:bold; padding:4px 10px; border-radius:3px; } QToolButton:hover { background:#fbbf24; }')   # the Tk window's accent Calculate button

    # ---- component tree ----
    def refresh_tree(self):
        self.tree.blockSignals(True); opened = {self.tree.topLevelItem(0).child(i).text(0) for i in range(self.tree.topLevelItem(0).childCount()) if self.tree.topLevelItem(0).child(i).isExpanded()} if self.tree.topLevelItemCount() else set()
        self.tree.clear(); root = QTreeWidgetItem([self.ac.name]); self.tree.addTopLevelItem(root); root.setExpanded(True); selitem = None
        for i, c in enumerate(self.ac.components):
            it = QTreeWidgetItem([f'{c.name}   [{type(c).__name__}]']); it.setData(0, Qt.UserRole, i); it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(0, Qt.Checked if c.visible else Qt.Unchecked); root.addChild(it)
            if isinstance(c, C.Wing): kids = [f"{'Root' if k == 0 else 'Section ' + str(k)}: chord {s.chord:g} m, {s.airfoil}" for k, s in enumerate(c.sections)]
            elif isinstance(c, C.Fuselage): kids = [f'x = {s.x:g} m ({s.kind})' for s in sorted(c.stations, key=lambda s: s.x)]
            else: kids = []
            for t in kids: it.addChild(QTreeWidgetItem([t]))
            it.setExpanded(it.text(0) in opened)
            if c is self.sel: selitem = it
        self.tree.blockSignals(False)
        if selitem is not None:
            self.tree.blockSignals(True); self.tree.setCurrentItem(selitem); self.tree.blockSignals(False)

    def comp_of(self, item):
        while item is not None and item.data(0, Qt.UserRole) is None: item = item.parent()
        return None if item is None else self.ac.components[item.data(0, Qt.UserRole)]

    def tree_sel(self):
        s = self.tree.selectedItems(); c = self.comp_of(s[0]) if s else None
        if c is None: return
        self.sel = c; self.open_editor(c); self.job.start()   # selecting a component does not edit the aircraft or stale its exports

    def tree_check(self, item, col):
        if item.data(0, Qt.UserRole) is None: return
        self.ac.components[item.data(0, Qt.UserRole)].visible = item.checkState(0) == Qt.Checked; self.changed()

    def tree_menu(self, pos):
        c = self.comp_of(self.tree.itemAt(pos))
        if c is None: return
        m = QMenu(self)
        m.addAction('Open editor', lambda: self.open_editor(c)); m.addAction('Show / hide', lambda: (setattr(c, 'visible', not c.visible), self.changed()))
        m.addAction('Duplicate', lambda: self.duplicate(c)); m.addAction('Delete', lambda: self.delete(c)); m.exec(self.tree.viewport().mapToGlobal(pos))

    # ---- 3D view ----
    def update_mesh(self): self.tris, self.rgba = self.build_tris(SimpleNamespace(n_af=self.ac.view_n_af, n_phi=self.ac.view_n_phi))

    def build_tris(self, res, ac=None, selected_name=None, strict=False):
        T, Cc = [], []
        if len(self.mcache) > 60: self.mcache.clear()
        model = self.ac if ac is None else ac
        for c in model.components:
            if not c.visible: continue
            key = json.dumps([C.asdict(c), res.n_af, res.n_phi], sort_keys=True)
            try:
                if key not in self.mcache: self.mcache[key] = np.vstack([V[F] for V, F in c.meshes(res)])
            except Exception as e:
                if strict: raise
                self.statusBar().showMessage(f'{c.name}: {e}'); continue
            t = self.mcache[key]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
            rgb = np.array(to_rgb('#2f80ed' if (c is self.sel if ac is None else c.name == selected_name) else C.COLORS[type(c).__name__]))
            T.append(t); Cc.append(np.column_stack([rgb * (0.5 + 0.5 * np.abs(n @ C.LIGHT))[:, None], np.ones(len(t))]))
        return (np.vstack(T), np.vstack(Cc)) if T else (np.zeros((0, 3, 3)), np.zeros((0, 4)))

    def set_lims(self, ax, zoom, box=None):
        lo, hi = box if box is not None else self.box
        for f, i in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)): f(lo[i], hi[i])
        ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-3 * (hi - lo).max())), zoom=zoom)

    def show3d(self):
        if self.coll is not None: self.coll.remove(); self.coll = None
        if len(self.tris):
            lo, hi = self.tris.reshape(-1, 3).min(0), self.tris.reshape(-1, 3).max(0); pad = 0.04 * (hi - lo).max()
            if self.box is None or (lo < self.box[0]).any() or (hi > self.box[1]).any() or (hi - lo).max() < 0.3 * (self.box[1] - self.box[0]).max(): self.box = (lo - pad, hi + pad)
            self.coll = Poly3DCollection(self.tris, facecolors=self.rgba, edgecolors=self.rgba, linewidths=0.2); self.ax.add_collection3d(self.coll); self.set_lims(self.ax, self.zoom)
        self.cv3.draw_idle()

    def on_scroll(self, ev):
        if ev.inaxes is not self.ax or self.box is None: return
        self.zoom = float(np.clip(self.zoom * 1.12 ** (ev.step if ev.step else (1 if ev.button == 'up' else -1)), 0.3, 15)); self.set_lims(self.ax, self.zoom); self.cv3.draw_idle()

    def set_view(self, el, az): self.ax.view_init(elev=el, azim=az); self.cv3.draw_idle()

    def fit(self): self.box, self.zoom = None, 1.0; self.show3d()

    def view_png(self, tris, rgba, el, az):
        fig = Figure(figsize=(6.4, 4.8), facecolor=BG); ax = fig.add_subplot(111, projection='3d'); _style3d(ax); fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        if len(tris):
            ax.add_collection3d(Poly3DCollection(tris, facecolors=rgba, edgecolors=rgba, linewidths=0.2)); lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
            self.set_lims(ax, 1.1, (lo - 0.04 * (hi - lo).max(), hi + 0.04 * (hi - lo).max()))
        ax.view_init(elev=el, azim=az); buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=110); return buf.getvalue()

    # ---- airfoils ----
    def af_entries(self):
        e = {}
        for c in self.ac.components:
            if isinstance(c, C.Wing):
                for k, s in enumerate(c.sections): e[f"{c.name} / {'root' if k == 0 else 'sec ' + str(k)} / {s.airfoil}"] = s.airfoil
            if isinstance(c, C.Nacelle): e[f'{c.name} / {c.airfoil}'] = c.airfoil
        return e

    def refresh_airfoils(self):
        old = {self.af_list.item(i).text(): self.af_list.item(i).checkState() for i in range(self.af_list.count())}; self.entries = self.af_entries()
        self.af_list.blockSignals(True); self.af_list.clear()
        for lab in self.entries:
            it = QListWidgetItem(lab); it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(old.get(lab, Qt.Checked)); self.af_list.addItem(it)
        self.af_list.blockSignals(False)
        self.af_menu.clear(); self.af_menu.addAction('Show all', lambda: self.af_all(True)); self.af_menu.addAction('Hide all', lambda: self.af_all(False)); self.af_menu.addSeparator()
        for i in range(self.af_list.count()):
            it = self.af_list.item(i); a = self.af_menu.addAction(it.text()); a.setCheckable(True); a.setChecked(it.checkState() == Qt.Checked)
            a.toggled.connect(lambda on, it=it: it.setCheckState(Qt.Checked if on else Qt.Unchecked))
        self.draw_airfoils()

    def af_all(self, on):
        for a in self.af_menu.actions():
            if a.isCheckable(): a.setChecked(on)

    def draw_airfoils(self):
        ax = self.ax_af; ax.clear(); ax.set_facecolor('#eef1f5')
        for i in range(self.af_list.count()):
            it = self.af_list.item(i)
            if it.checkState() != Qt.Checked: continue
            try: xs, yu, yl = C.af_ul(self.entries[it.text()], 120)
            except Exception: continue
            ax.plot(np.r_[xs[::-1], xs[1:]], np.r_[yu[::-1], yl[1:]], lw=1.4, label=it.text())
        ax.set_aspect('equal', adjustable='datalim'); ax.grid(color='#c5ccd4', lw=0.6); ax.set_xlabel('x/c'); ax.set_ylabel('y/c')
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8, frameon=False)
        self.cv_af.draw_idle()

    # ---- right tabs ----
    def fill_aircraft_tab(self):
        if self.inputs_panel is not None:self.inputs_panel.setParent(self)
        old = self.t0.layout()
        if old is not None:
            while old.count(): w = old.takeAt(0).widget(); w and w.deleteLater()
            QWidget().setLayout(old)
        lay = QVBoxLayout(self.t0)
        if self.inputs_panel is not None:
            scroll = QScrollArea(); scroll.setWidgetResizable(True); lay.addWidget(scroll)
            body = QWidget(); scroll.setWidget(body); lay = QVBoxLayout(body)
        lay.addWidget(FormBox(self.ac, [('name', 'Aircraft name', 's'), ('n_af', 'Airfoil points / surface (export, calc)', 'i'), ('n_phi', 'Circumferential points (export, calc)', 'i'), ('view_n_af', 'Airfoil points in 3D view', 'i'), ('view_n_phi', 'Circumferential points in 3D view', 'i'), ('stl_scale', 'STL scale (1000: m -> mm)', 'f'), ('initial_density_kg_m3','Initial mass: effective density [kg/m³] (optional)','optional_density')], self.changed))
        g = QGroupBox('Add component'); gl = QGridLayout(g)
        for k, name in enumerate(C.MAKERS):
            b = QPushButton(name); b.clicked.connect(lambda _=False, n=name: self.add(C.MAKERS[n](self.uniq(n)))); gl.addWidget(b, k // 3, k % 3)
        if self.inputs_panel is not None:lay.addWidget(self.inputs_panel)
        lay.addWidget(g)
        self.out = QPlainTextEdit(self); self.out.setReadOnly(True)
        if self.inputs_panel is None:
            self.out.setPlainText('Press Calculate to see geometric properties.'); lay.addWidget(self.out, 1)
        else:self.out.hide(); lay.addStretch(1)

    def open_editor(self, c):
        if id(c) not in self.tabs:
            w = QWidget(); lay = QVBoxLayout(w); lay.addWidget(FormBox(c, C.BASE + C.EXTRA[type(c).__name__], self.changed))
            if isinstance(c, C.Wing):
                if hasattr(self,'controls'):self.controls(c,lay)
                g = QGroupBox('Sections (projected station y from root; sweep along the Sweep @%c line)'); gl = QVBoxLayout(g)
                gl.addWidget(RowTable(c.sections, C.WCOLS, C.wing_new, self.changed, 2, ('station_y_m', 'sweep', 'sweep_loc', 'dihedral'), None, [('Airfoil file...', self.browse_af)])); lay.addWidget(g)
            if isinstance(c, C.Fuselage):
                g = QGroupBox('Cross-sections: circle (Xc/Yc/Zc/R) or points (Y vector, Z vector)'); gl = QVBoxLayout(g)
                gl.addWidget(RowTable(c.stations, C.FCOLS, C.fus_new, self.changed, 2, (), lambda s: s.x, [('Import CSV', self.fus_csv_in), ('Export CSV', self.fus_csv_out)])); lay.addWidget(g)
            lay.addStretch(1); d = QPushButton('Delete component'); d.clicked.connect(lambda: self.delete(c)); lay.addWidget(d, 0, Qt.AlignRight)
            self.tabs[id(c)] = (c, w); self.right.addTab(w, c.name)
        self.right.setCurrentWidget(self.tabs[id(c)][1])

    def close_tab(self, i=None):
        i = self.right.currentIndex() if i is None else i
        if i <= 0: return
        w = self.right.widget(i); self.tabs = {k: v for k, v in self.tabs.items() if v[1] is not w}; self.right.removeTab(i); w.deleteLater()

    def browse_af(self, t):
        i = t.cur(); p, _ = QFileDialog.getOpenFileName(self, 'Airfoil file', '', 'Airfoil (*.dat *.csv *.txt);;All (*.*)')
        if i >= 0 and p: t.rows[i].airfoil = p; t.fill(i); t.cb()

    def fus_csv_in(self, t):
        p, _ = QFileDialog.getOpenFileName(self, 'Stations CSV', '', 'CSV (*.csv *.txt);;All (*.*)')
        if p: self.guard(lambda: (t.rows.__setitem__(slice(None), C.stations_from_csv(p)), t.fill(0), t.cb()))

    def fus_csv_out(self, t):
        p, _ = QFileDialog.getSaveFileName(self, 'Export stations', 'fuselage.csv', 'CSV (*.csv)')
        if p: Path(p).write_text('x,y,z\n' + '\n'.join(f'{s.x:g},{y:.6g},{z:.6g}' for s in sorted(t.rows, key=lambda s: s.x) for y, z in s.ring(24)))

    # ---- add / delete / file ----
    def add(self, c): self.ac.components.append(c); self.sel = c; self.open_editor(c); self.job.start()   # selecting a component does not edit the aircraft or stale its exports

    def duplicate(self, c): d = copy.deepcopy(c); d.name += ' copy'; self.add(d)

    def delete(self, c):
        self.ac.components[:] = [q for q in self.ac.components if q is not c]
        if id(c) in self.tabs: self.close_tab(self.right.indexOf(self.tabs[id(c)][1]))
        self.sel = None; self.changed()

    def load(self, ac):
        if hasattr(self,'on_edit'):self.on_edit()
        self.mark_outputs_stale()
        self.ac, self.sel, self.box, self.zoom = ac, None, None, 1.0
        for k in list(self.tabs): self.close_tab(self.right.indexOf(self.tabs[k][1]))
        self.tabs = {}; self.fill_aircraft_tab(); self.render()

    def new(self): self.load(C.Aircraft())

    def load_preset(self):
        if self.ac.components and QMessageBox.question(self, 'Load preset example', 'The window holds an aircraft (from a file or a wire). Replace it with the preset example?') != QMessageBox.StandardButton.Yes: return
        self.guard(lambda: self.load(C.example()))   # the demo aircraft is shown only when the user asks for it

    def open(self, path=None):
        p = path or QFileDialog.getOpenFileName(self, 'Open aircraft JSON', '', 'JSON (*.json)')[0]
        if p: self.guard(lambda: self.load(C.Aircraft.from_json(p)))

    def save(self, path=None):
        p = path or QFileDialog.getSaveFileName(self, 'Save aircraft JSON', f'{self.ac.name}.json', 'JSON (*.json)')[0]
        if p: self.guard(lambda: self.ac.to_json(p))

    def render(self):
        self.statusBar().showMessage(self._calc_status); self.refresh_tree()
        for c, w in self.tabs.values(): self.right.setTabText(self.right.indexOf(w), c.name)
        self.update_mesh(); self.show3d(); self.refresh_airfoils()

    # ---- calculation, report, images, exports ----
    def _need_geometry(self):
        if not self.ac.components:
            self.out.setPlainText('Nothing to calculate: the aircraft has no components. Add a component, open a JSON file, or use File > Load preset example.'); self.statusBar().showMessage('No geometry to calculate'); return True
        return False

    def _progress(self, message):
        from datetime import datetime
        self.progress_log.appendPlainText(datetime.now().strftime('%H:%M:%S') + '  ' + message)
        self._calc_status = message; self.statusBar().showMessage(message)

    def calc(self):
        if self._calculation is not None: return
        self.progress_dock.show(); self.progress_log.clear()
        if self._need_geometry():
            self._progress('Not started: the aircraft has no components.'); return
        self.job.stop()
        self.centralWidget().setEnabled(False); self.main_toolbar.setEnabled(False); self.menuBar().setEnabled(False)
        self._calculation = self.publish_outputs(copy.deepcopy(self.ac), self.sel.name if self.sel is not None else None)
        self._progress('Calculate started. Preparing aircraft outputs...')
        QTimer.singleShot(0, self._calculate_step)

    def _calculate_step(self):
        try:
            self._progress(next(self._calculation))
        except StopIteration as done:
            short_report, report, images, folder, outputs, warnings = done.value
            try:
                self.out.setPlainText(short_report); self.rep.setPlainText(report)
                self.show_images(images, activate=False)
                if self.center.currentWidget() not in (self.rep, self.img_area):
                    self.center.setCurrentWidget(self.rep)
                self._progress(('Completed with warnings' if warnings else 'Completed') + '. Written to ' + str(folder) + ': ' + ', '.join(outputs))
            except Exception as error:
                self._progress('Outputs were saved to ' + str(folder) + ', but the Results view could not be loaded: ' + str(error))
            print('[workbench] Aircraft Studio Calculate wrote', ', '.join(outputs), 'to', folder, flush=True)
        except Exception as error:
            self._progress('Calculate failed: ' + str(error)); self._progress('The previous results were not deleted.')
        else:
            QTimer.singleShot(0, self._calculate_step); return
        self._calculation = None
        self.centralWidget().setEnabled(True); self.main_toolbar.setEnabled(True); self.menuBar().setEnabled(True)

    def closeEvent(self, event):
        if self._calculation is not None:
            self.statusBar().showMessage('Calculate is running. Wait for it to finish before closing.'); event.ignore(); return
        super().closeEvent(event)

    def publish_outputs(self, ac, selected_name=None):
        """Yield real milestones before costly work. Publish only a complete result set."""
        import html, hashlib, time
        def safe_name(name):
            if (not name.strip() or name != name.rstrip(' .') or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in name)
                    or name in ('.', '..') or PureWindowsPath(name).is_reserved()):
                raise ValueError('Unsafe export name: ' + repr(name) + '. Rename the aircraft or component and try again.')
        for name in [ac.name, *(c.name for c in ac.components)]:
            safe_name(name)
        mesh_names = [ac.name.casefold(), *(c.name.casefold() for c in ac.components)]
        if len(set(mesh_names)) != len(mesh_names):
            raise ValueError('The aircraft and all components need distinct names so their STL files cannot overwrite each other.')
        final = Path.cwd() / (ac.name + '_Results'); old_prev = final.with_name(final.name + '.previous')
        if final.exists() and (final.is_symlink() or not final.is_dir() or not (final / 'calc_stamp.json').is_file()):
            raise ValueError('Refusing to replace a folder that is not a previous Aircraft Studio Calculate: ' + str(final))
        out = []; warnings = []; images = {}
        with tempfile.TemporaryDirectory(dir=final.parent, prefix='cad-calculate-', suffix='.staging') as temporary:
            d = Path(temporary) / 'outputs'; d.mkdir()
            yield 'Generating reports...'
            rep = C.report(ac); short = C.report(ac, tables=False)
            (d / (ac.name + '_report.txt')).write_text(rep, encoding='utf-8'); out.append('report')
            yield 'Writing aircraft geometry JSON...'
            geo = d / (ac.name + '.json'); ac.to_json(str(geo)); out.append('JSON')
            _ref = C.reference_payload(ac)
            if _ref:   # downstream consumers read the exact CAD reference numbers from the geometry instead of recomputing their own
                _doc = json.loads(geo.read_text(encoding='utf-8'))
                _doc['reference'] = _ref
                geo.write_text(json.dumps(_doc, indent=1), encoding='utf-8')
            visible = [];all_meshes=[]
            for i, component in enumerate(ac.components, 1):
                yield f'Meshing component {i}/{len(ac.components)}: {component.name}...'
                meshes = component.meshes(ac);all_meshes.append(meshes)
                if meshes: C.write_stl(str(d / (component.name + '.stl')), meshes, ac.stl_scale)
                if component.visible: visible.extend(meshes)
            if ac.initial_density_kg_m3 is not None:
                yield 'Estimating initial mass and inertia from the entered density...'
                estimate=C.initial_mass_estimate(ac,ac.initial_density_kg_m3,all_meshes)
                if estimate:
                    _doc=json.loads(geo.read_text(encoding='utf-8'));_doc['initial_mass_estimate']=estimate
                    geo.write_text(json.dumps(_doc,indent=1),encoding='utf-8')
                    msg='\n\nInitial mass estimate: %.6g kg, at density %.6g kg/m³.\n%s'%(estimate['mass_kg'],estimate['density_kg_m3'],estimate['source'])
                    short+=msg;rep+=msg;(d/(ac.name+'_report.txt')).write_text(rep,encoding='utf-8')
                else:warnings.append('Initial mass estimate omitted: use closed, finite positive-volume component meshes.')
            if visible:
                yield 'Writing whole-aircraft STL...'
                C.write_stl(str(d / (ac.name + '.stl')), visible, ac.stl_scale); out.append('STL')
            yield 'Preparing view meshes...'
            written_views = []
            try:
                # Identical plotting path to Generate Images, using only the Calculate snapshot.
                tris, rgba = self.build_tris(SimpleNamespace(n_af=ac.n_af, n_phi=ac.n_phi), ac=ac, selected_name=selected_name, strict=True)
                for name, (elev, azim) in C.VIEWS.items():
                    yield f'Rendering {name} view...'
                    png = self.view_png(tris, rgba, elev, azim)
                    (d / f'{ac.name}_{name}.png').write_bytes(png); images[name] = png
                    written_views.append(name)
            except Exception as error:
                warnings.append(str(error)); yield 'Warning: some view images were not written: ' + str(error)
            if written_views: out.append('images' if not warnings else 'partial images')
            yield 'Writing HTML report and verifying output checksums...'
            imgs = ''.join(f'<h3>{html.escape(k)}</h3><img src="{html.escape(ac.name)}_{html.escape(k)}.png" style="max-width:640px">' for k in written_views)
            (d / f'{ac.name}_report.html').write_text(f'<!doctype html><meta charset="utf-8"><title>{html.escape(ac.name)}</title><h1>{html.escape(ac.name)}</h1><pre>{html.escape(rep)}</pre>{imgs}', encoding='utf-8'); out.append('HTML report')
            checksums = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in d.iterdir() if f.is_file()}
            (d / 'calc_stamp.json').write_text(json.dumps({'model_sha256': checksums[geo.name], 'instance': os.environ.get('WB_INSTANCE', ''), 'files': checksums, 'time': time.time()}), encoding='utf-8')
            yield 'Publishing the verified result set...'
            # Keep rollback material outside temporary staging so cleanup cannot erase it.
            backup = final.with_name(final.name + '.' + str(time.time_ns()) + '.previous'); moved = False
            if final.exists(): final.rename(backup); moved = True
            try: d.rename(final)
            except OSError as error:
                if moved:
                    try: backup.rename(final)
                    except OSError as rollback:
                        raise RuntimeError('Could not restore the previous results to their normal folder; they remain at ' + str(backup)) from rollback
                raise error
            if moved:
                try:
                    if old_prev.is_dir() and not old_prev.is_symlink():
                        try:
                            stamp = json.loads((old_prev / 'calc_stamp.json').read_text(encoding='utf-8'))
                            entries = [f for f in old_prev.iterdir() if f.name not in ('calc_stamp.json', 'STALE.txt')]
                            if all(f.is_file() and not f.is_symlink() for f in entries) and {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in entries} == stamp['files']:
                                shutil.rmtree(old_prev)
                        except (OSError, ValueError, KeyError): pass
                    backup.rename(old_prev)
                except OSError as error:
                    warnings.append(str(error)); yield 'Warning: previous results were kept at ' + str(backup)
        return short, rep, images, final, out, warnings

    def gen_report(self):
        if self._need_geometry(): return
        self.guard(lambda: (self.rep.setPlainText(C.report(self.ac)), self.center.setCurrentWidget(self.rep)))

    def images(self, res=None):
        tris, rgba = self.build_tris(res or SimpleNamespace(n_af=self.ac.n_af, n_phi=self.ac.n_phi)); return {k: self.view_png(tris, rgba, *v) for k, v in C.VIEWS.items()}

    def _fill_plot_grid(self, grid, cache):
        while grid.count():
            widget = grid.takeAt(0).widget()
            if widget is not None: widget.deleteLater()
        if not cache: grid.addWidget(QLabel('No view images were generated. Check the Calculate log.'), 0, 0)
        for n, (name, data) in enumerate(cache.items()):
            label = _ViewImage(data)
            grid.addWidget(QLabel(name), 2 * (n // 2), n % 2); grid.addWidget(label, 2 * (n // 2) + 1, n % 2)

    def show_images(self, cache, activate=True):
        """Show a {name: png bytes} set in the Images tab (also used to restore a session's images)."""
        self.images_cache = dict(cache); self._fill_plot_grid(self.img_grid, cache)
        if activate: self.center.setCurrentWidget(self.img_area)

    def gen_images(self):
        if self._need_geometry(): return
        self.guard(lambda: self.show_images(self.images(SimpleNamespace(n_af=self.ac.view_n_af, n_phi=self.ac.view_n_phi))))

    def exp_report(self):
        if self._need_geometry(): return
        p, _ = QFileDialog.getSaveFileName(self, 'Export report', f'{self.ac.name}.txt', 'Text (*.txt);;Markdown (*.md)')
        if p: self.guard(lambda: Path(p).write_text(C.report(self.ac)))

    def exp_images(self):
        if self._need_geometry(): return
        d = QFileDialog.getExistingDirectory(self, 'Image folder')
        if d: self.guard(lambda: [Path(d, f'{self.ac.name}_{k}.png').write_bytes(b) for k, b in self.images().items()])

    def stl_all(self):
        if self._need_geometry(): return
        p, _ = QFileDialog.getSaveFileName(self, 'STL', f'{self.ac.name}.stl', 'STL (*.stl)')
        if p: self.guard(lambda: C.write_stl(p, [m for c in self.ac.components if c.visible for m in c.meshes(self.ac)], self.ac.stl_scale))

    def stl_each(self):
        d = QFileDialog.getExistingDirectory(self, 'STL folder')
        if d: self.guard(lambda: [C.write_stl(os.path.join(d, f'{c.name}.stl'), c.meshes(self.ac), self.ac.stl_scale) for c in self.ac.components])

    def stl_sel(self):
        if self.sel is None: QMessageBox.information(self, 'STL', 'Select a component in the tree first.'); return
        p, _ = QFileDialog.getSaveFileName(self, 'STL', f'{self.sel.name}.stl', 'STL (*.stl)')
        if p: self.guard(lambda: C.write_stl(p, self.sel.meshes(self.ac), self.ac.stl_scale))


