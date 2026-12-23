# SPDX-License-Identifier: GPL-3.0-only
"""TAIR aircraft design demo. Launch this file to open the six integrated modules."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, fields, is_dataclass, MISSING
from pathlib import Path
from typing import Any
import hashlib, html, json, math, os, re, shutil, tempfile
def _read_sections(host):
    secs={};name=None;buf=[]
    for line in Path(host).read_text(encoding='utf-8').split('\n'):
        if line.startswith('#@@SECTION ') or line.startswith('#@@DATA '):
            name=line.split(' ',1)[1].strip();kind='DATA' if line.startswith('#@@DATA') else 'SECTION';buf=[]
        elif line.startswith('#@@END'):
            if name is not None:secs[(kind,name)]='\n'.join(buf)+'\n'
            name=None
        elif name is not None:
            buf.append(line[3:] if line.startswith('#| ') else ('' if line.startswith('#|') else line))
    return secs
# Report records: values are display data, never calculation instructions.
@dataclass
class ReportAlert:
    message: str
    level: str = 'info'
@dataclass
class ReportAsset:
    path: str
    caption: str = ''
    required: bool = False
    title: str = ''
    height: str = ''
    delimiter: str = ','
    max_height: str = ''
@dataclass
class ReportTable:
    headers: list[str]
    rows: list[list[Any]]
    caption: str = ''
    numeric_cols: list[int] | None = None
    status_col: int | None = None
    auto_numeric: bool = True
@dataclass
class ReportContent:
    paragraphs: list[str] = field(default_factory=list)
    subheadings: list[str] = field(default_factory=list)
    alerts: list[ReportAlert] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    tables: list[ReportTable] = field(default_factory=list)
    csv_tables: list[ReportAsset] = field(default_factory=list)
    text_files: list[ReportAsset] = field(default_factory=list)
    images: list[ReportAsset] = field(default_factory=list)
    galleries: list[dict] = field(default_factory=list)
    carousels: list[dict] = field(default_factory=list)
    videos: list[ReportAsset] = field(default_factory=list)
    stl: list[ReportAsset] = field(default_factory=list)
    iframes: list[ReportAsset] = field(default_factory=list)
    code_blocks: list[str] = field(default_factory=list)
@dataclass
class ReportCard(ReportContent):
    title: str = ''
    subtitle: str = ''
@dataclass
class ReportSection(ReportContent):
    title: str = ''
    cards: list[ReportCard] = field(default_factory=list)
@dataclass
class ReportPayload:
    title: str
    subtitle: str = ''
    header_meta: dict[str, Any] = field(default_factory=dict)
    alerts: list[ReportAlert] = field(default_factory=list)
    sections: list[ReportSection] = field(default_factory=list)
    cards: list[ReportCard] = field(default_factory=list)
    footer: str = ''
    toc: bool = True
def _plain(value, nonfinite_text=True):
    if isinstance(value,np.generic):return _plain(value.item(),nonfinite_text)
    if is_dataclass(value) and not isinstance(value, type): return {f.name: _plain(getattr(value, f.name), nonfinite_text) for f in fields(value)}
    if isinstance(value, dict): return {str(k): _plain(v, nonfinite_text) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [_plain(v, nonfinite_text) for v in value]
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not math.isfinite(value) and nonfinite_text: return str(value)
    if value is None or isinstance(value, (str, int, float, bool)): return value
    raise TypeError(f'Unsupported report value: {type(value).__name__}; convert it in the module report_payload.')
def _json_text(value): return json.dumps(_plain(value), ensure_ascii=False, indent=2, allow_nan=False)
def _atomic_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); fd, tmp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream: stream.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return str(path.resolve())
def dataclass_inputs(cls):
    if not is_dataclass(cls): raise TypeError('A dataclass type is required.')
    rows = []
    for f in fields(cls):
        default = f.default if f.default is not MISSING else ('factory' if f.default_factory is not MISSING else 'required')
        rows.append({'local_name': f.name, 'type': str(f.type), 'default': _plain(default), **dict(f.metadata)})
    return rows
def default_inputs(core):
    cls = getattr(core, 'Inputs', None)
    if cls is not None and is_dataclass(cls): return _plain(cls())
    return {row['local_name']: copy.deepcopy(row['default']) for row in core.INPUTS if 'default' in row and row['default'] != 'required'}

import numpy as np, sys, copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.modules['TAIR']=sys.modules[__name__]
wp=sys.modules[__name__]
"""Shared Aircraft Studio wing stations and exact piecewise-linear planform measures.

New section rows contain station_y_m, projected in the component's local span
axis from its root. Legacy CAD rows contain inclined incoming widths in span;
row 0 never had a physical width in Aircraft Studio.
"""

def station_rows(sections, legacy_projected=False):
    if len(sections) < 2:
        raise ValueError('A wing needs at least a root and tip station.')
    rows = [dict(row) for row in sections]
    modern = any('station_y_m' in row for row in rows)
    y = 0.0
    for i, row in enumerate(rows):
        if modern:
            if 'station_y_m' not in row or 'span' in row:
                raise ValueError('Use projected stations in every row, without legacy panel spans.')
            next_y = float(row['station_y_m'])
        else:
            if i == 0:
                row.pop('span', None)
                next_y = 0.0
            else:
                width = float(row.pop('span'))
                angle = math.radians(float(row.get('dihedral', 0.0)))
                next_y = y + width * (1.0 if legacy_projected else math.cos(angle))
        chord = float(row['chord'])
        if not math.isfinite(chord) or chord <= 0:
            raise ValueError('Wing station chords must be finite and positive.')
        if not math.isfinite(next_y) or (next_y != 0.0 if i == 0 else next_y <= y):
            raise ValueError('Wing stations must start at 0 m and strictly increase outward.')
        if i and any(not abs(float(row.get(k, 0.0))) < 90 for k in ('sweep', 'dihedral')):
            raise ValueError('Wing panel sweep and dihedral must be finite and between -90 and 90 degrees.')
        if i and not math.isfinite(float(row.get('sweep_loc', 25.0))):
            raise ValueError('Wing panel sweep location must be finite.')
        row['station_y_m'] = y = next_y
    return rows


def geometry(sections, legacy_projected=False):
    rows = station_rows(sections, legacy_projected)
    pts = [(0., 0., 0.)]
    for a, b in zip(rows, rows[1:]):
        x, y, z = pts[-1]; yy = b['station_y_m']; dy = yy - y
        x += dy * math.tan(math.radians(float(b.get('sweep', 0.0)))) + float(b.get('sweep_loc', 25.0)) / 100 * (float(a['chord']) - float(b['chord']))
        z += dy * math.tan(math.radians(float(b.get('dihedral', 0.0))))
        pts.append((x, yy, z))
    return rows, pts


def integrals(y, chord, coords=None):
    """Return integral(c), integral(c²), and optional integral(c*coordinate).

    Both c and coordinate vary linearly between stations. An optional coordinate
    can be y, x_LE or z for area-weighted location calculations.
    """
    area, c2, moment = [], [], []
    for i in range(len(y)-1):
        h, a, b = y[i+1]-y[i], chord[i], chord[i+1]
        area.append(h * (a+b)/2)
        c2.append(h * (a*a+a*b+b*b)/3)
        if coords is not None:
            u,v = coords[i],coords[i+1]
            moment.append(h * (2*a*u+a*v+b*u+2*b*v)/6)
    return math.fsum(area), math.fsum(c2), math.fsum(moment)


def scale_sections(sections, span_factor, chord_factor=1.0):
    """Preserve the source format when scaling a geometry copy."""
    if not all(math.isfinite(f) and f > 0 for f in (span_factor, chord_factor)):
        raise ValueError('Wing scale factors must be finite and positive.')
    for i, row in enumerate(sections):
        key = 'station_y_m' if 'station_y_m' in row else 'span'
        if i or key == 'station_y_m':
            row[key] = float(row[key]) * span_factor
        if chord_factor != 1.0:
            row['chord'] = float(row['chord']) * chord_factor

# Shared values read by Sizing, Aerodynamics, Performance and Stability.
_SHARED_CONSTANTS = {
    'g0': 9.80665,  # Standard gravity g0 [m/s^2]
    'T0': 288.15,  # ISA sea-level temperature T0 [K]
    'p0': 101325.0,  # ISA sea-level pressure p0 [Pa]
    'rho0': 1.225,  # ISA sea-level density rho0 [kg/m^3]
    'lapse': 0.0065,  # ISA tropospheric lapse rate L [K/m]
    'h_tropopause': 11000.0,  # Tropopause altitude [m]
    'air_density': 1.225,  # Air density rho [kg/m^3]
    'gamma_a': 1.4,  # Ratio of specific heats of air gamma_a [-]
    'R_air': 287.05,  # Specific gas constant of dry air R [J/kg/K]
    'T_tropopause': 216.65,  # Tropopause temperature [K]
    'rho_tropopause': 0.363918,  # Tropopause density [kg/m^3]
}


def load():
    return _SHARED_CONSTANTS.copy()


import matplotlib
matplotlib.use('Agg')
from Modules import cad_modeler as cad, sizing, aero_vlm as aero, aircraft_performance as perf, stability, wing_builder as wing
modules=[sizing,cad,aero,perf,stability,wing]
names=['Sizing','CAD','Aerodynamics','Performance','Stability','Wing Builder']
def aircraft(g):
 d=copy.deepcopy(g)
 d.pop('reference',None)
 d.pop('initial_mass_estimate',None)
 return cad.Aircraft(components=[cad.TYPES[c.pop('type')](**c) for c in d.pop('components')],**d)
def sized(g,s):
 ac=aircraft(g)
 w=cad.main_wing(ac)
 span,area,_=cad.planform_numbers(w)
 rows=asdict(w)['sections']
 factor=math.sqrt(s['wing_area_m2']/area)
 wp.scale_sections(rows,factor,s['wing_area_m2']/area/factor)
 w.sections=[cad.WingSection(**r) for r in rows]
 return cad.ac_geometry_dict(ac)
def cases(results):
 a=results.get('2',{}).get('outputs',{})
 return [v['aircraft'] for v in a.get('cases',[]) if v['status']=='completed'] or ([a['aircraft']] if a.get('aircraft') else [])
def points(results):
 return [(n,q) for n,a in enumerate(cases(results)) for q in a['points']]
def upgrade(p):
 i=p['inputs']
 i[0].setdefault('constraints',sizing.SWITCHES.copy())
 i[0].setdefault('estimate_breakdown',True)
 i[1].setdefault('mass_properties',dict(override_cg=False,x_cg_m='',z_cg_m='',override_inertia=False,Ix_kgm2='',Iy_kgm2='',Iz_kgm2=''))
 for v in i[1]['control_surfaces']:v.setdefault('role',v['name'].lower())
 i[2].setdefault('aero_speed','')
 a=i[2]['settings']
 if 'cp_eta' not in a:
    half=p['results'].get('1',{}).get('outputs',{}).get('wing_span_m',2)/2
    a['cp_eta']=[abs(y)/half for y in a.pop('cp_spanwise_y_m',[])]
 p.setdefault('overrides',{})
 return p
def apply_values(p,j,x):
 for key,value in p.get('overrides',{}).get(str(j),{}).items():
    group,field=key.split('.')
    target=x['cases'][0] if group=='performance' else x[group]
    target[field]=value
 return x
def resolve(j,p,root,display=False):
 r=p['results']
 x=copy.deepcopy(p['inputs'][j])
 if j==0:
    if not x['engine_type']:raise ValueError('Select an engine type in Sizing.')
    for key,spec in sizing.PARAM_SPECS.items():
        if not sizing.used(key,x):x['design'][key]=0 if key in sizing.MASS_INPUTS else spec[2]
    return x
 s=r['0']['outputs']['cases'][0]
 d=r['0']['inputs']['design']
 if j==1:
    if not x['model']['components']:raise ValueError('Add aircraft geometry in the CAD editor first.')
    x.pop('match_sizing')
    x.pop('mass_properties',None)
    if p['inputs'][1]['match_sizing']:x['model']=sized(x['model'],s)
    path=root/'aircraft.json'
    _atomic_text(path,_json_text(x.pop('model')))
    x['settings']['aircraft_file']=str(path)
    return x
 c=r['1']['outputs']
 g=copy.deepcopy(c['geometry'])
 w=dict(asdict(cad.main_wing(aircraft(g))),type='Wing')
 if j==2:
    x['geometry']=g
    a=x['settings']
    speed=x.pop('aero_speed','')
    if speed in ('',None):speed=d['v_cruise']
    if not wing._finite(speed) or speed<=0:raise ValueError('Aero cruise speed [m/s]: enter a positive number.')
    eta=a.pop('cp_eta',[])
    if not isinstance(eta,list) or any(not wing._finite(v) or not 0<=v<=1 for v in eta):raise ValueError('Pressure stations [0–1 semispan]: enter a list of numbers between 0 and 1.')
    a['cp_spanwise_y_m']=[v*c['wing_span_m']/2 for v in eta]
    a.update(x_cg_m=c.get('x_cg_m',c['geometric_cg_x_m']),z_cg_m=c.get('z_cg_m',c['geometric_cg_z_m']),total_mass=s['mtow_kg'],_elevator_area_m2=c['elevator_area_m2'],velocity_mps=speed,altitude_m=d['h_cruise'])
    a['control_surfaces']={v['name']:dict(**v,enable=not v['leading_edge'],hinge=1-v['chord_fraction'],deflection_deg=x['deflections'].get(v['name'],0)) for v in c['control_surfaces']}
    if not a['enable_beta']:a['cp_beta_deg']=0.
    for lane in x['cases']:
        if lane.get('velocity_mps') is None:lane.pop('velocity_mps',None)
    x.pop('deflections')
    return x
 if j==5:
    x=wing.active_inputs(x)
    x.update(wing_geometry=g,sizing_targets=dict(area_m2=s['wing_area_m2'],reference_geometry=dict(area_m2=c['wing_area_m2'])))
    y=w['sections'][-1]['station_y_m']*1000
    x['bands']=[[y*f['eta_in'],y*f['eta_out'],1-f['chord_fraction']] for f in c['control_surfaces'] if f['component']==w['name'] and not f['leading_edge']]
    if x['bands']:
        start,end,h=x['bands'][0]
        fl=x['flaps']
        fl.update(flap_start_y=start,flap_end_y=end,flap_hinge_x_percent=100*h)
        if fl['enable_flaps'] and fl['flap_clearance_gap'] in ('',None):
            fl['flap_clearance_gap']=wing.DEFAULTS['flaps']['flap_clearance_gap']
    x=wing._wing_effective(x)
    apply_values(p,j,x)
    changes=p['overrides'].get('5',{})
    if any(k.startswith('planform.') for k in changes):
        pf=x['planform']
        for key in ('span_mm','root_chord_mm','tip_chord_mm','twist_deg_tip'):
            if not wing._finite(pf[key]) or (key!='twist_deg_tip' and pf[key]<=0):
                if display:return x
                raise ValueError(f'planform.{key}: enter a '+('finite' if key=='twist_deg_tip' else 'positive')+' number.')

        main=wing.view(g)[0]
        for station in main['sections']:
            eta=station['station_y_m']*1000/y
            station['station_y_m']=eta*pf['span_mm']/1000
            station['chord']+=((pf['root_chord_mm']-w['sections'][0]['chord']*1000)*(1-eta)+(pf['tip_chord_mm']-w['sections'][-1]['chord']*1000)*eta)/1000
            station['twist']+=eta*(pf['twist_deg_tip']-w['sections'][-1]['twist'])
        g.pop('reference',None)
        x['wing_geometry']={'components':[main]}
        for band in x['bands']:
            band[0]*=pf['span_mm']/y
            band[1]*=pf['span_mm']/y
    if x['bands'] and x['flaps']['enable_flaps'] and any(k.startswith('flaps.') for k in changes):
        fl=x['flaps']
        for key in ('flap_start_y','flap_end_y','flap_hinge_x_percent'):
            if not wing._finite(fl[key]):
                if display:return x
                raise ValueError(f'flaps.{key}: enter a finite number.')

        x['bands'][0]=[fl['flap_start_y'],fl['flap_end_y'],1-fl['flap_hinge_x_percent']/100]
    return x
 n,q=points(r)[p.get('performance_index',0) if j==3 else p['index']]
 a=cases(r)[n]
 fit=a['induced_drag_fit']
 if j==3:
    for row in x['cases']:
        manual={k:row.get(k,'') for k in mass_performance}
        row.update(ac_name=g['name'],engine_type={'piston':'propeller','jet':'turbojet'}.get(s['engine_type'],s['engine_type']),W_TO=s['mtow_n'],OEW=(s['empty_mass_kg'] or 0)*load()['g0'],PLmax=d['payload_kg']*9.80665,FUELmax=(s['fuel_mass_kg'] or 0)*9.80665,S=a['S_ref_m2'],CD0=fit['CD0'],K_induced=fit['K_induced'],CLmax_clean=d['cl_max_clean'],CLmax_TO=d['cl_max_to'],CLmax_LD=d['cl_max_ldg'],T0_SL=s['thrust_sl_n'],P0_SL=s['power_sl_w'] or 0,eta_p=d['eta_prop'],cp_SI=d['sfc_value']/3600000,ct=d['sfc_value']*.03530394,battery_mass=s['battery_mass_kg'],specific_energy_Whkg=d['battery_wh_per_kg'],DoD_usable=d['battery_dod'],mu_ground=d['mu_ground'],h_cr=p['inputs'][2]['cases'][n].get('altitude_m',d['h_cruise']) if p['inputs'][2]['cases'] else d['h_cruise'],V_cr_ms=q['speed'])
        if s['empty_mass_kg'] is None:row.update(manual)
        row['h_obs_ft']=35 if s['mtow_kg']<8618 else 50
        if row.get('phi_rep_deg') in ('',None) and d['load_factor_turn']>=1:row['phi_rep_deg']=math.degrees(math.acos(1/d['load_factor_turn']))
    return apply_values(p,j,x)
 slopes=q['derivatives']
 x['flight_condition'].update(U0_mps=q['speed'],alpha_deg=q['alpha'],rho=q['rho'])
 x['mass_inertia']=c['mass_inertia'].copy()
 mac=a['c_ref_m']
 x['wing_geometry'].update(S_m2=a['S_ref_m2'],b_m=a['b_ref_m'],cbar_m=mac,x_cg_mac=.25+(a['cg_m'][0]-aero.wing_geom(w)[3][0])/mac)
 for group in ('longitudinal_derivatives','lateral_derivatives'):
    for key in x[group]:
        x[group][key]=slopes.get(key.replace('Cy_','CY_').replace('_adot','_alphadot'))
 x['longitudinal_derivatives'].update(CL0=a['CL0'],Cm0=a['cm0'],CD0=fit['CD0'])
 apply_values(p,j,x)
 if not display:
    missing=[k for group in ('longitudinal_derivatives','lateral_derivatives') for k,v in x[group].items() if k not in ('CD_adot','Cy_p') and not stability._finite(v)]
    if missing:raise ValueError('Missing Stability inputs — '+', '.join(missing)+'. Enter values in Stability or assign the matching CAD control roles and recalculate Aero.')
 return x
def calculate(j,p,root,progress):
 folder=root/'results'/modules[j].MODULE_ID
 if folder.exists():shutil.rmtree(folder)
 folder.mkdir(parents=True)
 old=os.environ.get('WB_OUTPUT_DIR')
 os.environ['WB_OUTPUT_DIR']=str(folder)
 try:
    x=resolve(j,p,root)
    result=modules[j].run(x,progress)
    if result['status']!='completed':raise ValueError(str(result.get('errors')))
    if j==1:
        o=result['outputs']
        m=p['results']['0']['outputs']['cases'][0]['mtow_kg']
        rho=m/o['geometric_volume_total_m3']
        o['mass_inertia']={'m_kg':m,**{'I'+a+'_kgm2':rho*o['geometric_inertia_unit_density']['I'+a+a+'_m5'] for a in 'xyz'}}
        o['effective_density_kg_m3']=rho
        prop=p['inputs'][1]['mass_properties']
        for axis in 'xz':
            key=axis+'_cg_m'
            o[key]=prop[key] if prop['override_cg'] else o['geometric_cg_'+axis+'_m']
            if not stability._finite(o[key]):raise ValueError(f'{key}: enter a finite CG position in m.')
        if prop['override_inertia']:
            for axis in 'xyz':
                key='I'+axis+'_kgm2'
                if not stability._finite(prop[key]) or prop[key]<=0:raise ValueError('Enter positive '+key)
                o['mass_inertia'][key]=prop[key]
        o['overrides']=prop
        if any(v['component']==cad.main_wing(aircraft(o['geometry'])).name and not v['leading_edge'] for v in o['control_surfaces']) and 'split_choice' not in p:p['inputs'][5]['flaps']['enable_flaps']=True
        for v,source in zip(o['control_surfaces'],x['control_surfaces']):v['role']=source['role']
    if j==1:p['inputs'][1]['model']=json.loads((root/'aircraft.json').read_text())
    if j==2:
        for lane in result['outputs']['cases']:
            if lane.get('error'):raise ValueError(lane['error'])
        p['index']=p['performance_index']=0
    if j==0:
        c=p['inputs'][1]
        if c['match_sizing'] and c['model']['components']:c['model']=sized(c['model'],result['outputs']['cases'][0])
    p['results'][str(j)]=json.loads(_json_text(result))
    _atomic_text(folder/'result.json',_json_text(result).replace(json.dumps(str(root))[1:-1],'@project'))
 finally:
    if old is None:os.environ.pop('WB_OUTPUT_DIR',None)
    else:os.environ['WB_OUTPUT_DIR']=old

# Project storage
from PySide6 import QtWidgets as W, QtCore as Q, QtGui as G
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
base=Path(__file__).resolve().parent
def invalidate(p,j):
 p['results'].pop(str(j),None)
 for k in (range(j+1,6) if j<2 else (3,4) if j==2 else ()):p["results"].pop(str(k),None)
def performance_plots(result,folder):
 record=result['outputs']
 renamed={}
 for asset in result['files']:
    path=Path(asset['path'])
    match=re.search(r'_(\d{2}_.+\.png)$',path.name)
    if not match:continue
    new=None if match[1]=='07_payload_range.png' else str(path.with_name('performance_'+match[1]))
    renamed[asset['path']]=new
    if new:
        asset.update(path=new,caption=Path(new).name)
 result['files']=[asset for asset in result['files'] if renamed.get(asset['path'],asset['path']) is not None]
 for case in record['cases']:
    case['plot_files']=[renamed.get(path,path) for path in case['plot_files'] if renamed.get(path,path) is not None]
 for path in folder.rglob('*.png'):
    match=re.search(r'_(\d{2}_.+\.png)$',path.name)
    if not match:continue
    name='performance_'+match[1]
    if match[1]=='07_payload_range.png':path.unlink()
    elif path.name!=name:
        target=path.with_name(name)
        if target.exists():path.unlink()
        else:path.rename(target)
def save_project(p,root,dest):
 name=dest.name
 if not re.fullmatch(r'[\w -]+',name):raise ValueError('Use letters, numbers, spaces or hyphens for the project name.')
 dest.mkdir(exist_ok=True,parents=True)
 p['name']=name
 for k in p['results']:
    rel=Path('results')/modules[int(k)].MODULE_ID
    target=dest/(name+'_results')/rel.name
    if (root/rel).exists():
        shutil.copytree(root/rel,target,dirs_exist_ok=True)
        if k=='3':performance_plots(p['results'][k],target)
        _atomic_text(target/(name+'_'+('aero' if k=='2' else rel.name)+'_results.json'),_json_text(p['results'][k]).replace(json.dumps(str(root))[1:-1],'@project'))
        (target/'result.json').unlink(missing_ok=True)
 _atomic_text(dest/(name+'_cad.json'),_json_text(p['inputs'][1]['model']))
 _atomic_text(dest/(name+'.tair'),_json_text(p).replace(json.dumps(str(root))[1:-1],'@project'))
def restore(file,root):
 p=json.loads(file.read_text(encoding='utf-8').replace('@project',json.dumps(str(root))[1:-1]))
 for k in p['results']:
    rel=Path('results')/modules[int(k)].MODULE_ID
    source=file.parent/(file.stem+'_results')/rel.name
    if not source.exists():source=file.parent/rel
    if source.exists():shutil.copytree(source,root/rel,dirs_exist_ok=True)
 if '3' in p['results']:performance_plots(p['results']['3'],root/'results'/perf.MODULE_ID)
 _atomic_text(root/'aircraft.json',_json_text(p['inputs'][1]['model']))
 return upgrade(p)
import subprocess
def worker():
 root=Path(sys.stdin.readline().strip())
 p,order=json.loads((root/'request').read_text(encoding='utf8'))
 def send(n,msg):print('TAIR_EVENT '+json.dumps([j,n,msg]),flush=True)
 try:
    for j in order:
        send(0,names[j])
        invalidate(p,j)
        calculate(j,p,root,send)
        _atomic_text(root/'completed',_json_text(p))
 except Exception as exc:send(-2,str(exc))
class Job(Q.QThread):
 update=Q.Signal(int,int,object)
 def run(self):
    self.error=''
    self.stopped=False
    with tempfile.TemporaryDirectory() as tmp:
        stage=Path(tmp)
        _atomic_text(stage/'request',_json_text([self.p,self.order]))
        proc=subprocess.Popen([sys.executable,'-u','-c','import TAIR; TAIR.worker()'],cwd=base,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8'),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.proc=proc
        try:
            proc.stdin.write(tmp+'\n')
            proc.stdin.close()
            if self.isInterruptionRequested():proc.terminate()
            last=''
            for line in proc.stdout:
                if line.startswith('TAIR_EVENT '):
                    j,n,m=json.loads(line[11:])
                    if n==-2:self.error=names[j]+' • '+m
                    else:self.update.emit(j,n,m)
                else:last=line.strip() or last
            code=proc.wait()
            self.stopped=self.isInterruptionRequested()
            if code and not self.stopped:self.error=last or 'Solver stopped unexpectedly'
            if (stage/'completed').exists() and not self.stopped:
                self.p=json.loads((stage/'completed').read_text(encoding='utf8').replace(json.dumps(tmp)[1:-1],json.dumps(str(self.root))[1:-1]))
                for j in self.order:
                    rel=Path('results')/modules[j].MODULE_ID
                    if not (stage/rel/'result.json').exists():continue
                    if (self.root/rel).exists():shutil.rmtree(self.root/rel)
                    (self.root/'results').mkdir(exist_ok=True)
                    shutil.move(stage/rel,self.root/rel)
                if (stage/'aircraft.json').exists():shutil.copy2(stage/'aircraft.json',self.root)
        finally:self.proc=None
 def stop(self):
    self.requestInterruption()
    proc=getattr(self,'proc',None)
    if proc and proc.poll() is None:proc.terminate()
WORKBENCH_STYLE = 'QWidget{font-size:13px;color:#173550;background:#f8fafc} QTreeWidget,QPlainTextEdit,QComboBox,QLineEdit{background:white;alternate-background-color:#fff9ee;selection-background-color:#ffdc96;selection-color:#102d4b} QPushButton,QTabBar::tab{padding:8px;background:#e6eef4;border:1px solid #d3dfe6;border-radius:4px} QPushButton:hover,QTabBar::tab:selected{background:#ffdf9b} QTreeWidget::item{height:27px} QProgressBar{height:14px;text-align:center} QProgressBar::chunk{background:#edb446}'

ABOUT_TEXT="""
We are part of the Aerial Robotics, Intelligence & Autonomy (ARIA) Research Group at King Fahd University of Petroleum & Minerals (KFUPM), Saudi Arabia. Our team is developing an integrated aircraft design and analysis software platform to support the aerospace community in accelerating aircraft development and advancing related research. By combining physics-based engineering methods, computational analysis, artificial intelligence, and optimization within a unified environment, we aim to simplify complex design processes, reduce computational costs, and make advanced aircraft design tools more accessible to researchers, engineers, and students. Our vision is to empower the aerospace community with efficient, reliable, and innovative tools that seamlessly connect aircraft conceptual design to manufacturing.
"""
Feedback_TEXT="""
We value your feedback!
Your feedback helps us continuously improve our software, and we will respond as soon as possible. If you encounter any bugs, technical issues, or errors, or have suggestions, ideas, or feature requests, please don't hesitate to contact us at 
[mostafa.elsalamony@kfupm.edu.sa]. 
By submitting your feedback, you will also have the opportunity to join our contact list and stay informed about future software updates, new features, upcoming developments, and new products, and newsletter. 
Your feedback shapes our future, and we look forward to hearing from you!

Licence
TAIR is free software under the GNU General Public License, version 3. It comes with no warranty. See the LICENSE file.
TAIR is developed for civil, research and educational purposes.
"""

QUICK = """
<h2>Quick Start</h2>
<h3>Open the example or start a project</h3>
<p>Select <b>Example</b> to open DemoTwin and inspect the saved results in all six modules.
Select <b>New</b> to start a design, or <b>Open</b> to resume a saved .tair or .raad project.
Enter a project name in the top bar before saving.</p>
<h3>Work through the modules</h3>
<ol>
<li><b>Sizing.</b> Choose the engine type, enter the takeoff mass if known, and enable the constraints you want in the matching chart.</li>
<li><b>CAD.</b> Add components in the Aircraft tab. Select a wing or tail in the component tree to edit its stations and control surfaces. Enable <b>Match sizing</b> to scale the main wing to the Sizing area.</li>
<li><b>Aerodynamics.</b> Set the cruise speed and angle-of-attack range. After calculation, choose the configuration and axes under <b>Aero plot</b>. Enable panel loading to inspect loads on the 3D mesh.</li>
<li><b>Performance.</b> Review the inherited inputs, enable the analyses you need, and edit the mission segments if you want a mission estimate.</li>
<li><b>Stability.</b> Pick a calculated speed and angle of attack. Review the inherited mass, inertia and aerodynamic derivatives. Enter any missing derivatives or add the matching control surfaces in CAD and recalculate Aero.</li>
<li><b>Wing Builder.</b> Review the inherited dimensions, enter the number of ribs and select cutouts and spars. Watch the 3D assembly build, then use <b>DXF / STL</b> to export individual ribs or a combined layout.</li>
</ol>
<h3>Calculate, review and save</h3>
<p><b>Calculate</b> runs the current module and any missing prerequisites. <b>Run All</b> starts
with Sizing and runs all six modules. Press <b>STOP</b> to cancel an active calculation.
After changing an input, recalculate the affected modules. Review the <b>Results</b> and
<b>Details</b> tabs for each module.</p>
<p><b>Save</b> stores the project, CAD geometry and generated results in a project-named folder
under <b>Results</b> by default. <b>Save As</b> lets you choose a parent folder.</p>
"""


def quick_start(parent):
    dialog=W.QDialog(parent)
    dialog.setWindowTitle('TAIR  |  Quick Start')
    layout=W.QVBoxLayout(dialog)
    body=W.QTextBrowser()
    body.setHtml(QUICK)
    layout.addWidget(body)
    buttons=W.QDialogButtonBox(W.QDialogButtonBox.Close)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.resize(720,560)
    dialog.exec()


def agreement(parent=None,first=False):
 settings=Q.QSettings('TAIR','Aircraft')
 key='Feedback/'+hashlib.sha256(Feedback_TEXT.encode()).hexdigest()
 if first and settings.value(key,Q.QSettings('RAAD','Aircraft').value(key,False,type=bool),type=bool):return True
 d=W.QDialog(parent)
 d.setWindowTitle('TAIR  |  Feedback')
 d.setStyleSheet(WORKBENCH_STYLE)
 layout=W.QVBoxLayout(d)
 body=W.QTextBrowser()
 body.setPlainText(Feedback_TEXT)
 layout.addWidget(body)
 if first:
    check=W.QCheckBox('I have read this')
    layout.addWidget(check)
 button=W.QPushButton('Continue' if first else 'Close')
 if first:
    button.setEnabled(False)
    check.toggled.connect(button.setEnabled)
 layout.addWidget(button)
 button.clicked.connect(d.accept)
 d.resize(520,340)
 if not d.exec():return False
 if first and check.isChecked():settings.setValue(key,True)
 return True
def empty():
 i=[default_inputs(m) for m in modules]
 i[0]['estimate_breakdown']=False
 i[0]['engine_type']=''
 for k in i[0]['design']:
    if not k.startswith('ws_'):i[0]['design'][k]=''
 i[1].update(model=cad.ac_geometry_dict(cad.Aircraft(name='Untitled')),match_sizing=True)
 i[2]['settings'].pop('control_surfaces',None)
 i[2].update(deflections={},cases=[])
 i[3]['cases'][0]['h_obs_ft']=''
 i[4]['flight_condition']['trim_elevator_deg']=''
 for group,row in i[5].items():
    if isinstance(row,dict):
        for k,v in row.items():
            if isinstance(v,bool):row[k]=False
            elif k!='n_common_points' and not isinstance(v,str):row[k]=''
 i[5]['edges'].update(le_type='none',te_type='none')
 return dict(inputs=i,name='',results={},index=0)
def visible(j,k,x,engine):
 key=k.split('.')[-1]
 if j==0:return sizing.used(key,x)
 if j==1:
    m=x.get('mass_properties',{})
    if key in ('x_cg_m','z_cg_m'):return m.get('override_cg',False)
    if key in ('Ix_kgm2','Iy_kgm2','Iz_kgm2'):return m.get('override_inertia',False)
    return key!='initial_density_kg_m3'
 if j==2:
    a=x['settings']
    if key in ('cases','x_cg_m','z_cg_m','vlm_direct_cl_alpha_max_per_rad'):return False
    if key.startswith('cp_'):return a['enable_cp'] and (key!='cp_beta_deg' or a['enable_beta'])
    if key.startswith('q_'):return a['enable_drag_buildup']
    if key.startswith('alpha_sweep_'):return a['enable_alpha_sweep']
    if key=='alpha_single_deg':return not a['enable_alpha_sweep']
    if key in ('beta_sweep_deg','dsigma_dbeta'):return a['enable_beta']
 if j==3:
    if key in ('settings','V_min','V_max','h_ceilmax','W_TO_limit','W_payload','W_fuel_initial'):return False
    c=x['cases'][0]
    if key=='h_obs_ft':return c['an_takeoff'] or c['an_landing']
    if key in perf._FIELD_ENGINES:return {'piston':'propeller','jet':'turbojet'}.get(engine,engine) in perf._FIELD_ENGINES[key]
    for g,(_,keys) in perf.ANALYSIS_GROUPS.items():
        if key in keys:return c['an_'+g]
 if j==4:return True
 if j==5:
    if key.startswith('enable_'):return True
    if k.startswith('flaps.'):return x['flaps']['enable_flaps']
    if k.startswith('holes.'):return x['holes']['enable_lightening_holes']
    if k.startswith('extras.'):return x['extras']['enable_servo_channel' if 'servo' in key else 'enable_building_tabs']
    if key.startswith('sec_spar_') and not x['spars']['enable_sec_spar']:return False
    if key.endswith('dim2'):return x['spars'][key[:-4]+'type']!='round_hole'
    if k.startswith('edges.') and not key.endswith('_type'):return 'box' not in key and x['edges'][key[:2]+'_type']!='none'
 return True
class Toggle(W.QCheckBox):
 def __init__(self,v):
    super().__init__()
    self.setChecked(v)
    self.setFixedSize(52,25)
    self.setAccessibleName('On or off')
 def hitButton(self,pos):return self.rect().contains(pos)
 def paintEvent(self,event):
    p=G.QPainter(self)
    p.setRenderHint(G.QPainter.Antialiasing)
    p.setPen(Q.Qt.NoPen)
    p.setBrush(G.QColor('#157c69' if self.isChecked() else '#94a3b1'))
    p.drawRoundedRect(3,2,42,21,10,10)
    p.setBrush(G.QColor('white'))
    p.drawEllipse(26 if self.isChecked() else 5,4,17,17)
def report(j,r,tab):
 o=r['outputs']
 e=html.escape
 def fmt(v):
    if isinstance(v,float):return f'{v:.7g}'
    if isinstance(v,bool):return 'Yes' if v else 'No'
    if isinstance(v,list):return ', '.join(map(fmt,v))
    return e(str(v))
 def table(title,cols,rows):
    return '<h3>'+e(title)+'</h3><table width="100%" cellspacing="0" cellpadding="5"><tr bgcolor="#193b59">'+''.join('<th><font color="white">'+e(str(c))+'</font></th>' for c in cols)+'</tr>'+''.join('<tr bgcolor="'+('#edf3f8' if i%2 else '#fff9ec')+'">'+''.join('<td>'+fmt(v)+'</td>' for v in row)+'</tr>' for i,row in enumerate(rows))+'</table>'
 def nested(name,d):
    rows=[]
    more=''
    for key,val in d.items():
        if val is None or val=='' or key in ('geometry_file','aircraft_file','geometry','model','sizing_targets','_elevator_area_m2'):continue
        if isinstance(val,dict):more+=nested(key,val)
        elif isinstance(val,list) and val and isinstance(val[0],dict):
            for i,v in enumerate(val):more+=nested(f'{key} {i+1}',v)
        elif not isinstance(val,list) or val:rows.append([key.replace('_',' '),val])
    return (table(name.replace('_',' ').title(),['Parameter','Value'],rows) if rows else '')+more
 if j==2:
    out=''
    for l in o['cases'] or [o]:
        a=l['aircraft']
        title=l.get('name','Aero')+f" · {a['points'][0]['speed']:g} m/s"
        out+=table(title,['α [°]','CL','CD','Cm'],[[q['alpha'],*[q['coefficients'][k] for k in ('CL','CD','Cm')]] for q in a['points']])
        out+=nested('Polar',a['induced_drag_fit'])
        if tab:
            for q in a['points']:out+=nested(f"α = {q['alpha']:g}°",q['derivatives'])
            for key in ('components','spanwise_load','spanwise_load_tail','spanwise_load_vtail','cp_loading'):
                if a.get(key):out+=nested(key,{key:a[key]})
    return out
 v=modules[j].result_view(r)
 def relevant(label):
    if j==3:
        electric=r['inputs']['cases'][0]['engine_type']=='electric'
        if any(word in label.lower() for word in ('batt','solar','electric bus','avionics')):return electric
        if 'fuel' in label.lower():return not electric
    if j==0:
        eng=r['inputs']['engine_type']
        if 'battery' in label.lower():return eng=='electric'
        if 'fuel' in label.lower():return eng!='electric'
        if 'power' in label.lower():return sizing.is_power_rated_engine(eng)
    return True
 rows=[[q['name'],q['value'],q.get('unit','')] for q in v['summary'] if q['value'] is not None and relevant(q['name'])]
 out='' if tab else table(names[j],['Quantity','Value','Unit'],rows)
 if j==1:
    prop=o.get('overrides',{})
    out+=nested('CG used [m]',{axis:o.get(axis+'_cg_m',o['geometric_cg_'+axis+'_m']) for axis in 'xz'})
    out+=nested('Mass properties · '+('manual inertia' if prop.get('override_inertia') else 'uniform density'),o['mass_inertia'])
 if j==4:out+=nested('Mass properties used',r['inputs']['mass_inertia'])
 if j==4 and not tab:
    out+=nested('Operating point',o['operating_point'])
    for label,m in o['state_space'].items():
        for key in 'ABCD':
            out+=table(label+' · '+key,['State']+m['states' if key in 'AC' else 'controls'],[[n]+row for n,row in zip(m['states'],m[key])])
    out+=table('Transfer functions',['Channel','G(s)'],[[k,v['expression']] for k,v in o['transfer_functions'].items()])
 if tab:
    for block in v['details']:
        if j==3 and any(word in block['title'].lower() for word in ('battery','solar','electric')) and r['inputs']['cases'][0]['engine_type']!='electric':continue
        if j in (0,3) and block['title'].endswith(' inputs'):continue
        rr=[row for row in block['rows'] if row and relevant(str(row[0])) and (j!=4 or row[1]!='not available')]
        if rr:out+=table(block['title'],block['columns'],rr)
 return out
mass_performance=set('OEW PLmax FUELmax cp_SI ct battery_mass specific_energy_Whkg DoD_usable'.split())
performance_links=set("ac_name engine_type W_TO OEW PLmax FUELmax S CD0 K_induced CLmax_clean CLmax_TO CLmax_LD T0_SL P0_SL eta_p cp_SI ct battery_mass specific_energy_Whkg DoD_usable mu_ground h_cr V_cr_ms".split())
AERO_NAMES={'h_ang_deg':'Angular derivative step [°]','h_rate_nd':'Nondimensional rate step','aero_speed':'Aero cruise speed [m/s]','cp_eta':'Pressure stations [0–1 semispan]','cp_alpha_deg':'Pressure strip angle of attack [°]','cp_beta_deg':'Pressure strip sideslip [°]','enable_beta':'Include sideslip','enable_cp':'Calculate panel loads','dsigma_dbeta':'Sidewash gradient','panels_spanwise':'Spanwise panels','panels_chordwise':'Chordwise panels','enable_alpha_sweep':'Sweep angle of attack','alpha_single_deg':'Angle of attack [°]','enable_drag_buildup':'Include parasite drag'}
for part,label in [('wing','Wing'),('htail','Horizontal tail'),('vtail','Vertical tail'),('nacelle','Nacelle'),('fuselage','Fuselage')]:AERO_NAMES['q_'+part]=label+' interference factor'
for variable,label in [('alpha','Angle of attack'),('delta','Control deflection')]:
 for key in ('start','step','end'):AERO_NAMES[variable+'_sweep_'+key+'_deg']=label+' '+key+' [°]'
AERO_NAMES.update(delta_step_deg='Control derivative step [°]',beta_sweep_deg='Sideslip angle [°]')
class Window(W.QMainWindow):
 def __init__(self):
    super().__init__()
    self.resize(1380,850)
    self.setWindowTitle('TAIR  |  Aircraft design')
    self.setCentralWidget(W.QWidget())
    layout=W.QVBoxLayout(self.centralWidget())
    top=W.QHBoxLayout()
    layout.addLayout(top)
    title=W.QLabel('  TAIR   ')
    title.setStyleSheet('font-size:24px;font-weight:800;color:#163653')
    top.addWidget(title)
    self.name=W.QLineEdit()
    self.name.setPlaceholderText('Project name')
    self.name.setMaximumWidth(210)
    top.addWidget(self.name)
    self.bar=[]
    def button(row,label,slot):
        b=W.QPushButton(label)
        b.clicked.connect(slot)
        row.addWidget(b)
        self.bar.append(b)
        return b
    button(top,'New',self.reset)
    button(top,'Example',lambda:self.open(base/'Results'/'DemoTwin'/'DemoTwin.tair'))
    button(top,'Open',lambda:self.open())
    button(top,'Save',lambda:self.save())
    button(top,'Save As',lambda:self.save(True))
    self.export=button(top,'DXF / STL',self.export_parts)
    helpbutton=button(top,'Help',lambda:None)
    menu=W.QMenu(helpbutton)
    menu.addAction('About Us',lambda:W.QMessageBox.information(self,'About Us',ABOUT_TEXT))
    menu.addAction('Feedback',lambda:agreement(self))
    menu.addAction('Quick Start',lambda:quick_start(self))
    helpbutton.setMenu(menu)
    top.addStretch()
    self.calc=button(top,'Calculate',lambda:self.start(False))
    self.all=button(top,'Run All',lambda:self.start(True))
    self.normal()
    nav=W.QHBoxLayout()
    layout.addLayout(nav)
    self.buttons=[button(nav,n,lambda _,j=j:self.select(j)) for j,n in enumerate(names)]
    self.options=W.QWidget()
    line=W.QHBoxLayout(self.options)
    line.setContentsMargins(0,0,0,0)
    self.speed,self.alpha=W.QComboBox(),W.QComboBox()
    for label,b in [('Speed [m/s]',self.speed),('AoA [°]',self.alpha)]:
        line.addWidget(W.QLabel(label))
        line.addWidget(b)
    self.caseinfo=W.QLabel()
    line.addWidget(self.caseinfo)
    line.addStretch()
    self.speed.currentIndexChanged.connect(self.fill_alpha)
    self.alpha.currentIndexChanged.connect(self.pick)
    layout.addWidget(self.options)
    self.split=W.QSplitter()
    layout.addWidget(self.split,1)
    left=W.QWidget()
    box=W.QVBoxLayout(left)
    box.setContentsMargins(0,0,0,0)
    self.editor=None
    self.tree=W.QTreeWidget()
    self.tree.setHeaderLabels(['Inputs','Value'])
    self.tree.setColumnWidth(0,210)
    self.tree.setAlternatingRowColors(True)
    self.input_panel=left
    box.addWidget(self.tree)
    self.split.addWidget(left)
    self.center=W.QTabWidget()
    self.assembly=wing.Assembly()
    pane=W.QWidget()
    col=W.QVBoxLayout(pane)
    col.addWidget(NavigationToolbar2QT(self.assembly,pane))
    col.addWidget(self.assembly)
    self.center.addTab(pane,'3D assembly')
    media=W.QWidget()
    col=W.QVBoxLayout(media)
    self.plots=W.QComboBox()
    self.plots.currentIndexChanged.connect(self.plot)
    col.addWidget(self.plots)
    self.image=W.QLabel('Calculate to generate plots.')
    self.image.setMinimumSize(100,120)
    self.image.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Ignored)
    self.image.setAlignment(Q.Qt.AlignCenter)
    col.addWidget(self.image,1)
    self.center.addTab(media,'Plots')
    self.cadframe=W.QWidget()
    W.QVBoxLayout(self.cadframe).setContentsMargins(0,0,0,0)
    self.center.addTab(self.cadframe,'Aircraft 3D')
    pane,self.loads=self.viewport()
    self.condition,self.field=W.QComboBox(),W.QComboBox()
    for b in (self.field,self.condition):
        pane.layout().insertWidget(0,b)
        b.currentIndexChanged.connect(self.draw3d)
    self.center.addTab(pane,'Panel loads')
    self.center.tabBar().moveTab(2,1)
    pane,self.aero_canvas=self.viewport()
    self.aero_x,self.aero_y=W.QComboBox(),W.QComboBox()
    self.aero_case=W.QComboBox()
    self.aero_points=[]
    controls=W.QHBoxLayout()
    for label,box in [('Configuration',self.aero_case),('Horizontal axis',self.aero_x),('Vertical axis',self.aero_y)]:
        box.setMinimumWidth(85)
        controls.addWidget(W.QLabel(label))
        controls.addWidget(box,1)
    pane.layout().insertLayout(0,controls)
    self.aero_case.currentIndexChanged.connect(self.aero_axes)
    self.aero_x.currentIndexChanged.connect(self.aero_axes)
    self.aero_y.currentIndexChanged.connect(self.draw_aero)
    self.center.insertTab(3,pane,'Aero plot')

    self.split.addWidget(self.center)
    self.tabs=W.QTabWidget()
    self.views=[W.QTextBrowser() for _ in range(2)]
    for title,w in zip(['Results','Details'],self.views):self.tabs.addTab(w,title)
    self.split.addWidget(self.tabs)
    for child in (left,self.center,self.tabs):child.setMinimumWidth(180)
    self.split.setSizes([355,510,455])
    self.progress=W.QProgressBar()
    layout.addWidget(self.progress)
    self.job=Job(self)
    self.job.update.connect(self.update_run)
    self.job.finished.connect(self.finish)
    self.j=None
    self.dirty=False
    self.reset()
    self.name.textEdited.connect(lambda *_:setattr(self,'dirty',True))
    self.image.installEventFilter(self)
    G.QShortcut(G.QKeySequence.Save,self,activated=lambda:self.save() if not self.job.isRunning() else None)
 def eventFilter(self,obj,event):
    if obj is self.image and event.type()==Q.QEvent.Resize:self.plot()
    return False
 def reset(self):
    if not self.confirm():return
    self.temp=tempfile.TemporaryDirectory()
    self.root=Path(self.temp.name)
    self.p=upgrade(empty())
    self.name.clear()
    self.dest=self.j=None
    self.dirty=False
    self.built=False
    self.normal()
    self.progress.setValue(0)
    self.select(0)
 def normal(self):
    for b,label in zip([self.calc,self.all],['Calculate','Run All']):
        b.setText(label)
        b.setStyleSheet('' if b==self.calc else 'background:#f4bb54;font-weight:bold')
 def changed(self,*args):
    self.dirty=True
    self.normal()
    if self.j is not None:
        invalidate(self.p,self.j)
        for n,b in enumerate(self.buttons):
            if str(n) not in self.p['results']:b.setText(names[n])
        for tab in self.views:tab.setPlainText('Inputs changed. Calculate to update results.')
        self.plots.clear()
        self.image.clear()
        if self.j==2:
            self.paneldata=[];self.field.clear();self.condition.clear()
            self.load_aero({})
        if self.j==5:self.assembly.reset()
    if self.j in (0,1,5):
        self.built=False
        self.export.setEnabled(False)
 def refresh(self,*args):
    self.changed()
    self.visibility()
 def visibility(self):
    j=self.j
    data=copy.deepcopy(self.p['inputs'][j])
    for path,w,val in self.fields:
        target=data
        for k in path[:-1]:target=target[k]
        if isinstance(w,Toggle):target[path[-1]]=w.isChecked()
        elif isinstance(w,W.QComboBox):target[path[-1]]=w.currentData()
    for item,k in self.items:
        show=visible(j,k,data,self.p['inputs'][0]['engine_type'])
        if k=='settings.q_nacelle':show=show and any(c['type']=='Nacelle' for c in self.p['inputs'][1]['model']['components'])
        if k=='design.sfc_value':item.setText(0,'SFC [kg/(kW·h)]' if sizing.is_power_rated_engine(data['engine_type'] or '') else 'SFC [mg/(N·s)]')
        if k=='deflections' or k.startswith('settings.delta_'):show=show and bool(data.get('deflections'))
        item.setHidden(not show)
 def mission(self,w):
    d=W.QDialog(self)
    d.setWindowTitle('Mission segments')
    box=W.QVBoxLayout(d)
    table=W.QTableWidget(0,4)
    box.addWidget(table)
    keys=['type','alt_m','speed_ms','duration_min']
    table.setHorizontalHeaderLabels(['Phase','Altitude [m]','Speed [m/s]','Duration [min]'])
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    def insert(row):
        i=table.rowCount()
        table.insertRow(i)
        phase=W.QComboBox()
        phase.addItems(['Takeoff','Climb','Cruise','Descent','Landing'])
        phase.setCurrentText(row.get('type','Cruise'))
        table.setCellWidget(i,0,phase)
        for j,k in enumerate(keys[1:],1):table.setItem(i,j,W.QTableWidgetItem(str(row.get(k,''))))
    for row in w.rows:insert(row)
    bar=W.QHBoxLayout()
    box.addLayout(bar)
    def apply():
        rows=[]
        for i in range(table.rowCount()):
            row={'type':table.cellWidget(i,0).currentText()}
            for j,key in enumerate(keys[1:],1):
                try:row[key]=float(table.item(i,j).text())
                except ValueError:return self.error(f'Mission segment {i+1} · {table.horizontalHeaderItem(j).text()}: enter a finite number.')
                if not math.isfinite(row[key]):return self.error(f'Mission segment {i+1} · {table.horizontalHeaderItem(j).text()}: enter a finite number.')
            rows.append(row)
        w.rows=rows
        w.setText(f'Edit segments ({len(rows)})')
        self.changed()
        d.accept()
    for label,slot in [('Add',lambda:insert({})),('Remove',lambda:table.removeRow(table.currentRow())),('Apply',apply),('Cancel',d.reject)]:
        b=W.QPushButton(label)
        b.clicked.connect(slot)
        bar.addWidget(b)
    d.resize(670,380)
    d.exec()
 def export_parts(self):
    d=W.QDialog(self)
    d.setWindowTitle('Export wing ribs')
    box=W.QVBoxLayout(d)
    choices=[]
    for fmt in ['DXF','STL']:
        for combined in [False,True]:
            check=W.QCheckBox(fmt+(' • Combined nested layout' if combined else ' • Individual ribs'))
            box.addWidget(check)
            choices.append((check,fmt.lower(),combined))
    b=W.QPushButton('Choose destination')
    box.addWidget(b)
    b.clicked.connect(d.accept)
    if not d.exec() or not any(v.isChecked() for v,_,_ in choices):return
    dest=W.QFileDialog.getExistingDirectory(self,'Export folder')
    if not dest:return
    files=[]
    for check,fmt,combined in choices:
        if check.isChecked():files.extend((self.root/'results/wing_builder'/(fmt+'_output')).glob(('All_Ribs_Nested' if combined else 'Rib_*')+'.'+fmt))
    if any((Path(dest)/f.name).exists() for f in files) and W.QMessageBox.question(self,'Export','Replace matching files?')!=W.QMessageBox.Yes:return
    for f in files:shutil.copy2(f,dest)
    self.statusBar().showMessage(f'Exported {len(files)} files to {dest}')
 def viewport(self):
    pane=W.QWidget()
    layout=W.QVBoxLayout(pane)
    canvas=wing.FigureCanvasQTAgg(wing.Figure(figsize=(5,5)))
    canvas.setMinimumWidth(100)
    layout.addWidget(NavigationToolbar2QT(canvas,pane))
    layout.addWidget(canvas)
    return pane,canvas
 def load_aero(self,results):
    self.aero_points=[]
    self.aero_case.blockSignals(True)
    self.aero_case.clear()
    saved=results.get('2',{})
    outputs=saved.get('outputs',{})
    lanes=[v for v in outputs.get('cases',[]) if v.get('status')=='completed']
    if not lanes and outputs.get('aircraft'):lanes=[{'name':'Aerodynamics','aircraft':outputs['aircraft']}]
    inputs=saved.get('inputs',{})
    for i,lane in enumerate(lanes):
        a=lane['aircraft']
        settings={**inputs.get('settings',{}),**next((case for case in inputs.get('cases',[]) if case.get('name')==lane['name']),{})}
        beta=settings.get('beta_sweep_deg',0) if settings.get('enable_beta') else None
        rows=[]
        for q in a['points']:
            row={'alpha':q['alpha'],'beta':q.get('beta',beta) if settings.get('enable_beta') else None,'speed':q['speed'],**q['coefficients'],**q['derivatives']}
            rows.append(row)
        for q in a.get('alpha_sweep_vlm',[]):
            row={'alpha':q['alpha_deg'],'beta':q.get('beta_deg',beta) if settings.get('enable_beta') else None,'speed':a['points'][0]['speed']}
            row.update({'VLM '+k:v for k,v in q.items() if k not in ('alpha_deg','beta_deg','solver')})
            rows.append(row)
        self.aero_points.append(rows)
        speeds=sorted({row['speed'] for row in rows})
        self.aero_case.addItem(lane['name']+' · '+', '.join(f'{speed:g} m/s' for speed in speeds),i)
    self.aero_case.blockSignals(False)
    self.aero_axes()
 def aero_axes(self,*args):
    choice=self.aero_case.currentData()
    rows=self.aero_points[choice] if choice is not None else []
    x=self.aero_x.currentData()
    y=self.aero_y.currentData()
    for box in (self.aero_x,self.aero_y):box.blockSignals(True);box.clear()
    if rows:self.aero_x.addItem('Angle of attack [°]','alpha')
    if any(wing._finite(row['beta']) for row in rows):self.aero_x.addItem('Sideslip angle [°]','beta')
    if self.aero_x.findData(x)>=0:self.aero_x.setCurrentIndex(self.aero_x.findData(x))
    axis=self.aero_x.currentData()
    columns=dict.fromkeys(key for row in rows if wing._finite(row[axis]) for key,value in row.items() if key not in ('alpha','beta','speed') and wing._finite(value))
    for key in columns:self.aero_y.addItem(key,key)
    if self.aero_y.findData(y)>=0:self.aero_y.setCurrentIndex(self.aero_y.findData(y))
    for box in (self.aero_x,self.aero_y):box.blockSignals(False)
    self.draw_aero()
 def draw_aero(self,*args):
    fig=self.aero_canvas.figure
    fig.clear()
    ax=fig.add_subplot(111)
    x,y,case=self.aero_x.currentData(),self.aero_y.currentData(),self.aero_case.currentData()
    if x and y and case is not None:
        other='beta' if x=='alpha' else 'alpha'
        series={}
        for row in self.aero_points[case]:
            if wing._finite(row[x]) and wing._finite(row.get(y)):
                series.setdefault((row['speed'],row[other]),[]).append((row[x],row[y]))
        for (speed,angle),values in series.items():
            label=f'{speed:g} m/s'
            if angle is not None:label+=f" · {'β' if other=='beta' else 'α'} {angle:g}°"
            xx,yy=zip(*sorted(values))
            ax.plot(xx,yy,'o-',label=label,markersize=4)
        if len(series)>1:ax.legend(fontsize=8)
        ax.set(xlabel=self.aero_x.currentText(),ylabel=self.aero_y.currentText())
        ax.grid(alpha=.3)
    else:
        ax.set_axis_off()
        ax.text(.5,.5,'Calculate Aero to plot the results.',ha='center',va='center',transform=ax.transAxes)
    fig.tight_layout()
    self.aero_canvas.draw_idle()
 def draw3d(self,*args):
    if self.j!=2:return
    canvas=self.loads
    fig=canvas.figure
    fig.clear()
    ax=fig.add_subplot(projection='3d')
    ax.view_init(24,-56)
    verts=[]
    if self.field.currentText() and self.condition.currentIndex()>=0:
        a=self.paneldata[self.condition.currentIndex()]
        corners=np.array(a['corners'])
        verts.append(corners.reshape(-1,3))
        mesh=cad.Poly3DCollection(corners,edgecolors='#344359',lw=.3,cmap='coolwarm')
        mesh.set_array(np.array(a['fields'][self.field.currentText()]))
        ax.add_collection3d(mesh)
        fig.colorbar(mesh,ax=ax,orientation='horizontal',shrink=.78,pad=.12,label=self.field.currentText())
    if verts:
        v=np.vstack(verts)
        ax.auto_scale_xyz(*v.T)
        ax.set_box_aspect(np.maximum(np.ptp(v,axis=0),.1))
    else:ax.set_title('Add aircraft components' if self.j==1 else 'Enable panel loading and calculate Aero')
    ax.set(xlabel='X [m]',ylabel='Y [m]',zlabel='Z [m]')
    canvas.draw_idle()
 def error(self,e):W.QMessageBox.warning(self,'TAIR',str(e))
 def confirm(self):
    if not self.dirty:return True
    b=W.QMessageBox
    ans=b.question(self,'TAIR','Save project changes?',b.Save|b.Discard|b.Cancel)
    return ans==b.Discard or (ans==b.Save and self.save())
 def closeEvent(self,e):
    if self.job.isRunning() or not self.confirm():
        e.ignore()
        return
    if self.editor:self.editor.job.stop()
    self.temp.cleanup()
    e.accept()
 def open(self,path=None):
    if not self.confirm():return
    path=path or W.QFileDialog.getOpenFileName(self,'Open project',str(base),'TAIR projects (*.tair *.raad)')[0]
    if not path:return
    try:
        path=Path(path)
        temp=tempfile.TemporaryDirectory()
        p=restore(path,Path(temp.name))
        if len(p['inputs'])!=6:raise ValueError('Invalid TAIR project')
        p['inputs'][0].setdefault('estimate_breakdown',True)
        self.temp,self.root,self.p=temp,Path(temp.name),p
        self.progress.setValue(100 if len(p['results'])==6 else 0)
        self.dest=path.parent if path.parent.name==p['name'] and path.parent!=base/'Results'/'DemoTwin' else None
        self.normal()
        self.built=False
        self.name.setText(p['name'])
        self.dirty=False
        self.j=None
        self.select(0)
        self.statusBar().showMessage('Choose a module or run all six. CAD dimensions follow Sizing when Match sizing is enabled.')
    except Exception as e:self.error(e)
 def save(self,ask=False):
    if not self.commit():return False
    try:
        name=self.name.text().strip()
        if not re.fullmatch(r'[\w -]+',name):raise ValueError('Enter a project name using letters, numbers, spaces or hyphens.')
        folder=self.dest.parent if self.dest else base/'Results'
        if ask:
            parent=W.QFileDialog.getExistingDirectory(self,'Choose parent folder',str(base))
            if not parent:return False
            folder=Path(parent)
        dest=folder/name
        if dest.resolve()==(base/'Results/DemoTwin').resolve():dest=folder/'DemoTwin_Copy'
        if dest!=self.dest and dest.exists() and any(dest.iterdir()):
            if W.QMessageBox.question(self,'Save','Replace the TAIR files in '+str(dest)+'?')!=W.QMessageBox.Yes:return False
        save_project(self.p,self.root,dest)
        self.dest=dest
        self.dirty=False
        self.statusBar().showMessage('Saved  '+str(dest))
        return True
    except Exception as e:self.error(e)
    return False
 def commit(self):
    if self.j is None:return True
    try:
        data=copy.deepcopy(self.p['inputs'][self.j])
        overrides=self.p['overrides'].setdefault(str(self.j),{}).copy()
        if self.j==1:
            for w in self.editor.findChildren(W.QLineEdit):
                label=w.property('invalidInput')
                if label:raise ValueError(f'{label}: correct the highlighted CAD field.')
            data['model']=cad.ac_geometry_dict(self.editor.ac)
            controls=[dict(v,component=c.name) for c in self.editor.ac.components if getattr(c,'devices_on',False) for v in getattr(c,'devices',[])]
            if len({v['name'] for v in controls})!=len(controls):raise ValueError('Use distinct control names across the aircraft.')
            data['control_surfaces']=controls
        for path,w,original in self.fields:
            node=data
            for k in path[:-1]:node=node[k]
            if isinstance(w,Toggle):value=w.isChecked()
            elif isinstance(w,W.QPushButton):value=w.rows
            elif isinstance(w,W.QComboBox):value=w.currentData()
            else:
                raw=w.text().strip()
                label=w.accessibleName()
                if raw=='':value=None if original is None else ''
                elif isinstance(original,list):
                    try:value=json.loads(raw)
                    except ValueError:raise ValueError(f'{label}: enter a JSON list.') from None
                    if not isinstance(value,list):raise ValueError(f'{label}: enter a JSON list.')
                    if path==['settings','cp_eta'] and any(not wing._finite(v) or not 0<=v<=1 for v in value):raise ValueError(f'{label}: enter numbers from 0 to 1.')
                else:
                    try:value=float(raw)
                    except ValueError:raise ValueError(f'{label}: enter a finite number.') from None
                    if not math.isfinite(value):raise ValueError(f'{label}: enter a finite number.')
                    if isinstance(original,int) and value.is_integer():value=int(value)
            if path==['flaps','enable_flaps'] and value!=original:self.p['split_choice']=value
            if tuple(path) in self.linked:
                key=self.linked[tuple(path)]
                if value!=original:
                    if value=='':overrides.pop(key,None)
                    else:overrides[key]=value
            elif path==['aero_speed'] and value==original:continue
            else:node[path[-1]]=value
        self.p['overrides'][str(self.j)]=overrides
        if data!=self.p['inputs'][self.j]:
            self.p['inputs'][self.j]=data
            invalidate(self.p,self.j)
            self.changed()
        return True
    except Exception as e:self.error(e)
    return False
 def select(self,j,refresh=False):
    if not refresh and not self.commit():return
    if self.j!=j and self.calc.text()=='READY':self.normal()
    self.j=j
    for n,b in enumerate(self.buttons):
        b.setText(names[n]+('  ✓' if str(n) in self.p['results'] else ''))
        b.setStyleSheet('background:#173958;color:white;font-weight:bold' if n==j else '')
    if j==1:self.studio()
    else:self.input_panel.layout().addWidget(self.tree)
    self.input_panel.setVisible(j!=1)
    self.split.setSizes([0,1090,320] if j==1 else [400,510,455])
    self.options.setVisible(j==4)
    self.fill_cases()
    self.tree.setMinimumHeight(240 if j==1 else 0)
    self.tree.setColumnWidth(0,210)
    self.tree.clear()
    self.fields=[]
    self.items=[]
    self.linked={}
    skip=[(),('model','settings.aircraft_file','control_surfaces'),('geometry','settings.geometry_file','settings.total_mass','settings.velocity_mps','settings.altitude_m','settings.alpha_deriv_deg','settings.beta_deriv_deg','settings._elevator_area_m2'),(),('wing_geometry.x_np_mac','flight_condition.X_Tu_1ps','longitudinal_derivatives.CD_adot','lateral_derivatives.Cy_p'),('wing_geometry','airfoils','sizing_targets','planform.sweep_deg','planform.dihedral_deg')]
    def section(parent,title):
        item=W.QTreeWidgetItem(parent,[title,''])
        item.setExpanded(True)
        return item
    def grouped(group,parent,path,groups):
        remaining=dict(group)
        for title,keys in groups:
            fields={key:remaining.pop(key) for key in keys if key in remaining}
            if fields:add(fields,section(parent,title),path)
        return remaining
    def add(group,parent,path):
        if j==3 and len(path)==2 and path[0]=='cases':
            common={k:v for k,v in group.items() if not k.startswith('an_') and all(k not in fields for _,fields in perf.ANALYSIS_GROUPS.values())}
            add(common,section(parent,'Aircraft and shared inputs'),path+['shared'])
            grouped({k:v for k,v in group.items() if k not in common},parent,path+['analyses'],[(title,['an_'+flag,*fields]) for flag,(title,fields) in perf.ANALYSIS_GROUPS.items()])
            return
        if j==3 and len(path)==3:path=path[:2]
        for key,val in group.items():
            full=path+[key]
            k='.'.join(map(str,full))
            if k in skip[j]:continue
            if j==0 and key=='design':
                mass=section(parent,'Takeoff mass')
                add({'mtow_known':data['mtow_known']},mass,[])
                add({'mtow_input_kg':val['mtow_input_kg']},mass,full)
                add({'estimate_breakdown':data['estimate_breakdown']},mass,[])
                for title,keys in [('Empty-weight model',['empty_weight_a','empty_weight_c']),('Mission',['payload_kg','crew_kg','range_km','endurance_hr','v_cruise','h_cruise'])]:
                    item=section(mass,title)
                    add({k:val[k] for k in keys},item,full)
                    if title=='Empty-weight model':self.items.append((item,'design.empty_weight_a'))
                fields={k for keys in sizing.REQUIRES.values() for k in keys.split()}
                for flag,title in [('stall','Stall speed'),('landing','Landing distance'),*sizing.CONSTRAINTS]:
                    item=section(parent,title)
                    add({flag:data['constraints'][flag]},item,['constraints'])
                    add({k:val[k] for k in sizing.REQUIRES.get(flag,'').split()},item,full)
                for name in ('Aerodynamics','Field and climb performance','Propulsion'):
                    keys=next(g['keys'] for g in sizing._DESIGN_GROUPS if g['title']==name)
                    keys=[k for k in keys if k not in fields]
                    if keys:add({k:val[k] for k in keys},section(parent,name if name!='Field and climb performance' else 'Shared stall and landing inputs'),full)
                continue
            if j==3 and key=='cases':
                for i,case in enumerate(val):
                    group_item=W.QTreeWidgetItem(parent,['Performance inputs',''])
                    add({k:v for k,v in case.items() if k not in ('ac_name','engine_type')},group_item,['cases',i])
                    group_item.setExpanded(True)
                continue
            label=key.replace('_',' ')
            if j==4 and key=='rho':label='Air density [kg/m³]'
            if j==0 and path==['constraints']:label=dict(sizing.CONSTRAINTS,stall='Stall speed',landing='Landing distance')[key]
            if j==2:label=AERO_NAMES.get(key,label)
            if j==1:label={'override_cg':'Override CG','override_inertia':'Override moments of inertia','x_cg_m':'CG x [m]','z_cg_m':'CG z [m]'}.get(key,label)
            if j==0 and key in sizing.PARAM_SPECS:
                desc,unit=sizing.PARAM_SPECS[key][:2]
                label=f'{desc} [{unit}]'
            if j==3:label=next((f'{desc} [{unit}]' for field,desc,unit in perf.CASE_FIELDS if field==key),label)
            if j==3 and key.startswith('an_'):label=perf.ANALYSIS_GROUPS[key[3:]][0]
            if key=='sfc_value':label='Specific fuel consumption'
            if j==5 and path:label=wing.UI_SPEC.get('nested',{}).get(path[0],{}).get(key,{}).get('label',label)
            item=W.QTreeWidgetItem(parent,[label,''])
            item.setToolTip(0,label)
            self.items.append((item,k))
            if isinstance(val,dict):
                layouts={
                    (1,'mass_properties'):[('Center of gravity',['override_cg','x_cg_m','z_cg_m']),('Moments of inertia',['override_inertia','Ix_kgm2','Iy_kgm2','Iz_kgm2'])],
                    (2,'settings'):[('Angle of attack',['enable_alpha_sweep','alpha_sweep_start_deg','alpha_sweep_step_deg','alpha_sweep_end_deg','alpha_single_deg']),('Sideslip',['enable_beta','beta_sweep_deg','dsigma_dbeta']),('Parasite drag',['enable_drag_buildup',*[k for k in val if k.startswith('q_')]]),('Panel loads',['enable_cp',*[k for k in val if k.startswith('cp_')]])],
                    (5,'extras'):[('Servo wiring',['enable_servo_channel','servo_channel_x_percent','servo_channel_diameter']),('Building jig',['enable_building_tabs','building_board_z_offset','tab_width'])],
                    (5,'spars'):[('Main spar',[k for k in val if k.startswith('main_spar')]),('Secondary spar',['enable_sec_spar',*[k for k in val if k.startswith('sec_spar')]])],
                }
                add(grouped(val,item,full,layouts.get((j,key),[])),item,full)
                item.setExpanded(True)
                continue
            choices=wing.UI_SPEC['choices'].get(k,[]) if j==5 else []
            if key=='engine_type':choices=['']+sizing.ENGINE_MODES
            if isinstance(val,bool):
                w=Toggle(val)
                w.toggled.connect(self.refresh)
            elif key=='additional_spars':
                w=W.QPushButton(f'Additional spars ({len(val)})')
                w.rows=val
                w.clicked.connect(lambda _,w=w:self.rows_dialog(w))
            elif key=='segments':
                w=W.QPushButton(f'Edit segments ({len(val)})')
                w.rows=val
                w.clicked.connect(lambda _,w=w:self.mission(w))
            elif choices:
                w=W.QComboBox()
                for v in choices:w.addItem(str(v),v)
                w.setCurrentIndex(w.findData(val))
                w.currentIndexChanged.connect(self.refresh)
            else:
                w=W.QLineEdit('' if val is None else val if isinstance(val,str) else json.dumps(val))
                w.textEdited.connect(self.changed)
                if j==5 and k=='flaps.flap_clearance_gap' and effective.get('bands'):
                    w.setPlaceholderText(str(wing.DEFAULTS['flaps']['flap_clearance_gap']))
                if isinstance(val,list):
                    w.addAction(self.style().standardIcon(W.QStyle.SP_FileDialogDetailedView),W.QLineEdit.TrailingPosition).triggered.connect(lambda _,w=w:self.edit_list(w))
            w.setAccessibleName(label)
            self.tree.setItemWidget(item,1,w)
            self.fields.append((full,w,val))
    data=copy.deepcopy(self.p['inputs'][j])
    if j==2 and data['aero_speed']=='':
        data['aero_speed']=self.p['inputs'][0]['design']['v_cruise']
    if j in (3,4,5):
        origin=self.p['results']
        effective=resolve(j,self.p,self.root,True) if ('1' if j==5 else '2') in origin else data
        if j==3:
            row=effective['cases'][0]
            if '2' not in origin:
                s=self.p['inputs'][0]['design']
                for key,source in [('CLmax_clean','cl_max_clean'),('CLmax_TO','cl_max_to'),('CLmax_LD','cl_max_ldg'),('V_cr_ms','v_cruise'),('h_cr','h_cruise'),('mu_ground','mu_ground'),('eta_p','eta_prop'),('CD0','cd0')]:row[key]=s[source]
                mass=s.get('mtow_input_kg')
                if mass!='':row['h_obs_ft']=35 if mass<8618 else 50
            for key in performance_links|{'h_obs_ft','phi_rep_deg'}:
                if key not in ('engine_type','ac_name'):self.linked[('cases',0,key)]='performance.'+key
            data['cases']=effective['cases']
        else:
            for group in (['mass_inertia','wing_geometry','longitudinal_derivatives','lateral_derivatives','flight_condition'] if j==4 else ['planform','flaps']):
                for key,val in effective[group].items():
                    if key.startswith('enable') or key in ('x_np_mac','num_ribs','flap_clearance_gap','trim_elevator_deg','alpha_deg'):continue
                    self.linked[(group,key)]=group+'.'+key
                    data[group][key]=val
        if effective is data:apply_values(self.p,j,data)
    if j==2:
        data['deflections']={s['name']:data.get('deflections',{}).get(s['name'],0.) for s in self.p['inputs'][1]['control_surfaces'] if not s.get('leading_edge')}
    general=W.QTreeWidgetItem(self.tree,['Configuration',''])
    general.setExpanded(True)
    add({k:v for k,v in data.items() if not isinstance(v,dict) and k not in ('cases',*(['mtow_known','estimate_breakdown'] if j==0 else []))},general,[])
    add({k:v for k,v in data.items() if (isinstance(v,dict) or k=='cases') and not (j==0 and k=='constraints')},self.tree,[])
    self.visibility()
    general.setHidden(not any(not general.child(i).isHidden() for i in range(general.childCount())))
    self.export.setEnabled(self.built and '5' in self.p['results'])
    self.show_data()
 def edit_list(self,w):
    try:
        value=json.loads(w.text())
        raw,ok=W.QInputDialog.getMultiLineText(self,'Edit rows','JSON rows',_json_text(value))
        if ok:
            value=json.loads(raw)
            if not isinstance(value,list):raise ValueError('Expected a list.')
            w.setText(json.dumps(value))
            self.changed()
    except ValueError as e:self.error(e)
 def studio(self):
    self.input_panel.layout().addWidget(self.tree)
    if self.editor:
        self.editor.job.stop()
        self.editor.deleteLater()
    data=self.p['inputs'][1]
    win=self.editor=cad.Studio(aircraft(data['model']),inputs_panel=self.tree)
    win.setWindowFlags(Q.Qt.Widget)
    win.on_edit=self.changed
    win.controls=self.control_box
    for part in win.ac.components:
        part.devices=[copy.deepcopy(v) for v in data['control_surfaces'] if v['component']==part.name]
        part.devices_on=bool(part.devices)
    self.cadframe.layout().addWidget(win)
    win.show()
 def control_box(self,part,layout):
    bar=W.QHBoxLayout()
    toggle=Toggle(getattr(part,'devices_on',False))
    bar.addWidget(toggle)
    b=W.QPushButton('Control surfaces')
    b.rows=getattr(part,'devices',[])
    b.setEnabled(toggle.isChecked())
    def on(value):
        part.devices_on=value
        b.setEnabled(value)
        self.changed()
    toggle.toggled.connect(on)
    b.clicked.connect(lambda:self.rows_dialog(b,part))
    bar.addWidget(b)
    layout.addLayout(bar)
 def rows_dialog(self,w,part=None):
    d=W.QDialog(self)
    d.setWindowTitle('Control surfaces · '+part.name if part else 'Additional spars')
    layout=W.QVBoxLayout(d)
    keys=['name','role','eta_in','eta_out','chord_fraction'] if part else ['type','x_percent','dim1','dim2']
    labels=['Name','Control role','Start η [0–1]','End η [0–1]','Local chord [%]'] if part else ['Section','Local chord [%]','Primary [mm]','Secondary [mm]']
    table=W.QTableWidget(0,len(keys))
    table.setHorizontalHeaderLabels(labels)
    table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    layout.addWidget(table)
    def add(row):
        i=table.rowCount()
        table.insertRow(i)
        for j,key in enumerate(keys):
            value=row.get(key,'')
            if key in ('role','type'):
                combo=W.QComboBox()
                combo.addItems(['flap','aileron','elevator','rudder'] if part else ['round_hole','square_notch','i_beam_webbing'])
                combo.setCurrentText(value)
                table.setCellWidget(i,j,combo)
            else:table.setItem(i,j,W.QTableWidgetItem(str(value*100 if value!='' and key=='chord_fraction' else value)))
    for row in w.rows:add(row)
    def apply():
        rows=[]
        try:
            for i in range(table.rowCount()):
                row={}
                for j,k in enumerate(keys):
                    combo=table.cellWidget(i,j)
                    val=combo.currentText() if combo else table.item(i,j).text().strip()
                    if k in ('name','type','role'):row[k]=val
                    else:
                        try:row[k]=float(val or ('0' if k=='dim2' and row['type']=='round_hole' else ''))
                        except ValueError:raise ValueError(f'Row {i+1} · {labels[j]}: enter a finite number.') from None
                        if not math.isfinite(row[k]):raise ValueError(f'Row {i+1} · {labels[j]}: enter a finite number.')
                if part:
                    row['chord_fraction']/=100
                    if not row['name']:raise ValueError(f'Row {i+1} · Name: enter a control surface name.')
                    if not 0<=row['eta_in']<row['eta_out']<=1:raise ValueError(f'Row {i+1} · Start η and End η: use increasing values between 0 and 1.')
                    if not 0<row['chord_fraction']<1:raise ValueError(f'Row {i+1} · Local chord [%]: enter a value between 0 and 100.')
                    if any(max(v['eta_in'],row['eta_in'])<min(v['eta_out'],row['eta_out']) for v in rows):raise ValueError(f'Row {i+1} · Start η and End η: trailing-edge surfaces overlap.')
                    row.update(component=part.name,leading_edge=False,flaperon=False,symmetric=row['role'] in ('elevator','flap'))
                rows.append(row)
        except ValueError as exc:return self.error(exc)
        w.rows=rows
        if part:part.devices=rows
        w.setText(('Control surfaces' if part else 'Additional spars')+f' ({len(rows)})')
        self.changed()
        d.accept()
    bar=W.QHBoxLayout()
    layout.addLayout(bar)
    for label,slot in [('Add',lambda:add({})),('Remove',lambda:table.removeRow(table.currentRow())),('Apply',apply),('Cancel',d.reject)]:
        b=W.QPushButton(label)
        b.clicked.connect(slot)
        bar.addWidget(b)
    d.resize(740,360)
    d.exec()
 def fill_cases(self):
    self.selection='performance_index' if self.j==3 else 'index'
    self.p.setdefault(self.selection,0)
    items=points(self.p['results'])
    self.speed.blockSignals(True)
    self.speed.clear()
    for n,q in items:
        if self.speed.findData(q['speed'])<0:self.speed.addItem(f"{q['speed']:g}",q['speed'])
    if items:self.speed.setCurrentIndex(self.speed.findData(items[self.p[self.selection]][1]['speed']))
    self.speed.blockSignals(False)
    self.fill_alpha(restore=True)
 def fill_alpha(self,*args,restore=False):
    self.alpha.blockSignals(True)
    self.alpha.clear()
    for i,(n,q) in enumerate(points(self.p['results'])):
        if q['speed']==self.speed.currentData():self.alpha.addItem(f"{q['alpha']:g}   ·   case {n+1}",i)
    if restore:self.alpha.setCurrentIndex(self.alpha.findData(self.p[self.selection]))
    self.alpha.blockSignals(False)
    self.pick()
 def pick(self,*args):
    i=self.alpha.currentData()
    if i is None:
        self.caseinfo.setText('Calculate Aero to populate cases.')
        return
    n,q=points(self.p['results'])[i]
    self.caseinfo.setText(f"CL = {q['coefficients']['CL']:.4f}    Cm = {q['coefficients']['Cm']:.4f}")
    if i!=self.p[self.selection]:
        invalidate(self.p,self.j)
        self.p[self.selection]=i
        self.changed()
        if self.commit():self.select(self.j,True)
 def show_data(self):
    j=self.j
    r=self.p['results']
    result=r.get(str(j))
    self.tabs.setCurrentIndex(0)
    self.center.setTabVisible(0,j==5)
    self.center.setTabVisible(1,j==1)
    self.center.setTabVisible(3,j==2)
    self.center.setTabVisible(2,j!=2)
    self.center.setTabVisible(4,j==2)
    self.center.setCurrentIndex(0 if j==5 else 1 if j==1 else 3 if j==2 else 2)
    if j==2:
        self.load_aero(r)
        self.paneldata=[panel for a in cases(r) for panel in (a.get('panel_cases') or [a.get('panels')]) if panel]
        for b in (self.field,self.condition):b.blockSignals(True);b.clear()
        for d in self.paneldata:self.condition.addItem(f"{d['speed']:g} m/s   α {d['alpha']:g}°   β {d['beta']:g}°")
        if self.paneldata:self.field.addItems(list(self.paneldata[0]['fields']))
        for b in (self.field,self.condition):b.blockSignals(False)
    self.draw3d()
    if not getattr(self,'keep_assembly',False):self.assembly.reset()
    if j==5 and result and not getattr(self,'keep_assembly',False):
        stream=self.root/'results/wing_builder/wing_assembly.ndjson'
        if stream.is_file():
            for row in stream.read_text().splitlines()[1:]:self.assembly.add(json.loads(row))
    self.plots.clear()
    self.image.setText('Calculate to generate plots.')
    if result:
        folder=self.root/'results'/modules[j].MODULE_ID
        for path in sorted(folder.rglob('*.png')):self.plots.addItem(str(path.relative_to(folder)),str(path))
    msg=['Set the design inputs and calculate Sizing.','Edit the aircraft in 3D. Match sizing scales the main wing to the calculated span and area.','Calculate Aero, then choose axes to plot the saved results. Generated figures are included when saving the project.','Select an Aero case for the fitted polar.','Select a calculated speed and angle, then calculate Stability. Check the example inertias before engineering use.','Calculate to see the CAD wing assembled rib by rib.'][j]
    for n,tab in enumerate(self.views):
        tab.setHtml(report(j,result,n) if result else msg if n==0 else 'Awaiting calculation')
 def plot(self,*args):
    path=self.plots.currentData()
    if path:self.image.setPixmap(G.QPixmap(path).scaled(self.image.size(),Q.Qt.KeepAspectRatio,Q.Qt.SmoothTransformation))
 def start(self,all_modules):
    if self.job.isRunning():
        self.job.stop()
        self.active.setEnabled(False)
        return
    if not self.commit():return
    self.normal()
    self.active=self.all if all_modules else self.calc
    order=list(range(6)) if all_modules else [k for k in ([0,1] if self.j==5 else range(min(self.j,3))) if str(k) not in self.p['results']]+[self.j]
    self.job.order=order
    self.job.p=copy.deepcopy(self.p)
    self.job.root=self.root
    self.assembly.reset()
    for b in self.bar+[self.tree,self.options,self.name,self.cadframe]:b.setEnabled(False)
    self.progress.setValue(0)
    self.active.setEnabled(True)
    self.active.setText('STOP')
    self.active.setStyleSheet('background:#bb263b;color:white;font-weight:bold')
    self.job.start()
 def update_run(self,j,n,msg):
    if n==-1:
        self.assembly.add(msg)
        return
    if j==5:
        self.center.setTabVisible(0,True)
        self.center.setCurrentIndex(0)
    self.progress.setValue(int((self.job.order.index(j)+n/100)*100/len(self.job.order)))
    self.statusBar().showMessage(names[j]+'   •   '+('Building ribs and spars' if str(msg).startswith('WB_ASSEMBLY') else str(msg)))
 def finish(self):
    self.p=self.job.p
    for b in self.bar+[self.tree,self.options,self.name,self.cadframe]:b.setEnabled(True)
    self.normal()
    self.dirty=True
    if self.job.stopped:
        self.select(self.j,True)
        self.statusBar().showMessage('Stopped. Previous results preserved.')
        return
    if '5' in self.p['results'] and 5 in self.job.order and not self.job.error:self.built=True
    self.keep_assembly=self.job.order[-1]==5 and not self.job.error
    self.select(self.job.order[-1] if not self.job.error else self.j,True)
    self.keep_assembly=False
    if self.job.error:
        self.statusBar().showMessage('Calculation stopped')
        self.error(self.job.error)
    else:
        self.active.setText('READY')
        self.active.setStyleSheet('background:#15734f;color:white;font-weight:bold')
        self.progress.setValue(100)
        self.statusBar().showMessage('Complete. Save to keep inputs, calculations and generated files.')
        if 5 in self.job.order and W.QMessageBox.question(self,'Wing Builder','Export DXF or STL files now?')==W.QMessageBox.Yes:self.export_parts()
def launch():
    app = W.QApplication.instance()
    owns_app = app is None
    if owns_app:
        app = W.QApplication([])
    window = getattr(app, '_tair_window', None)
    if window is not None:
        window.showNormal()
        window.raise_()
        window.activateWindow()
        return
    if not agreement(first=True):
        return
    app.setStyle('Fusion')
    window = Window()
    window.setStyleSheet(WORKBENCH_STYLE)
    window.setAttribute(Q.Qt.WA_DeleteOnClose)
    app._tair_window = window
    window.destroyed.connect(lambda: setattr(app, '_tair_window', None))
    window.show()
    if owns_app:
        app.exec()
    elif Q.QThread.currentThread().loopLevel() == 0:
        # The kernel can retain QApplication after its event loop has stopped.
        loop = Q.QEventLoop()
        window.destroyed.connect(loop.quit)
        loop.exec()


if __name__ == '__main__':
    launch()
