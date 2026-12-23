# TAIR · طائر

**Toolkit for Aircraft Integration & Rapid-prototyping**

TAIR is developed for civil, research and educational purposes. This is a statement of intent, not a condition of the licence.

TAIR is a Python desktop workbench for conceptual aircraft design. It connects constraint sizing, parametric geometry, aerodynamic analysis, performance, linear stability, and wing rib and spar layout in one saved project. The name *TAIR* means *flyer* in Arabic.

## Quick start

From the repository root, install the dependencies and launch the PySide6 application. The published integration audit used Python 3.12 and AeroSandbox 4.2.10 on Linux.

```bash
python -m pip install -r requirements.txt
python TAIR.py
```

1. Select **Example** to open the bundled [DemoTwin project](Results/DemoTwin/DemoTwin.tair), or **New** to start with blank design inputs.
2. For a new project, enter the required Sizing inputs, define the aircraft and control surfaces in CAD, and review the remaining module inputs. In Wing Builder, enter the rib count, spar dimensions, and manufacturing settings.
3. Select **Calculate** for the current module and any missing prerequisites, or **Run All** to execute the six modules in order. Review the **Results** and **Details** tabs. Use **Help → Quick Start** for the in-app walkthrough.
4. Use **Save** or **Save As** to keep the `.tair` project, CAD JSON, and generated module results together in a project-named folder. After a successful wing build, **DXF / STL** exports individual ribs or a combined nested layout.

## Modules, assumptions, and validation

The evidence below distinguishes **engineering benchmarks** on selected Workbench models from **TAIR integration verification** on specific projects. References identify the relevant theory or method. Aircraft-specific prediction accuracy, structural substantiation, and certification remain outside the tested scope.

### 1. Sizing

- **Assumptions.** A preliminary matching chart combines enabled constraints in wing loading and thrust-to-weight or power-to-weight. Stall and landing can bound wing loading. The calculation accepts a known takeoff mass or estimates mass using empirical coefficients and mission assumptions.
- **Validation.** Earlier Workbench sizing density checks at 0, 11, and 20 km matched the standard atmosphere within 0.00160% at those three points. In DemoTwin, the 900 kg input produced a wing-area target of 15.2258785 m², which matched the CAD and Aero reference areas.
- **Limitations.** High-lift coefficients, runway assumptions, propulsion lapse, and mass correlations depend on the aircraft and operating conditions. The density and area checks cover specific subcalculations and handoffs.
- **References.** Workbench report §7.25, TAIR paper §§3.1 and 4, and the [U.S. Standard Atmosphere, 1976][atmosphere] and [Marchman][marchman] for engineering background.

### 2. CAD

- **Assumptions.** The parametric wing uses span stations with piecewise-linear planform geometry. **Match sizing** scales main-wing station distances and chords to meet the target area while preserving aspect ratio. The default mass-properties estimate distributes takeoff mass at uniform effective density across the modelled volume. Longitudinal and vertical CG and the three diagonal inertias can be overridden.
- **Validation.** DemoTwin matched the target area. An adapter check with a 10% area increase produced 16.748466 m², an 11.575307 m span, and an unchanged aspect ratio of 8.
- **Limitations.** Main-wing scaling leaves other component dimensions and placements as entered. The default CG and inertia exclude equipment placement, fuel movement, and detailed mass distribution.
- **References.** TAIR paper §§3.1–3.2 and 4 for the TAIR implementation and evidence. [Hahn (2013)][hahn] provides conceptual parametric modelling context.

### 3. Aerodynamics

- **Assumptions.** AeroSandbox AeroBuildup supplies integrated coefficients and finite-difference derivatives. The vortex-lattice method (VLM) provides lifting-surface panel loads. The quadratic polar passed to Performance uses the computed lift and a separate drag series combining friction, pressure, and VLM induced drag.
- **Validation.** The earlier Workbench VLM test gave `|CL| ≤ 5.98 × 10⁻¹⁶` for a symmetric rectangular wing at zero incidence over three panel counts. DemoTwin ran at 35 and 55 m/s with four incidences each. Its 55 m/s drag fit had an RMS residual of 0.001612 in drag coefficient against the retained computed samples.
- **Limitations.** The symmetry check covers zero lift in one geometry. The fit residual measures agreement with calculated points. The panel model is intended for attached flow, with separated flow, stall, and strong compressibility outside the demonstrated scope.
- **References.** Workbench report §7.3, TAIR paper §§3.3 and 4, [Sharpe (2021)][sharpe], [AeroSandbox source][aerosandbox], and [Lamar (1976)][lamar].

### 4. Performance

- **Assumptions.** Preliminary takeoff, landing, climb, ceiling, cruise, turn, manoeuvre, and mission estimates combine the selected aerodynamic configuration's parabolic polar with the specified weight, engine model, atmosphere, and analysis settings. The steady level-turn calculation assumes coordinated flight at the entered bank angle.
- **Validation.** Earlier Workbench checks compared standard-atmosphere density at three altitudes and recovered the analytical maximum lift-to-drag ratio of 15.8114 for a prescribed polar. DemoTwin gave a turn rate of 5.898°/s and a radius of 534.276 m at 55 m/s and 30° bank, consistent with the coordinated level-turn equations.
- **Limitations.** Ground-roll and mission estimates depend on friction, lift and drag inputs, propulsion assumptions, and the chosen configuration. The turn calculation checks kinematics and leaves installed-power feasibility to separate assessment.
- **References.** Workbench report §7.4, TAIR paper §3.4, [Marchman][marchman], and the [U.S. Standard Atmosphere, 1976][atmosphere].

### 5. Stability

- **Assumptions.** Separate small-disturbance longitudinal and lateral models use aerodynamic derivatives at a selected speed and incidence and the supplied mass properties. The stick-fixed neutral point is computed from the lift and pitching-moment slopes about a consistent datum. The displayed quarter-MAC aerodynamic center is a separate wing reference.
- **Validation.** The DemoTwin audit checked that selected condition data, derivatives, and CAD inertias reached Stability. The run returned two four-state models and 12 transfer functions. At 55 m/s and −4°, it reported a neutral point at 0.30855 MAC and a static margin of −0.07275 MAC for that input set.
- **Limitations.** Selecting an Aero point leaves force and moment equilibrium to a separate trim assessment. Static margins and modes depend on the CG, inertia, derivative quality, and control assignments. The integration audit supplies no flight-test correlation for the modes.
- **References.** TAIR paper §§3.5 and 4, [Etkin and Reid][etkin], and [MIT 16.333, Lecture 2][mit-stability].

### 6. Wing Builder

- **Assumptions.** The integrated path uses the centered, mirrored main-wing geometry from CAD and requires explicit NACA four-digit station airfoils. It interpolates the CAD stations and local sections, places ribs and spars, and applies selected cuts. CAD-linked flap clearance uses the editable 1.5 mm default when blank.
- **Validation.** An earlier Workbench geometry check found the sampled NACA 0012 rib thickness ratio within 0.029% of nominal. DemoTwin produced five ribs and eight spar segments. A separate Cedar Trainer project created from blank completed all six modules and generated nine ribs and two spars across eight bays, with control-surface cuts on six ribs. The regression check confirmed that the rib positions followed the CAD sweep and dihedral offsets, and the combined DXF and STL exports reopened.
- **Limitations.** The models define geometry and nested layouts. Aerodynamic loads do not drive spar sizing in this release. Strength, stiffness, fatigue, joint fit, manufacturing tolerances, and manufacturing readiness require separate assessment.
- **References.** Workbench report §6, TAIR paper §§3.6 and 4, Cedar Trainer regression case, and [Abbott, von Doenhoff, and Stivers (1945)][naca824] for NACA airfoil geometry.

## Project evidence

- Mostafa Elsalamony and Ayman Abdallah, *TAIR — An Integrated Aircraft Design Workflow from Constraint Sizing to Wing Prototyping*, December 2026. Sections 3 and 4 document the module methods and the DemoTwin integration audit.
- *Detailed Verification of Aircraft Workbench Engineering Models and Case Studies*, technical report, 1 December 2026. Earlier engineering benchmark evidence cited above.
- The DemoTwin audit also exercised independent case selection, result invalidation, save/reopen under a different working root, and an injected CAD-input failure. The Cedar Trainer regression extended this coverage to a project built from blank.

## Licence

TAIR is free software under the [GNU General Public License, version 3](LICENSE) (GPL-3.0-only). You may use, study, change and share it. If you distribute TAIR or a changed version of it, you must do so under the same licence and provide the source code. TAIR comes with no warranty.

The plain-flap profile-drag data in `Modules/aero_vlm.py` comes from [FAST-GA](https://github.com/supaero-aircraft-design/FAST-GA) (GPL-3.0), which digitized Roskam, *Airplane Design*, Part VI, figure 4.44.

## How to cite

Mostafa Elsalamony and Ayman Abdallah, *TAIR — An Integrated Aircraft Design Workflow from Constraint Sizing to Wing Prototyping*, December 2026. See [CITATION.cff](CITATION.cff).

## Feedback and contributions

We welcome bug reports, validation cases, ideas and improvements. Please open an issue in this repository, or write to mostafa.elsalamony@kfupm.edu.sa. For a bug, include your operating system, your Python version and the `.tair` project if you can share it. For a validation case, include the reference data and its source.

[atmosphere]: https://ntrs.nasa.gov/citations/19770009539 "NOAA, NASA and U.S. Air Force, U.S. Standard Atmosphere, 1976"
[marchman]: https://vtechworks.lib.vt.edu/items/a9bd021c-4dfa-45c7-b3cd-33722b87265d "J. F. Marchman III, Aerodynamics and Aircraft Performance, 3rd ed., Virginia Tech Publishing, 2021"
[hahn]: https://ntrs.nasa.gov/citations/20130003320 "A. S. Hahn, Open Vehicle Sketch Pad Aircraft Modeling Strategies, AIAA 2013-0331, 2013"
[sharpe]: https://hdl.handle.net/1721.1/140023 "P. D. Sharpe, AeroSandbox: A Differentiable Framework for Aircraft Design Optimization, MIT S.M. thesis, 2021"
[aerosandbox]: https://github.com/peterdsharpe/AeroSandbox
[lamar]: https://ntrs.nasa.gov/citations/19760021081 "J. E. Lamar, Minimum Trim Drag Design for Interfering Lifting Surfaces Using Vortex-Lattice Methodology, 1976"
[etkin]: https://www.wiley.com/en-gb/shop/general-introductory-mechanical-engineering/dynamics-of-flight-stability-and-control-3rd-edition-p-9780471034186 "B. Etkin and L. D. Reid, Dynamics of Flight: Stability and Control, 3rd ed., Wiley, ISBN 978-0-471-03418-6"
[mit-stability]: https://ocw.mit.edu/courses/16-333-aircraft-stability-and-control-fall-2004/resources/lecture_2/
[naca824]: https://ntrs.nasa.gov/citations/19930090976 "I. H. Abbott, A. E. von Doenhoff, and L. S. Stivers Jr., Summary of Airfoil Data, NACA Report 824, 1945"
