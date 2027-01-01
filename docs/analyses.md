# What each analysis takes, gives and leaves out

Set an analysis up on the page, or describe it to your AI, which writes the part's `setup.json` (all keys: [CONTRACT.md](../CONTRACT.md)). Units are mm, N, MPa, seconds and degrees C; the page also shows inch units. Each result comes from a coarse and a finer mesh, and says how much the value changed between them. A setup that asks for something that is not built is refused with the reason, and nothing is run.

Textbook cases and differences: [README](../README.md#analyses), [every value](textbook-cases.md).

## Static

- **In:** a material from the library, or E, Poisson's ratio and yield strength. Supports: fixed or per direction, on a face, edge or point; remote couplings; springs; a support that moves. Loads: force, spread force, pressure, pressure growing with depth, bearing load, remote force and moment, own weight, centrifugal. Load cases, load steps and combinations.
- **Out:** safety factor against yield, largest von Mises stress and where, displacement, force and moment at each support, equilibrium check, your own probes, pictures, report, and the raw files (solver input, ParaView file, CSV tables).
- **Limits:** linear unless you switch on a nonlinear option below. A peak stress in a sharp inside corner or at a clamped edge does not settle as the mesh gets finer. You can leave such a zone out of the verdict, by a distance you choose or by 0.4 x the wall thickness; the report says what was left out.

## Contact, bolts and several bodies

- **In:** the solids of one STEP file, or up to 5 other STEP files exported in place, each body with its own material. Joints between them: bonded, contact (with friction), preloaded bolt, pin.
- **Out:** for every body its mass, largest stress, displacement, safety factor and pass or fail. For every joint its force and moment.
- **Checked by hand:** a bonded two-material bar (0.000 %), a pressed contact (1.2 % on the shortening), bolted plates (shear carried by friction, 0.2 %).
- **Limits:** contact is a stiff spring (penalty), and the contact stress swings from node to node. A bolt is an axial spring: it carries no shear by itself and has no thread or head contact. A STEP file with touching solids that the setup does not use stops the run and says so.

## Bolt and weld checks, own materials, brittle materials

- **In:** where the bolts or weld lines are, the bolt size and class, the weld size. Forces come from the supports or from a modelled bolt or pin. Your own material: its numbers, their source and date.
- **Out:** factors for bolt load, tension with shear, separation and slip, and for welds. For a modelled bolt also the pressure under head and nut, and whether the parts slide or come apart before the load you need. A failed joint fails the run. Cast iron and other brittle materials are judged on tensile and compressive strength.
- **Checked:** bolts and welds agree within 0.5 % with worked examples from Shigley, EN 1993-1-8, Sandia and NASA-STD-5020B (one rounded book value within 1 %).
- **Limits:** hand formulas, not a solid model of the joint. Not checked: bearing and tear-out at the hole, thread stripping, prying, bolt bending, fatigue, heat, and the parts beside a weld.

## Natural frequencies and buckling

- **In:** material with density, supports, the number of modes. For a preloaded part a static load first (spin, tension, compression, bolts, contact). For buckling the load, and optionally a second load that stays constant.
- **Out:** frequencies and mode shapes (a free part is allowed; its rigid motions are listed), or buckling factors: the number your load can be multiplied by.
- **Limits:** linear buckling of the ideal shape, so a real part with imperfections buckles earlier. A pressure keeps its direction instead of turning with the wall, so the factor of a tube under outside pressure can read up to a third too high; the result says so, and gives no pass below 4/3 of the factor you need. Contact is frozen in its preloaded state for frequencies. Contact, bolts, pins and remote loads are not allowed in buckling.

## Vibration: harmonic, random and shock

- **In:** damping, and one of: loads that swing as a sine or a shaking base, with a frequency range; a base acceleration spectrum (g²/Hz); a shock response spectrum (g) with SRSS, CQC, absolute sum or NRL combination.
- **Out:** harmonic: the largest stress, displacement and acceleration over the range. Random: RMS values, and the safety factor at 3 times the RMS stress (the factor is yours to set). Shock: combined peak values.
- **Limits:** built from the natural frequencies you ask for, so ask for enough modes; the run warns under 90 % effective mass. No principal stresses in random or shock. Shells are not supported. Random and shock shake the supports only.

## Heat and thermal stress

- **In:** conductivity; over time also specific heat and density; for stresses expansion. Fixed temperatures, convection to a fluid, heat flux, heat power, contact conductance between bodies. Optional: properties that change with temperature. Over time: the end time and step.
- **Out:** temperatures (with a limit you set as pass or fail), heat flux, and with thermal stress the stresses and safety factor, steady or at times during the run.
- **Limits:** no radiation. A contact with no conductance insulates. Over time, halve the time step and the error halves (first-order stepping). No bolts in thermal stress, and no shells in either.

## Plasticity, large deflection, rubber, orthotropic materials, motion over time

- **In:** a stress and plastic strain curve (many metals in the library have a calculated one), with isotropic or kinematic hardening. Large deflection on or off. Rubber as neo-Hookean, Mooney-Rivlin, Yeoh or Ogden with its constants. Orthotropic constants with their directions and, for a safety factor, the strength in each direction. For motion: end time, loads with curves, base acceleration and damping.
- **Out:** stress, strain, plastic strain (with a limit you set), permanent deformation after unloading, values over time.
- **Limits:**
  - These take much longer than a linear run: a time step on a mesh of 34,000 points takes about 2 s, so 600 steps take about 20 minutes. A run that cannot reach the full load stops and says how far it got.
  - A fibre material is judged by maximum stress and Tsai-Wu, with one direction per part. A stack of plies and peeling between them are not modelled.
  - Rubber gets no safety factor: hold the stresses against the maker's data. Read von Mises or an average, not one stress component at one point.
  - Kinematic hardening with a curve of more than two rows is approximate after the first cycle.
  - Fatigue cannot be combined with plasticity. Shells and topology optimization do not take these options.

## Fatigue

- **In:** a static setup with at least two load steps (the page makes them from one load that goes on and off, or pushes and pulls), the fatigue strength at your design life and the ultimate strength.
- **Out:** a Goodman factor per point and the lowest one.
- **Limits:** an estimate that is not validated against test data. No load spectrum and no cycle counting.

## Thin shells

- **In:** the faces of one skin of a sheet and its thickness, or a STEP surface body.
- **Out:** static (also with load steps), natural frequencies and buckling results.
- **Limits:** one constant thickness. No mating parts, fatigue, topology or size optimization on a shell.

## Tube frames, optimizers and manufacturing

- **Tube frames and trusses:** nodes, sections, members, supports and loads in; member forces, stresses, yield and buckling factors and reactions out. Beam theory only: joints, welds and local wall buckling are not checked.
- **Change the sizes:** searches the part's dimensions for the lightest one that still passes.
- **Cut material away** (topology optimization): removes material from a solid at a target volume, rebuilds a part that can be made, and solves it again. Linear static only, without own weight or rotation as a load.
- **3D-printed parts:** safety factor across the layers and the strongest print direction.
- **Manufacturing check and export:** checks the geometry against a manufacturing process; writes STEP, IGES, STL, 3MF, BREP, DXF and rebuild scripts.

## Changing the shape

You or your AI can move a flat face, change a round hole or the radius of a rounded edge. The AI can also write a build123d script that rebuilds the part. A script is accepted only when it matches your STEP file in volume, size and every face. The first script of a part waits for your yes. A script is a program with your rights: the check on its text is not a sandbox.
