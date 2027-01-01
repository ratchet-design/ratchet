// The words engineers and other programs use for what this page calls something else, for "Find any setting". By kind, so that a gap shows:
// every kind of row, every analysis, every field and every place has its line. The first word of a line counts most. Phrases stand as they are typed.
export const ADD = {
  // supports
  fixed: 'fixture encastre clamped built-in fixed geometry fixed support anchor hold weld to ground',
  displacement: 'roller slider sliding support roller/slider symmetry plane frictionless support prescribed displacement constraint simply supported',
  cylindrical: 'hinge fixed hinge pinned pin bearing support shaft axle journal cylindrical support pivot',
  remote_disp: 'remote displacement rigid link rigid connector rbe2 rbe3 kinematic coupling multipoint',
  spring: 'spring connector elastic support elastic foundation spring stiffness rubber mount bushing compliant ground',
  // loads
  force: 'force distributed load line load surface traction shear tension compression axial pull push weight on it',
  pressure: 'pressure load surface traction vacuum internal pressure external wind snow',
  bearing: 'bearing load pin shaft lug',
  moment: 'torque bending moment twist couple torsion',
  remote_force: 'remote force remote load offset eccentric load point load lever',
  gravity: 'gravity standard earth gravity self weight self-weight dead load body force acceleration deceleration g-load inertia crash braking',
  rotational: 'centrifugal rotation angular velocity rotating rotor spin speed body force',
  depth: 'hydrostatic pressure water liquid tank fluid depth',
  moved: 'enforced displacement prescribed displacement settlement misalignment',
  step: 'load step load case step combination',
  shake: 'base excitation base motion acceleration vibration ground motion',
  // heat
  heat: 'temperature boundary condition prescribed temperature hot cold',
  film: 'convection film coefficient heat transfer coefficient htc cooling air fan ambient temperature',
  flux: 'heat flux heat flow thermal load watts heat input',
  heatgen: 'heat generation internal heat power dissipation volumetric heat source',
  // connections
  bonded: 'bonded contact component interaction global contact tied contact tie glue adhesive weld solder braze join',
  contact: 'friction coefficient of friction touch slide press frictional contact frictionless contact no penetration contact set contact region component interaction global contact gap clearance',
  bolt: 'screw bolt connector bolt pretension pretension preload bolt torque tighten torque fastener stud nut washer head diameter',
  pin: 'dowel pin connector bearing connector hinge joint shaft pivot rivet revolute',
};
export const ANALYSIS = {
  static: 'linear static structural strength stress analysis elastic',
  fatigue: 'cyclic load s-n curve sn curve life endurance limit cycles goodman alternating stress',
  buckle: 'critical load stability euler column linear buckling eigenvalue buckling load factor',
  nonlinear: 'plasticity plastic nonlinear material elastoplastic permanent set limit load collapse hardening',
  modal: 'eigenfrequency modal mode shape eigenvalue resonance vibration natural frequency',
  harmonic: 'frequency response harmonic sine sweep steady state dynamics vibration resonance amplitude',
  random: 'psd power spectral density random vibration grms launch noise',
  shock: 'response spectrum shock srs seismic earthquake half-sine pulse impact drop',
  thermal: 'heat transfer thermal conduction steady state heat transient heat temperature distribution',
  thermalstress: 'thermal expansion thermomechanical coupled thermal warping heat stress',
  transient: 'dynamic time history transient dynamics implicit dynamics pulse impulse',
};
export const FIELD = {
  'material.E_MPa': "young's modulus elastic modulus modulus of elasticity e-modulus", 'material.nu': "poisson's ratio nu", 'material.yield_MPa': 'yield strength yield stress proof stress rp02 elastic limit', 'material.Sut_MPa': 'ultimate tensile strength uts tensile strength rm',
  'material.density_t_mm3': 'density specific gravity mass', 'material.conductivity_W_mK': 'thermal conductivity k', 'material.expansion_per_K': 'coefficient of thermal expansion cte alpha', 'material.specific_heat_J_kgK': 'specific heat capacity cp',
  'material.plastic_curve': 'stress-strain curve true stress hardening curve plastic', 'material.hardening': 'isotropic kinematic hardening bauschinger', 'material.brittle': 'brittle ceramic cast iron', 'material.warm': 'temperature dependent properties',
  'mesh.size_mm': 'mesh size element size seed grid finer coarser', 'mesh.refine': 'mesh refinement finer', 'mesh.auto': 'mesh adaptive refinement automatic', 'mesh.curvature_pts': 'mesh curvature refinement hole circle', 'convergence.tol_pct': 'mesh convergence grid independence tolerance',
  'criteria.sf_required': 'factor of safety fos safety factor stress tool margin allowable stress design factor target limit pass', 'criteria.move_max': 'displacement limit deflection limit sag stiffness maximum displacement', 'criteria.exclude': 'singularity ignore hide singular peak zone', 'criteria.keep_away': 'frequency separation resonance margin', 'criteria.T_max_C': 'maximum temperature limit', 'criteria.buckle_required': 'buckling safety factor critical load factor', 'criteria.plastic_strain_max': 'plastic strain limit',
  'nonlinear.plasticity': 'plasticity plastic elastoplastic permanent bend', 'nonlinear.large_deflection': 'geometric nonlinearity nonlinear geometry nlgeom large displacement large deformation large deflection', 'nonlinear.max_increments': 'substeps increments iterations',
  'fatigue.Sf_MPa': 'endurance limit fatigue strength fatigue limit s-n curve sn curve', 'fatigue.sf_required': 'fatigue safety factor',
  'shell.thickness_mm': 'shell thickness midsurface sheet metal plate', 'damping.ratio': 'damping ratio zeta critical damping q factor', modes: 'number of modes modes frequencies', buckle: 'number of modes buckling modes', preload: 'prestress preload prestressed modal', 'harmonic.f_min_Hz': 'frequency range', 'harmonic.f_max_Hz': 'frequency range', 'random.psd_g2_Hz': 'psd power spectral density', 'shock.spectrum_g': 'response spectrum srs', 'shock.combine': 'srss cqc mode combination',
  'time.dt_s': 'time step increment size', 'time.end_s': 'end time total time duration', 'time.outputs': 'output frequency saved steps', timed: 'transient heat time dependent', 'thermal.reference_C': 'reference temperature zero strain temperature', 'thermal.initial_C': 'initial temperature start temperature',
  head_mm: 'washer head diameter bearing area ring under bolt head', nut_mm: 'washer nut diameter bearing area ring under nut', threaded: 'tapped hole blind hole thread engagement', class: 'bolt strength property class grade 8.8 10.9 12.9', coupling: 'rigid deformable behavior rbe2 rbe3', 'fdm.build_dir': 'layer direction print orientation build direction', 'fdm.z_strength_MPa': 'layer adhesion interlayer strength between layers',
  friction: 'coefficient of friction friction coefficient mu slip grip', stiffness: 'contact stiffness penalty', tol_mm: 'pinball tolerance', preload_N: 'bolt pretension pretension clamp load bolt preload tension tighten torque', p_MPa: 'pressure bar psi', rpm: 'angular velocity rotational speed spin', h_W_m2K: 'film coefficient heat transfer coefficient htc convection', sink_C: 'ambient temperature bulk temperature fluid temperature', vector: 'force size direction components', dofs: 'degrees of freedom dof free fixed directions slide roller', phase_deg: 'phase angle', course: 'amplitude curve ramp load history',
};
export const PLACE = {
  support: 'support boundary condition fixture constraint restraint', load: 'load boundary condition external load',
  weld: 'edge weld spot weld welded seam fillet weld throat', bolt: 'bolted joint screw tighten bolt torque vdi 2230 fastener', quantity: 'quantity amount how many', order: 'price cost quote buy shop', shop: 'general tolerance iso 2768 surface finish roughness ra thread tapped hole fit h7 note drawing', files: 'export download step drawing pdf dxf zip',
  reactions: 'reaction force force reaction moment reaction list result force reactions support force free body', topo: 'topology optimization generative design lighter lighten lightweight reduce weight cut holes design insight',
  mesh: 'mesh control apply create mesh quality sizing body sizing element size', finer: 'face sizing edge sizing local mesh control refinement', sheet: 'shell shell thickness midsurface surface model sheet metal plate', selection: 'named selection group of faces component', cases: 'load case manager load cases step controls', analysis: 'analysis settings study properties new study simulation type', material: 'apply applied edit material properties', layers: 'print layers fdm 3d printed layer direction orientation', own: 'custom material new material engineering data library',
  check: 'solve run run this study run analysis calculate update', chart: 'chart graph plot curve diagram dimension design study parameters parametric', cut: 'slice inside clip clipping plane force through the cut result force', wire: 'wireframe element edges mesh plot', look: 'dark mode light mode theme appearance',
  scale: 'color map colour scale color scale legend range chart options minimum maximum min max annotation from to ends', above: 'iso clipping capped isosurface iso surface threshold', lowest: 'min annotation minimum', bend: 'deformation scale deformed shape true scale scale factor exaggerate undeformed', point: 'probe result stress probe value at a point', face: 'surface average mean stress list selected on the whole face csv', edge: 'edge plot path plot along the edge csv graph',
};
export const RESULT = {
  stress: 'von mises stress equivalent stress result plot show contour', sf: 'factor of safety fos margin result plot show', ux: 'directional deformation displacement x', uy: 'directional deformation displacement y', uz: 'directional deformation displacement z', umag: 'displacement deflection deformation deformed shape total result plot show', s1: 'principal stress maximum principal tension', T: 'temperature distribution temperature plot', peeq: 'plastic strain equivalent plastic strain peeq', contact: 'contact pressure', amag: 'acceleration response',
};
// What engineers look for and Ratchet does not do. A plain no saves the search for another word.
export const LACKS = {
  Radiation: 'emissivity thermal radiation stefan boltzmann view factor', 'Fluid flow': 'cfd flow velocity drag lift turbulence', 'Crash, explicit dynamics': 'explicit dynamics crash drop test', Creep: 'creep relaxation viscoelastic', 'Crack growth': 'fracture mechanics crack stress intensity j-integral', 'Cyclic symmetry': 'cyclic symmetry sector periodic', 'Inertia relief': 'inertia relief free free', 'Weak springs': 'soft spring weak springs stabilize', 'Submodel': 'submodeling cut boundary', 'Mass from a point': 'remote mass point mass distributed mass lumped', 'Support that only pushes': 'compression only support', 'Stress split into membrane and bending': 'linearized stress linearization membrane', 'Contact that never lifts off': 'no separation', 'Rigid part': 'rigid body', Infill: 'infill pattern percent', 'Own axes': 'coordinate system local axes', 'Exploded view': 'explode', 'Save a video': 'save video avi mp4 animation export',
};
// Words of other programs that mean one entry, whatever else has them in its name
export const MEANS = { study: 'Choose the analysis', run: 'Check', solve: 'Check', step: 'Add: Another load case', 'load step': 'Add: Another load case', 'load case': 'Load cases', 'load cases': 'Load cases', theme: 'Light or dark', material: 'Material', 'deformed shape': 'Size of the bend', 'mesh control': 'Mesh', sizing: 'Mesh', min: 'Colour scale', max: 'Colour scale', minimum: 'Colour scale', maximum: 'Colour scale' };
