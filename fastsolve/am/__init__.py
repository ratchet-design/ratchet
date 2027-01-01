"""fastsolve.am: metal AM (powder bed) distortion tool on the native fastsolve inherent-strain solver.

STL -> layered voxel C3D10 build mesh (baseplate, layers, overhang supports) -> *INHERENT STRAIN deck with a
FSEIG001 sidecar -> fastsolve.exe (strain-free layer birth, cut-off) -> as-built / cut-off distortion, inherent
strain calibration from cantilever coupons, and iterative pre-warp compensation of the STL.

Units: mm, MPa, N. Strain order [exx, eyy, ezz, exy, eyz, ezx], tensor shear.
CLI: python -m fastsolve.am {slice, solve, calibrate, compensate} ...
"""
from .stl import STLMesh, read_stl, write_stl, make_box_stl, make_l_bracket_stl, make_cantilever_stl, \
    make_sloped_wall_stl, is_watertight
from .mesher import AMMesh, voxelize, voxelize_and_mesh, mesh_from_voxels, verify_positive_jacobians, \
    select_321_nodes, grid_of
from .deck_gen import MaterialPreset, MATERIALS, get_material, write_fseig, rotate_strain_xy, generate_am_deck, \
    DeckInfo, resolve_layer_strains, write_fsmesh, read_fsmesh, validate_plastic_curve, parse_plastic_curve
from .runner import AMResult, find_fastsolve_exe, run_fastsolve_am, export_vtk, export_summary_json, default_threads, \
    resolve_write_steps, FastsolveBatch, open_batch
from .calibrate import CantileverSpec, build_cantilever_mesh, extract_cantilever_profile, CalibrationResult, \
    calibrate_inherent_strain, simulate_cantilever_profile
from .compensate import interpolate_displacement_to_stl, CompensationResult, compensate_stl

__all__ = [
    "STLMesh", "read_stl", "write_stl", "make_box_stl", "make_l_bracket_stl", "make_cantilever_stl",
    "make_sloped_wall_stl", "is_watertight",
    "AMMesh", "voxelize", "voxelize_and_mesh", "mesh_from_voxels", "verify_positive_jacobians", "select_321_nodes",
    "grid_of",
    "MaterialPreset", "MATERIALS", "get_material", "write_fseig", "rotate_strain_xy", "generate_am_deck", "DeckInfo",
    "resolve_layer_strains", "write_fsmesh", "read_fsmesh", "validate_plastic_curve", "parse_plastic_curve",
    "AMResult", "find_fastsolve_exe", "run_fastsolve_am", "export_vtk", "export_summary_json", "default_threads",
    "resolve_write_steps", "FastsolveBatch", "open_batch",
    "CantileverSpec", "build_cantilever_mesh", "extract_cantilever_profile", "CalibrationResult",
    "calibrate_inherent_strain", "simulate_cantilever_profile",
    "interpolate_displacement_to_stl", "CompensationResult", "compensate_stl",
]
