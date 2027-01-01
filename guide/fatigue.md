# Fatigue (loads that repeat)

Add to a static setup with at least two `steps` (the states of one load cycle, for example push and pull, or the directions of a turning load):

`"fatigue": {"steps": ["push", "pull"], "Sf_MPa": 97, "Sut_MPa": 310, "sf_required": 1.2}`

- `steps`: the steps of one cycle, default all. A load that goes on and off needs a step with `"loads": []`.
- `Sf_MPa`: the fully reversed fatigue strength at the design life, already corrected for surface, size, reliability and so on. Work it out with hand_calc `steel_fatigue` or `sn_fatigue`, tell the user which life and corrections you used, and ask when you do not know the life. `Sut_MPa`: the ultimate strength (list_materials).
- `sf_required`: default 1.0.
- At every point the engine takes the stress swing (half the von Mises stress of the difference of two steps) and the mean stress (von Mises, half way between them) of every pair of steps and gives the lowest Goodman safety factor of them (a mean stress in compression counts less, in pure compression 0). Points in `criteria.exclude` are left out.
- Refine the notch where the crack would start (chapter `mesh`): fatigue lives on the local peak.
- Not with shells, nor with an analysis other than static.
- Not covered: welds, corrosion, a mixture of cycle sizes.
