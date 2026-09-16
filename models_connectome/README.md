# Structural connectome extension

Adds a structural-only branch without modifying preprocessing, `common.py`, `config.json`, or the SC-FC PLS scripts.

- `09_build_structural_longitudinal.py`: every valid structural visit, FC-independent cohorts and baseline reference.
- `10_build_regional_damage.py`: regional strength and damage; positive damage = loss.
- `11_build_cascade_exposure.py`: complete-3-wave cross-lag exposure table using leave-one-edge-out neighbour damage.
- `12_network_diagnostics.py`: candidate fixed-baseline backbones (10–50%), density, giant component, components, normalized algebraic connectivity.
- `14_fit_cascade.R`: BAM cascade model and structural resilience = predicted damage − observed damage.

Percolation attack analyses should only be run after reviewing the backbone diagnostics; no density is selected automatically.
