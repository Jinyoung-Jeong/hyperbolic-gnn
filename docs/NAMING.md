# Paper terminology and checkpoint compatibility

Public commands and documentation use the terminology in the manuscript.
Historical identifiers are retained only when loading the original trained
weights.

## Scalar Burgers

| Public identifier | Paper label | Historical checkpoint identifier |
|---|---|---|
| `raw_no_cfl` | Raw-edge (no CFL) | `field_only` |
| `raw_abs_cfl` | Raw-edge + \|CFL\| | `field_abs_cfl` |
| `geometry_no_cfl` | Geometry-organized (no CFL) | `primitive_edge` |
| `geometry_abs_cfl` | Geometry-organized + \|CFL\| | `primitive_abs_cfl` |
| `flux_no_cfl` | Flux-organized (no CFL) | `flux_ingredient` |
| `flux_abs_cfl` | Flux-organized + \|CFL\| | `flux_abs_cfl` |

## Shallow-water system

| Public identifier | Paper label | Historical checkpoint identifier |
|---|---|---|
| `mgn_style` | matched MeshGraphNet-style baseline | `mgn_style` |
| `raw_no_cfl` | Raw-edge (no CFL) | `field_only` |
| `raw_abs_cfl` | Raw-edge + wave-family \|CFL\| | `field_abscfl` |
| `geometry_no_cfl` | Geometry-organized (no CFL) | `geo_edge` |
| `geometry_abs_cfl` | Geometry-organized + wave-family \|CFL\| | `geo_abscfl` |
| `flux_no_cfl` | Flux-organized (no CFL) | `flux_diag` |
| `flux_abs_cfl` | Flux-organized + wave-family \|CFL\| | `flux_abscfl` |

The compatibility mapping changes only configuration labels. It does not
rename learned parameters or alter numerical operations, so the released
checkpoints remain loadable without conversion.
