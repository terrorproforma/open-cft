# `transolver` — Physics-Attention Neural Operator (2D Grids & Full 3D Point Clouds)

Implements linear-complexity $O(N \cdot G)$ Physics-Attention (Wu et al., ICML 2024 / Transolver++), projecting arbitrary mesh cells or 3D points into $G$ learned physics slices (e.g., anode, ionization zone, magnetic cusp, Debye sheath, exit lip, plume), running global self-attention across slices, and deslicing back to every physical coordinate.

## Best Fit
- Stretched / cut-cell / curved-wall 2D-$(r,z)$ domains where uniform-grid assumptions break down.
- Native **full 3D** `(x, y, z)` unstructured meshes or particle/cell point clouds (`coord_dim=3`, `batch.point_inputs` + `batch.point_coords`) with zero voxelization overhead.
- Apples-to-apples shootout against `ufno-2d` on identical 2D GraPHIC grids (automatically reshapes back to `(B, C_out, H, W)` when given `grid_inputs`).

## Entrypoint
```python
from common.registry import build_method

# 2D grid or 2D point cloud
model_2d = build_method(
    "transolver",
    input_channels=11,
    output_channels=6,
    global_param_dim=6,
    num_objectives=6,
    coord_dim=2,
    hidden_dim=96,
    num_layers=4,
    num_heads=4,
    num_slices=32,
)

# Full 3D point cloud / unstructured 3D3V mesh
model_3d = build_method(
    "transolver",
    input_channels=12,
    output_channels=6,
    global_param_dim=6,
    num_objectives=6,
    coord_dim=3,
    hidden_dim=96,
    num_layers=4,
    num_heads=4,
    num_slices=32,
)
```
