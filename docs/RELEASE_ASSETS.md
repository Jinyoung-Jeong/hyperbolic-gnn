# Release assets

The public repository is kept small and readable. The primary datasets and
trained weights are supplied as separate release archives.

Download them from the [v0.1.0 release](https://github.com/Jinyoung-Jeong/hyperbolic-gnn/releases/tag/v0.1.0).

| Archive | Contents |
|---|---|
| `scalar_burgers_data.zip` | Scalar Burgers data for three graph seeds and KNN4/KNN6 |
| `scalar_primary_checkpoints.zip` | Six primary scalar models for the same six settings |
| `shallow_water_data.zip` | Shock-dominated shallow-water data for the six matched settings |
| `shallow_water_primary_checkpoints.zip` | Raw-edge, Geometry-organized, Geometry-organized + \|CFL\|, and matched MeshGraphNet-style checkpoints |

The archives cover the primary L4 comparisons: 36 scalar and 24 shallow-water
checkpoints. Training-seed robustness and auxiliary scalar controls are
provided as numerical summaries; their additional checkpoints are not included
in this compact release. The cross-graph evaluation reuses the released
Geometry checkpoints and needs no additional trained weights.

Each archive has a SHA-256 checksum in `SHA256SUMS.txt`. Downloaded archives
can be verified and extracted directly into the repository with:

```bash
python scripts/extract_release_assets.py --archive-dir downloads
```

Place the four ZIP files and `SHA256SUMS.txt` in `downloads/` first. The script
verifies all archive checksums and removes only their outer staging directory
when extracting, so `data/` and `checkpoints/` land at the repository root.
Existing files are accepted only when their bytes are identical.
