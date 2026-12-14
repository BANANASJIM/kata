# Static tissue from cross sections

Measure a star-shaped limb span using a reference skin and separate closed solids. Each source supplies its own axis, transverse direction and part names. Use corresponding start and end landmarks, in meters. The two section planes stay open on the skin. Crop away joints, clothing, gaps and branches before fitting. See [the standalone test](../../../tests/test_tissue_section.py) for complete synthetic inputs.

```python
import kata

fit = kata.tissue_fit(observations, target_path, sampling)
profile = fit["profile"]
cage = kata.tissue_mesh(kata.Character(), path, profile, settings)
solved = kata.tissue_solve(cage, path, {"from_mesh": True}, {"gravity": gravity})
equilibrium = solved.receipt["equilibrium"]
```

Each ring stores a transverse center, filtered core radii and a radial fat allowance. The prescribed fat thickness consumes part of the measured radius. Editing thickness later moves the outer boundary. Check the signed radial residuals, rays with multiple hits and sectors with no source. For faceted targets the optional `fair` request runs the same regularizer as `subd_fair` on the fitted control rings and moves each fully mobile ring center by its mean transverse shift and keeps the radial component of the remaining moves. Number controls in station order, then angular order. Protect the cut rims by omitting them from the selection. Compare curvature and distance separately.

The interior at each interval midpoint uses paired solid crossings, normalized to the outermost observed tissue in each sector. A material occupies a cell when it covers the radial midpoint. Rigid material takes priority over soft material. Within each class the first span wins, in source order then lexical part order. Gaps use the support material. The outer fat layer has one cell through its thickness. Keep the profile fixed when comparing radial resolutions. Inspect `missing`, component connectivity and volumes before using the interior. Axial fibers and bonded cells approximate bulk response. One reference pose cannot determine material stiffness, internal geometry or fat thickness uniquely.

`from_mesh` rebuilds the volume and pins from the preceding generator on replay. Preserve the solved cage GLB to revise either step. For an explicit snapshot pass `cage.receipt["system"]` and include `cage.receipt["pins"]` in the load. Such a snapshot stays fixed when the upstream profile changes. Shared rigid nodes appear once in the pins and list all owners in `shared_rigid`. Resolve them before driving structures independently. Scope skin IDs by specimen, part and subdivision level. Node indices address one discretization.

## GPU equilibrium

Build the optional worker at the repository root with a CUDA toolkit that supports the host compiler.

```sh
nvcc -O3 -arch=native --extended-lambda -std=c++17 crates/kata-anatomy/src/tissue/cuda/solve.cu -o .cache/tissue-cuda
export KATA_TISSUE_CUDA="$PWD/.cache/tissue-cuda"
```

The worker handles bonded volumes with a sampled shell. Patches and skin contacts use the host solver. Check `equilibrium.cuda` for the actual device and solver time. The host recomputes the energy, force residual, pin reactions and geometric checks on the returned state. Inspect both `progress.converged` and `geometry.valid` before evaluating the surface.
