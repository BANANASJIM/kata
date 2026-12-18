# Body inputs for rig fitting

A static delivery can stop at the first block. Rig fitting needs the same material surface in every sample. Keep game references outside this delivery.

## A pose

- Supply the character in each pose. Identify the model revision, surface path (for example `body.skin`) and subdivision level. Model units are metres, +X to character left, +Y up, +Z forward.
- Read each part's `point_ids` and `face_ids` as unsigned 64-bit integers. Polygon IDs follow `polygon_sizes`. Preserve point identity across poses including all seam copies. The rig consumes the refined surface. To change topology or subdivision, resample the whole set.
- Read `c.skeleton.names`, parent indices and `kata.world_matrices(c)` together. Matrices map local column vectors into model space. Keep the bind frame including the orientation of every axis. Mark missing anatomical landmarks, joints and zones as unknown.
- The scapula glides over any triangle mesh the caller passes as `rig_pose`'s `glide` (`positions`, `indices`), for example the body's rib cage parts. Identify any artificial caps and whether the surface is a proxy. A fit to this patch tracks bind offsets only.

## When the shoulder is available

- For each side record the sternoclavicular, acromioclavicular and glenohumeral centres in the same model frame. Record their source and uncertainty. The independent chain uses `clavicle.L`, `scapula.L`, `upper_arm.L` at these pivots, with `.R` for the other side. A nominal joint position alone does not establish a centre.
- Provide medial and inferior blade landmarks or a costal surface patch on the scapula. Give attachment zones as the rigid target or part path, element IDs and kind (fixed attachment, tangential slide or contact). Specify which mesh the IDs address. Carry offsets in metres.
- For each pose supply a distinct name, control values, the actual joint frames and the skin in model space. Include the bind pose. Keep failed states separately for diagnosis.
- Join by material point ID before passing positions to `skin_fit` in bind vertex order. Verify identical polygon connectivity and matching seam positions. Use joint turns that reproduce the supplied frames. Reserve entire planes before fitting. Recompute weights and pre-skin corrective offsets for each export bind pose.
