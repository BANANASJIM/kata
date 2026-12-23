//! Groove depth of every welded seam along the shell.

use crate::spec::CanopySpec;

fn validate_flute_values(vals: &[f64], label: &str) -> Result<(), String> {
    if vals.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    for &v in vals {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!("{label} values must be finite and in [0, 1], got {v}"));
        }
    }
    Ok(())
}

/// One longitudinal depth profile per seam, in seam order.
pub fn resolve_seam_flute_profiles(spec: &CanopySpec, n_seams: usize) -> Result<Vec<Vec<f64>>, String> {
    if !spec.flute_depth.is_finite() || !(0.0..=1.0).contains(&spec.flute_depth) {
        return Err("flute_depth must be finite and in [0, 1]".into());
    }
    if let Some(per) = &spec.flute_depth_per_seam {
        if per.len() != n_seams {
            return Err(format!(
                "flute_depth per-seam sequence length {} must match seam count {n_seams}",
                per.len()
            ));
        }
        for (i, prof) in per.iter().enumerate() {
            validate_flute_values(prof, &format!("flute_depth[{i}]"))?;
        }
        return Ok(per.clone());
    }
    let default_prof = if let Some(prof) = &spec.flute_depth_profile {
        validate_flute_values(prof, "flute_depth profile")?;
        prof.clone()
    } else {
        vec![spec.flute_depth]
    };
    if let Some(overrides) = &spec.flute_depth_overrides {
        let mut profiles = vec![default_prof; n_seams];
        for (&seam_i, prof) in overrides {
            if seam_i >= n_seams {
                return Err(format!(
                    "flute_depth seam index {seam_i} out of range for {n_seams} seam(s)"
                ));
            }
            validate_flute_values(prof, &format!("flute_depth[{seam_i}]"))?;
            profiles[seam_i].clone_from(prof);
        }
        return Ok(profiles);
    }
    if let Some(vals) = &spec.flute_depth_values {
        validate_flute_values(vals, "flute_depth")?;
        if vals.len() == n_seams {
            return Ok(vals.iter().map(|&v| vec![v]).collect());
        }
        return Ok(vec![vals.clone(); n_seams]);
    }
    Ok(vec![default_prof; n_seams])
}
