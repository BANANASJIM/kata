use std::{env, path::PathBuf};

fn main() {
    // Not canonicalize(): on Windows it gives a path that the compiler cannot open.
    let root = env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let dem_bones = PathBuf::from(root).join("../../third_party/dem-bones");
    assert!(
        dem_bones.join("include/DemBones/DemBones.h").exists(),
        "third_party/dem-bones/include/DemBones/DemBones.h is missing: run git submodule update --init --recursive"
    );
    println!("cargo:rerun-if-changed=cpp");
    println!("cargo:rerun-if-changed={}", dem_bones.join("include").display());
    // Debug builds of Eigen/Dem Bones are slow; the shim is always optimized.
    let out = cmake::Config::new("cpp")
        .define("DEM_BONES_DIR", &dem_bones)
        .profile("Release")
        .build_target("kata_dembones")
        .build();
    let lib = out.join("build").join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=kata_dembones");
}
