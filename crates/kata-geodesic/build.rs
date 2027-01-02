use std::{env, path::PathBuf};

fn main() {
    // Not canonicalize(): on Windows it gives a path that the compiler cannot open.
    let root = env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let central = PathBuf::from(root).join("../../third_party/geometry-central");
    assert!(
        central.join("deps/happly/happly.h").exists(),
        "third_party/geometry-central/deps/happly is missing: run git submodule update --init --recursive"
    );
    println!("cargo:rerun-if-changed=cpp");
    println!("cargo:rerun-if-changed={}", central.join("src").display());
    // Debug builds of geometry-central are slow; the shim is always optimized.
    let out = cmake::Config::new("cpp")
        .define("GEOMETRY_CENTRAL_DIR", &central)
        .define("SUITESPARSE", "OFF")
        .profile("Release")
        .build_target("kata_geodesic")
        .build();
    let lib = out.join("build").join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=kata_geodesic");
    println!("cargo:rustc-link-lib=static=geometry-central");
}
