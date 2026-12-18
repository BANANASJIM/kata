use std::{env, path::PathBuf};

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let vendored = |name: &str| {
        manifest
            .join("../../third_party")
            .join(name)
            .canonicalize()
            .unwrap_or_else(|_| panic!("third_party/{name} is missing: run git submodule update --init --recursive"))
    };
    let central = vendored("geometry-central");
    let eigen = vendored("stark/stark/extern/symx/extern/Eigen");
    assert!(
        central.join("deps/happly/happly.h").exists(),
        "third_party/geometry-central/deps/happly is missing: run git submodule update --init --recursive"
    );
    println!("cargo:rerun-if-changed=cpp");
    println!("cargo:rerun-if-changed={}", central.join("src").display());
    // Debug builds of geometry-central are slow; the shim is always optimized.
    let out = cmake::Config::new("cpp")
        .define("GEOMETRY_CENTRAL_DIR", &central)
        .define("EIGEN_DIR", &eigen)
        .define("SUITESPARSE", "OFF")
        .profile("Release")
        .build_target("kata_geodesic")
        .build();
    let lib = out.join("build").join("lib");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=kata_geodesic");
    println!("cargo:rustc-link-lib=static=geometry-central");
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => println!("cargo:rustc-link-lib=dylib=c++"),
        Ok("windows") => {}
        _ => println!("cargo:rustc-link-lib=dylib=stdc++"),
    }
}
