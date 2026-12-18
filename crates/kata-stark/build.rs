use std::{env, path::PathBuf, process::Command};

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    let stark = manifest
        .join("../../third_party/stark")
        .canonicalize()
        .expect("Stark is missing: run git submodule update --init");
    println!("cargo:rerun-if-changed=cpp");
    println!("cargo:rerun-if-changed={}", stark.join("stark").display());
    let head = Command::new("git")
        .arg("-C")
        .arg(&stark)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("git is needed to record the Stark version");
    let commit = String::from_utf8(head.stdout).expect("git prints the commit as text");
    let commit = commit.trim();
    println!("cargo:rustc-env=KATA_STARK_COMMIT={commit}");
    // Debug builds of Stark are too slow to solve anything; the helper is always optimized.
    let out = cmake::Config::new("cpp")
        .define("STARK_DIR", &stark)
        .define("KATA_STARK_COMMIT", commit)
        .profile("Release")
        .build();
    println!(
        "cargo:rustc-env=KATA_STARK_HELPER={}",
        out.join("bin").join("kata-stark").display()
    );
}
