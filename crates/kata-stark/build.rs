use sha2::{Digest, Sha256};
use std::{
    fmt::Write,
    path::{Path, PathBuf},
    process::Command,
};

fn energies_stamp() -> String {
    let digest = Sha256::new()
        .chain_update(include_bytes!("cpp/energies.cpp"))
        .chain_update([0])
        .chain_update(include_bytes!("cpp/energies.h"))
        .chain_update([0])
        .chain_update(include_bytes!("cpp/hinges.cpp"))
        .chain_update([0])
        .chain_update(include_bytes!("cpp/slides.cpp"))
        .chain_update([0])
        .chain_update(include_bytes!("cpp/slides.h"))
        .chain_update([0])
        .chain_update(include_bytes!("cpp/main.cpp"))
        .chain_update([0])
        .chain_update(include_bytes!("cpp/protocol.h"))
        .chain_update([0])
        .chain_update(include_bytes!("cpp/protocol.cpp"))
        .finalize();
    let mut stamp = String::new();
    for byte in digest {
        let _ = write!(stamp, "{byte:02x}");
    }
    stamp
}

fn vendored(name: &str) -> PathBuf {
    // Not canonicalize(): on Windows it gives a path that the compiler cannot open.
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../third_party")
        .join(name);
    assert!(
        path.is_dir(),
        "third_party/{name} is missing: run git submodule update --init"
    );
    path
}

fn main() {
    let stark = vendored("stark");
    println!("cargo:rerun-if-changed=cpp");
    println!("cargo:rustc-env=KATA_STARK_ENERGIES_STAMP={}", energies_stamp());
    println!("cargo:rerun-if-changed={}", stark.join("stark").display());
    let head = Command::new("git")
        .arg("-C")
        .arg(&stark)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("git is needed to record the Stark version");
    let commit = String::from_utf8(head.stdout).expect("git prints the commit as text");
    let commit = commit.trim();
    assert!(
        head.status.success() && !commit.is_empty(),
        "git cannot name the commit of third_party/stark: {}",
        String::from_utf8_lossy(&head.stderr)
    );
    println!("cargo:rustc-env=KATA_STARK_COMMIT={commit}");
    #[cfg(feature = "helper")]
    build_helper(&stark, commit);
}

/// The build fails where Stark does not compile: a Kata that cannot simulate is a choice, not an accident.
#[cfg(feature = "helper")]
fn build_helper(stark: &Path, commit: &str) {
    // Cargo shows this only if the build fails.
    eprintln!("If Stark does not compile here, build Kata without it: add --no-default-features.");
    // Debug builds of Stark are too slow to solve anything; the helper is always optimized.
    let out = cmake::Config::new("cpp")
        .define("STARK_DIR", stark)
        .define("TIGHT_INCLUSION_DIR", vendored("tight-inclusion"))
        .define("SPDLOG_DIR", vendored("spdlog"))
        .define("KATA_STARK_COMMIT", commit)
        .profile("Release")
        .build();
    println!(
        "cargo:rustc-env=KATA_STARK_HELPER={}",
        out.join("bin").join("kata-stark").display()
    );
}
