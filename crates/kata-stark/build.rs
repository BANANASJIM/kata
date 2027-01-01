use sha2::{Digest, Sha256};
use std::{env, fmt::Write, path::PathBuf, process::Command};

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

fn main() {
    // canonicalize() adds a verbatim Windows prefix that CMake passes to MSVC as a broken path.
    let third_party = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../third_party");
    let vendored = |name: &str| {
        let path = third_party.join(name);
        assert!(
            path.is_dir(),
            "third_party/{name} is missing: run git submodule update --init"
        );
        path
    };
    let stark = vendored("stark");
    println!("cargo:rerun-if-changed=cpp");
    println!("cargo:rustc-env=KATA_STARK_ENERGIES_STAMP={}", energies_stamp());
    println!("cargo:rerun-if-changed={}", stark.join("stark").display());
    let (tight, spdlog) = (vendored("tight-inclusion"), vendored("spdlog"));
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
        .define("TIGHT_INCLUSION_DIR", &tight)
        .define("SPDLOG_DIR", &spdlog)
        .define("KATA_STARK_COMMIT", commit)
        .profile("Release")
        .build();
    println!(
        "cargo:rustc-env=KATA_STARK_HELPER={}",
        out.join("bin")
            .join("kata-stark")
            .with_extension(env::consts::EXE_EXTENSION)
            .display()
    );
}
