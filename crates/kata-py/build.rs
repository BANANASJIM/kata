use sha2::{Digest, Sha256};
use std::fmt::Write;

fn main() {
    const SURFACE: &str = "../../python/kata/_kata.pyi";
    println!("cargo:rerun-if-changed={SURFACE}");
    let stub = std::fs::read_to_string(SURFACE).expect("Python binding declarations");
    let mut fingerprint = String::new();
    for byte in Sha256::digest(stub.replace("\r\n", "\n")) {
        write!(fingerprint, "{byte:02x}").expect("write into string");
    }
    println!("cargo:rustc-env=ABI_FINGERPRINT={fingerprint}");
}
