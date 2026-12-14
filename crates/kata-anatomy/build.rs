use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(bundled_cuda)");
    println!("cargo:rerun-if-changed=src/tissue/cuda");
    println!("cargo:rerun-if-changed=src/cuda");
    let worker = PathBuf::from(env::var_os("OUT_DIR").expect("cargo output")).join("tissue-cuda");
    let status = Command::new("nvcc")
        .args([
            "-O3",
            "-arch=native",
            "--extended-lambda",
            "-std=c++17",
            "src/cuda/worker.cu",
            "-lcublas",
            "-o",
        ])
        .arg(&worker)
        .status();
    if let Ok(result) = status {
        assert!(result.success(), "failed to build the CUDA anatomy worker");
        println!("cargo:rustc-cfg=bundled_cuda");
    }
}
