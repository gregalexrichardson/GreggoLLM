use std::{env, process::Command};
fn main() {
    let out = env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-changed=update.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let cuda = env::var("CUDA_HOME").unwrap_or("/opt/cuda".into());
    assert!(Command::new(format!("{cuda}/bin/nvcc"))
        .args([
            "-O3",
            "-arch=sm_60",
            "--compiler-options",
            "-fPIC",
            "--lib",
            "update.cu",
            "-o"
        ])
        .arg(format!("{out}/libupdate.a"))
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search={out}");
    println!("cargo:rustc-link-search={cuda}/lib64");
    println!("cargo:rustc-link-lib=static=update");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
