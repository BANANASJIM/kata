//! Shared worker protocol. Little-endian u64 indices and binary64 coefficients.
use std::{
    io::{self, BufWriter, Write},
    process::{ChildStdin, Command, Stdio},
};

pub fn ids(out: &mut impl Write, values: impl IntoIterator<Item = usize>) -> io::Result<()> {
    for i in values {
        out.write_all(&(i as u64).to_le_bytes())?;
    }
    Ok(())
}

pub fn floats(out: &mut impl Write, values: impl IntoIterator<Item = f64>) -> io::Result<()> {
    for x in values {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

pub fn run(job: &str, write: impl FnOnce(&mut BufWriter<ChildStdin>) -> io::Result<()>) -> Result<Vec<u8>, String> {
    let path = std::env::var_os("KATA_TISSUE_CUDA")
        .or_else(|| option_env!("KATA_BUILT_TISSUE").map(Into::into))
        .ok_or("build the CUDA worker and set KATA_TISSUE_CUDA (see examples/anatomy/static)")?;
    let mut child = Command::new(path)
        .arg(job)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("KATA_TISSUE_CUDA: {e}"))?;
    let sent = write(&mut BufWriter::new(child.stdin.take().expect("piped input")));
    let output = child.wait_with_output().map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!(
            "CUDA worker {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    sent.map_err(|e| e.to_string())?;
    Ok(output.stdout)
}
