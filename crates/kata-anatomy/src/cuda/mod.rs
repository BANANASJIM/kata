//! Shared worker protocol. Little-endian u64 indices and binary64 coefficients.
pub mod triangles;
use std::{
    io::{self, BufWriter, Write},
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
};

pub fn ids(out: &mut impl Write, values: impl IntoIterator<Item = usize>) -> io::Result<()> {
    for i in values {
        out.write_all(&(i as u64).to_le_bytes())?;
    }
    Ok(())
}

pub fn write_singles<'a>(out: &mut impl Write, values: impl IntoIterator<Item = &'a f32>) -> io::Result<()> {
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()
}

pub fn floats(out: &mut impl Write, values: impl IntoIterator<Item = f64>) -> io::Result<()> {
    for x in values {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(bundled_cuda)]
fn unpack() -> io::Result<tempfile::TempPath> {
    let mut worker = tempfile::Builder::new()
        .suffix(std::env::consts::EXE_SUFFIX)
        .tempfile()?;
    worker.write_all(include_bytes!(concat!(env!("OUT_DIR"), "/tissue-cuda")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        worker
            .as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o700))?;
    }
    // Close the writable handle before exec.
    Ok(worker.into_temp_path())
}

fn spawn(path: &Path, job: &str) -> io::Result<Child> {
    Command::new(path)
        .arg(job)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
}

pub fn run(job: &str, write: impl FnOnce(&mut BufWriter<ChildStdin>) -> io::Result<()>) -> Result<Vec<u8>, String> {
    #[cfg(bundled_cuda)]
    let worker;
    let mut child = if let Some(path) = std::env::var_os("KATA_TISSUE_CUDA") {
        spawn(Path::new(&path), job).map_err(|e| format!("KATA_TISSUE_CUDA: {e}"))?
    } else {
        #[cfg(not(bundled_cuda))]
        return Err("build the CUDA worker and set KATA_TISSUE_CUDA (see examples/anatomy/static)".into());
        #[cfg(bundled_cuda)]
        {
            worker = unpack().map_err(|e| format!("unpack CUDA worker: {e}"))?;
            spawn(&worker, job).map_err(|e| format!("bundled CUDA worker: {e}"))?
        }
    };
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

pub fn response(result: &[u8]) -> Result<(String, &[u8]), String> {
    let mut rows = result.splitn(2, |b| *b == b'\n');
    let device = String::from_utf8_lossy(rows.next().expect("first split")).into_owned();
    Ok((device, rows.next().ok_or("missing CUDA response")?))
}

pub fn doubles(data: &[u8], count: usize) -> Result<Vec<f64>, String> {
    let (values, rest) = data.as_chunks::<8>();
    if !rest.is_empty() || values.len() != count {
        return Err("invalid CUDA anatomy response size".into());
    }
    let rows: Vec<_> = values.iter().copied().map(f64::from_le_bytes).collect();
    if rows.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite anatomy solution".into());
    }
    Ok(rows)
}

pub fn singles(data: &[u8], count: usize) -> Result<Vec<f32>, String> {
    let (values, rest) = data.as_chunks::<4>();
    if !rest.is_empty() || values.len() != count {
        return Err("invalid CUDA float32 response size".into());
    }
    let rows: Vec<_> = values.iter().copied().map(f32::from_le_bytes).collect();
    if rows.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite CUDA float32 response".into());
    }
    Ok(rows)
}
