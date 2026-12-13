use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::thread::JoinHandle;

use serde::{Deserialize, Serialize};

use crate::Error;

const X264_MARK: &[u8] = b"x264 - core ";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub codec: String,
    pub preset: String,
    pub crf: u32,
    pub pix_fmt: String,
    pub threads: u32,
    pub color: String,
    pub scale_flags: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Build {
    pub ffmpeg: String,
    pub x264: Option<String>,
}

pub struct Encoder {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stderr: Option<JoinHandle<String>>,
    temp: PathBuf,
    out: PathBuf,
}

fn ffmpeg() -> Command {
    let mut command = Command::new("ffmpeg");
    command.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    command
}

fn missing(error: &std::io::Error) -> Error {
    match error.kind() {
        ErrorKind::NotFound => Error::Render("ffmpeg is not on PATH; the pixi environment provides it".into()),
        _ => Error::Render(format!("ffmpeg did not start: {error}")),
    }
}

fn first_line(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .lines()
        .next()
        .unwrap_or_default()
        .to_owned()
}

impl Encoder {
    pub fn start(out: &Path, size: [u32; 2], fps: u32, settings: &Settings, global: &[&str]) -> Result<Self, Error> {
        let name = out
            .file_name()
            .ok_or_else(|| Error::Input(format!("out {} names no file", out.display())))?;
        let temp = out.with_file_name(format!(".{}.partial", name.to_string_lossy()));
        let [width, height] = size;
        let Settings {
            codec,
            preset,
            crf,
            pix_fmt,
            threads,
            color,
            scale_flags,
        } = settings;
        let mut child = ffmpeg()
            .args(global)
            .arg("-y")
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args([
                "-video_size",
                &format!("{width}x{height}"),
                "-framerate",
                &fps.to_string(),
            ])
            .args(["-i", "pipe:0", "-an", "-vf"])
            .arg(format!(
                "scale=out_color_matrix={color}:out_range=tv:flags={scale_flags},format={pix_fmt}"
            ))
            .args(["-c:v", codec, "-preset", preset, "-crf", &crf.to_string()])
            .args([
                "-threads",
                &threads.to_string(),
                "-filter_threads",
                &threads.to_string(),
            ])
            .args([
                "-colorspace",
                color,
                "-color_primaries",
                color,
                "-color_trc",
                color,
                "-color_range",
                "tv",
            ])
            .args(["-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1"])
            .args(["-movflags", "+faststart", "-f", "mp4"])
            .arg(format!("file:{}", temp.display()))
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| missing(&error))?;
        let stdin = child.stdin.take();
        let mut stderr = child.stderr.take().expect("stderr is piped");
        let stderr = std::thread::spawn(move || {
            let mut message = String::new();
            stderr.read_to_string(&mut message).ok();
            message
        });
        Ok(Self {
            child: Some(child),
            stdin,
            stderr: Some(stderr),
            temp,
            out: out.to_path_buf(),
        })
    }

    fn abort(&mut self) -> String {
        self.stdin = None;
        if let Some(mut child) = self.child.take() {
            child.kill().ok();
            child.wait().ok();
        }
        let message = self
            .stderr
            .take()
            .and_then(|thread| thread.join().ok())
            .unwrap_or_default();
        std::fs::remove_file(&self.temp).ok();
        message.trim().to_owned()
    }

    pub fn write(&mut self, rgb: &[u8]) -> Result<(), Error> {
        let written = self.stdin.as_mut().map_or(Ok(()), |stdin| stdin.write_all(rgb));
        written.map_err(|error| Error::Render(format!("ffmpeg stopped reading frames: {error}: {}", self.abort())))
    }

    pub fn finish(mut self) -> Result<Build, Error> {
        self.stdin = None;
        let status = self
            .child
            .take()
            .expect("an encoder finishes once")
            .wait()
            .map_err(|error| Error::Render(format!("ffmpeg did not finish: {error}")))?;
        let message = self
            .stderr
            .take()
            .and_then(|thread| thread.join().ok())
            .unwrap_or_default();
        if !status.success() {
            std::fs::remove_file(&self.temp).ok();
            return Err(Error::Render(format!("ffmpeg failed: {}", message.trim())));
        }
        let io = |source| Error::Io {
            file: self.out.display().to_string(),
            source,
        };
        let bytes = std::fs::read(&self.temp).map_err(io)?;
        std::fs::rename(&self.temp, &self.out).map_err(io)?;
        let version = ffmpeg().arg("-version").output().map_err(|error| missing(&error))?;
        Ok(Build {
            ffmpeg: first_line(&version.stdout),
            x264: bytes
                .windows(X264_MARK.len())
                .position(|window| window == X264_MARK)
                .map(|at| first_line(&bytes[at + X264_MARK.len()..]))
                .and_then(|rest| rest.split(" - ").next().map(|core| format!("core {core}"))),
        })
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if self.child.is_some() {
            self.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTINGS: &str = r#"{"codec": "libx264", "preset": "medium", "crf": 18, "pix_fmt": "yuv420p", "threads": 1,
        "color": "bt709", "scale_flags": "bitexact+accurate_rnd+full_chroma_int"}"#;

    fn encode(dir: &Path, name: &str, global: &[&str]) -> Vec<u8> {
        let settings: Settings = serde_json::from_str(SETTINGS).expect("settings");
        let out = dir.join(name);
        let mut encoder = Encoder::start(&out, [32, 32], 12, &settings, global).expect("ffmpeg starts");
        for frame in 0..6u8 {
            let rgb: Vec<u8> = (0..=u8::MAX)
                .cycle()
                .map(|byte| byte.wrapping_mul(7).wrapping_add(frame * 31))
                .take(32 * 32 * 3)
                .collect();
            encoder.write(&rgb).expect("frames are taken");
        }
        let build = encoder.finish().expect("a clean finish");
        assert!(build.ffmpeg.starts_with("ffmpeg version"));
        assert!(build.x264.is_some_and(|core| core.starts_with("core ")));
        std::fs::read(out).expect("the video is there")
    }

    #[test]
    fn the_colour_conversion_does_not_depend_on_the_cpu_features() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            encode(dir.path(), "a.mp4", &[]),
            encode(dir.path(), "b.mp4", &["-cpuflags", "0"])
        );
    }

    #[test]
    fn a_failed_encode_leaves_nothing_behind() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut settings: Settings = serde_json::from_str(SETTINGS).expect("settings");
        settings.codec = "nonexistent".into();
        let out = dir.path().join("x.mp4");
        let mut encoder = Encoder::start(&out, [32, 32], 12, &settings, &[]).expect("ffmpeg starts");
        let message = loop {
            if let Err(Error::Render(message)) = encoder.write(&[0; 32 * 32 * 3]) {
                break message;
            }
        };
        assert!(message.contains("nonexistent"), "{message}");
        assert_eq!(std::fs::read_dir(dir.path()).expect("dir").count(), 0);
    }
}
