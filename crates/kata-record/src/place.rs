//! Where a process records and which session it belongs to.
use std::env;
use std::path::{PathBuf, absolute};

use crate::{hash, now, tidy};

const ROOT_ENV: &str = "KATA_RECORD_ROOT";
const SESSION_ENV: &str = "KATA_RECORD_SESSION";
const LAYOUT: &str = "v1";

/// Agents that name their own session in the environment. Both are set when one runs inside the other, and nothing
/// says which is the inner one; Codex started by Claude Code is the usual case. `KATA_RECORD_SESSION` settles others.
const AGENTS: [(&str, &str); 3] = [
    ("codex", "CODEX_THREAD_ID"),
    ("codex", "CODEX_SESSION_ID"),
    ("claude-code", "CLAUDE_CODE_SESSION_ID"),
];

pub struct Place {
    /// Every session under the current layout.
    pub root: PathBuf,
    pub session: PathBuf,
    pub agent: Option<&'static str>,
    /// The last name of the working directory, never its full path.
    pub label: Option<String>,
}

fn set(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.is_empty())
}

/// None until a viewer has created the record directory on this machine.
pub fn find() -> Option<Place> {
    let home = kata_system::files::home_dir();
    let root = set(ROOT_ENV).map_or_else(
        || Some(home.as_ref()?.join(".local/share/kata-record")),
        |given| match given.strip_prefix("~/") {
            Some(rest) => Some(home.as_ref()?.join(rest)),
            None => Some(given.into()),
        },
    )?;
    // A script may change its directory later.
    let root = absolute(root).ok()?.join(LAYOUT);
    if !root.is_dir() {
        return None;
    }
    let directory = env::current_dir().ok();
    let found = AGENTS.iter().find_map(|(agent, name)| Some((*agent, set(name)?)));
    let agent = found.as_ref().map(|(agent, _)| *agent);
    let identity = set(SESSION_ENV).map_or_else(
        || match &found {
            Some((agent, id)) => format!("{agent}:{id}"),
            None => format!(
                "{}:{}",
                directory.as_deref().unwrap_or(&root).display(),
                now() / 86_400_000
            ),
        },
        |id| format!("session:{id}"),
    );
    Some(Place {
        session: root.join(&hash(identity.as_bytes())[..32]),
        root,
        agent,
        label: directory
            .map(|path| tidy::text(&path.to_string_lossy()))
            .filter(|name| !name.is_empty() && name != "~"),
    })
}
