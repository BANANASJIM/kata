use kata_lib::{gltf, import};
use serde_json::{Value, json};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error("{}", .0.message)]
    Problem(Box<Problem>),
    #[error("{0}")]
    Bundled(String),
    #[error("{0}")]
    Gltf(#[from] gltf::Error),
    #[error("{file}: {source}")]
    Io { file: String, source: std::io::Error },
    #[error("{0}")]
    Render(String),
}

/// An error as data: what went wrong, where, what would have been valid, and what to try.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct Problem {
    pub code: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

/// Every error code an op can give, with what it means.
pub const ERRORS: &[(&str, &str)] = &[
    (
        "invalid_input",
        "a value has the wrong shape, type or range; the message says which and what is valid",
    ),
    ("unknown_part", "no part at that path; expected lists the parts"),
    (
        "unknown_name",
        "a material, image, control, expression, recipe or profile the character or bundle lacks",
    ),
    (
        "unknown_measure",
        "a measure the body set does not define; expected lists the measures",
    ),
    (
        "in_use",
        "refused while something still refers to it; remove or replace the user first",
    ),
    (
        "bundled_data",
        "a bundled asset failed to parse; a bug in Kata, not in the call",
    ),
    ("io", "a file could not be read or written"),
    ("gltf", "a file is not valid glTF"),
    (
        "solver_unavailable",
        "the soft-body solver cannot run here: its helper program or a C++ compiler is missing",
    ),
    (
        "solver_failed",
        "the soft-body solver stopped; the message carries its last output",
    ),
    (
        "render",
        "rendering failed: no usable Vulkan adapter, or image encoding",
    ),
    (
        "gpu",
        "the GPU work behind the call could not run: Kata needs a hardware Vulkan GPU; the message says what failed",
    ),
];

impl From<kata_gpu::Error> for Error {
    fn from(error: kata_gpu::Error) -> Self {
        Self::Problem(Box::new(Problem {
            code: "gpu",
            message: error.0,
            ..Problem::default()
        }))
    }
}

impl From<kata_kernel::PoseError> for Error {
    fn from(error: kata_kernel::PoseError) -> Self {
        match error {
            kata_kernel::PoseError::Gpu(error) => error.into(),
            other => Self::Input(other.to_string()),
        }
    }
}

impl Error {
    /// A name that is not there, with the names that are.
    pub fn unknown<S: AsRef<str>>(
        code: &'static str,
        name: &str,
        known: impl IntoIterator<Item = S>,
        message: String,
    ) -> Self {
        let known: Vec<String> = known.into_iter().map(|name| name.as_ref().to_owned()).collect();
        let suggestion =
            kata_model::closest(name, known.iter().map(String::as_str)).map(|close| format!("did you mean {close}?"));
        Self::Problem(Box::new(Problem {
            code,
            message,
            target: Some(name.to_owned()),
            expected: Some(json!(known)),
            actual: Some(json!(name)),
            suggestion,
        }))
    }

    /// Supply a call the agent can make without guessing more input.
    #[must_use]
    pub fn suggest(self, call: impl Into<String>) -> Self {
        match self {
            Self::Input(_) => Self::Problem(Box::new(Problem {
                suggestion: Some(call.into()),
                ..self.problem()
            })),
            Self::Problem(mut problem) => {
                problem.suggestion.get_or_insert_with(|| call.into());
                Self::Problem(problem)
            }
            other => other,
        }
    }

    /// Any error in the structured form.
    #[must_use]
    pub fn problem(&self) -> Problem {
        let plain = |code| Problem {
            code,
            message: self.to_string(),
            ..Problem::default()
        };
        match self {
            Self::Problem(problem) => (**problem).clone(),
            Self::Input(_) => plain("invalid_input"),
            Self::Bundled(_) => plain("bundled_data"),
            Self::Gltf(_) => plain("gltf"),
            Self::Io { .. } => plain("io"),
            Self::Render(_) => plain("render"),
        }
    }
}

pub fn input(error: impl std::fmt::Display) -> Error {
    Error::Input(error.to_string())
}

impl From<import::Error> for Error {
    fn from(error: import::Error) -> Self {
        match error {
            import::Error::Gltf(error) => Self::Gltf(error),
            error => Self::Input(error.to_string()),
        }
    }
}

impl From<kata_view::Error> for Error {
    fn from(error: kata_view::Error) -> Self {
        match error {
            kata_view::Error::Png(_) | kata_view::Error::Gpu(_) | kata_view::Error::Pipeline(_) => {
                Self::Render(error.to_string())
            }
            kata_view::Error::Shading { ref name, ref known } => {
                Self::unknown("unknown_name", name, known.split(", "), error.to_string())
            }
            _ => Self::Input(error.to_string()),
        }
    }
}

impl From<kata_export::Error> for Error {
    fn from(error: kata_export::Error) -> Self {
        match error {
            kata_export::Error::Input(message) => Self::Input(message),
            kata_export::Error::Gltf(error) => Self::Gltf(error),
            kata_export::Error::Gpu(error) => error.into(),
        }
    }
}
