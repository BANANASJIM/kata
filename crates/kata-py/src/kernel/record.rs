use std::collections::HashMap;
use std::sync::{
    LazyLock, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};

use kata_model::PartTree;
use kata_record::{Call, Note, Outcome, Picture};
use pyo3::prelude::*;

use super::{Parts, from_python, input};

static CALLS: LazyLock<Mutex<HashMap<u64, Call>>> = LazyLock::new(Mutex::default);

fn tree(parts: Parts) -> PyResult<PartTree> {
    let mut tree = PartTree::default();
    for (path, mesh) in parts {
        tree.parts
            .insert(path.replace('/', ".").parse().map_err(input)?, mesh.0);
    }
    Ok(tree)
}

#[pyfunction]
pub(super) fn kernel_record_active() -> bool {
    kata_record::active()
}

#[pyfunction]
pub(super) fn kernel_record_began(op: &str, inputs: Vec<Parts>, args: &Bound<'_, PyAny>) -> PyResult<Option<u64>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let trees = inputs.into_iter().map(tree).collect::<PyResult<Vec<_>>>()?;
    let refs = trees.iter().collect::<Vec<_>>();
    Ok(kata_record::began(op, &refs, from_python(args, "args")?).map(|call| {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        CALLS.lock().unwrap_or_else(PoisonError::into_inner).insert(id, call);
        id
    }))
}

#[pyfunction(signature=(handle, output, *, saved, dry, changed, warnings, png, error))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_record_ended(
    handle: u64,
    output: Option<Parts>,
    saved: bool,
    dry: bool,
    changed: Vec<String>,
    warnings: Vec<String>,
    png: Option<Vec<u8>>,
    error: Option<String>,
) -> PyResult<()> {
    let call = CALLS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&handle)
        .ok_or_else(|| input("unknown recording handle"))?;
    call.ended(Outcome {
        output: output.map(tree).transpose()?,
        saved,
        dry,
        changed,
        warnings,
        image: png.map(Picture::png),
        error,
    });
    Ok(())
}

#[pyfunction(signature=(text, *, detail, images, ask, done))]
pub(super) fn kernel_record_note(
    text: String,
    detail: Option<String>,
    images: Vec<String>,
    ask: bool,
    done: bool,
) -> PyResult<()> {
    let mut note = Note::default().marked(ask, done);
    note.text = text;
    note.detail = detail;
    for file in images {
        note.attach(std::fs::read(file)?).map_err(input)?;
    }
    kata_record::note(note);
    Ok(())
}
