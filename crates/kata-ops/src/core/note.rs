use kata_model::{OpSpec, Ty};

use crate::spec::{op, param};

pub(super) const NOTE: OpSpec = op(
    "note",
    "Tell the person watching what you are working on. Each note is one step on their timeline, with the model as it is \
     now and the calls since the last note. Kata records models and calls by itself, so a note only says what they \
     cannot: the aim, a finding, a choice. It returns at once, and does nothing when nobody watches on this machine.",
    &[
        param("text", "one line, such as what you are trying now").of(Ty::Str),
        param("detail", "more text to show with the step").of(Ty::Str).keyword().optional(),
        param("images", "PNG or JPEG files to show with the step")
            .of(Ty::List(&Ty::File))
            .keyword()
            .optional(),
        param(
            "ask",
            "mark the note as a question for the person; they answer in your conversation, and your next note clears the mark",
        )
        .of(Ty::Bool)
        .keyword()
        .or("False"),
        param("done", "mark the task as finished").of(Ty::Bool).keyword().or("False"),
    ],
    &[],
)
.returns(Ty::Nothing)
.errors(&["invalid_input"])
.examples(&["kata.note('Thinning the deltoids, the shoulder cap reads too wide')"]);
