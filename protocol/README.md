# Record format, version 1

Kata's front ends write what they do as files; a viewer reads them. The two sides share this format and nothing else: no code, no server, no lock. `event.schema.json` defines every field. This page gives the rules a schema cannot.

```text
<root>/v1/<session>/
  events/<writer>.jsonl   one file per process, only appended to
  models/<sha256>.gltf    one manifest per version of the model
  data/<sha256>.bin       one file per part, shared by every version that kept it
  images/<sha256>.<ext>
```

- **Root**: `KATA_RECORD_ROOT`, or `~/.local/share/kata-record`. A process records only if `v1` exists when it makes its first call. The viewer creates it.
- **Session**: the first of `KATA_RECORD_SESSION`, the agent's own session ID, or the working directory and the day, hashed. A task on the page is a session.
- **Events**: one JSON object per line, written whole. A last line without a newline is a write that never finished; ignore it. `call` pairs `op.started` with `op.ended` within one file. A call that never ends was cut off or is still running, and nothing says which.
- **Models**: glTF 2.0 with only what a picture needs. `extras.kata` on a node gives the part's `path` and `layer`. The file name is the manifest's hash, so calls that change nothing to see return the version they were given, and a saved model loaded by another process is recognised.
- **Order of writing**: data, manifest, event. A version named by an event can still be missing: the disk was nearly full, or it was pruned.
- **Keeping up**: every call is recorded, but not every result. When a newer result comes before the last one is written, the older call says `unseen` and names no version. Results that a note or a save shows are kept, down to the newest eight that wait.
- **Not computed**: recording runs no step. `args.uncomputed` names the slots without a value in the character a call was given, opened or saved. `changed` then includes the slots that may differ. A character opened or saved that way is recorded as an empty model. If its values are computed while it is still the newest, an `evaluate` call records the model.
- **Failures**: a file that cannot be written leaves its event without that field. Recording goes on, and the script is told once.
- **Pruning** is the writers' work: above 10 GB, the session idle longest gives up its oldest models and pictures first, then the next, down to 9 GB. What a note shows, what a save wrote, and the model a note by each writer would show are never pruned, even if they alone exceed that. That model is the newest one it made, or the last it loaded when it made none. `<root>/v1/budget` holds how many bytes all may still write before that is due, and the one process that then prunes locks `<root>/v1/clearing`. Both are for writers only.
- **Not recorded**: folders of absolute paths, user names, environment values, command lines, raw session IDs, recipes. Long arrays appear by size. A note is the agent's own text and is kept as written.
- **Changes**: add optional fields and event types. Readers ignore what they do not know. Anything else needs a new `v2` directory.
