// Derives what the page shows from a session's events alone. Pure, so recorded samples test it.

export function append(sessions, batch) {
  for (const { session, writer, events } of batch) {
    if (!sessions.has(session)) sessions.set(session, new Map());
    const writers = sessions.get(session);
    if (!writers.has(writer)) writers.set(writer, []);
    writers.get(writer).push(...events);
  }
}

// One order for all writers. Each writer's own order holds even when the clock was set back.
function ordered(writers) {
  const all = [];
  for (const [writer, events] of writers) {
    let time = 0;
    events.forEach((event, index) => {
      time = Math.max(time, event.time);
      all.push({ ...event, time, id: `${writer}/${index}`, writer });
    });
  }
  return all.sort((a, b) => a.time - b.time);
}

const made = (call) => Boolean(call.output || call.unseen) && !call.dry && call.op !== "load";
// Reading a model is not a step in making it. A call still running is shown, whatever it turns out to be.
const matters = (call) =>
  call.ended === null || Boolean(call.output || call.unseen || call.image || call.error || call.args.uncomputed);

export function derive(id, writers) {
  const task = {
    id,
    name: "",
    agent: null,
    updated: 0,
    state: "working",
    steps: [],
    open: [],
    running: [],
    model: null,
    changed: [],
  };
  const calls = new Map();
  const saved = [];
  let loaded = null;
  let unsaved = [];
  for (const { id: event, type, time, data, writer } of ordered(writers)) {
    task.updated = Math.max(task.updated, time);
    if (type === "started") {
      task.agent ??= data.agent ?? null;
      task.name ||= data.label ?? "";
    } else if (type === "op.started") {
      const call = {
        id: event,
        op: data.op,
        args: data.args ?? {},
        inputs: data.inputs ?? [],
        started: time,
        ended: null,
      };
      calls.set(`${writer}/${data.call}`, call);
      task.open.push(call);
      unsaved.push(call);
    } else if (type === "op.ended") {
      const call = calls.get(`${writer}/${data.call}`);
      if (!call) continue;
      Object.assign(call, {
        ended: time,
        output: data.output ?? null,
        unseen: data.unseen ?? false,
        dry: data.dry ?? false,
        changed: data.changed ?? [],
        warnings: data.warnings ?? [],
        image: data.image ?? null,
        error: data.error ?? null,
      });
      if (call.output && call.op === "load") loaded = call.output;
      if (made(call)) {
        if (task.state === "done") task.state = "working";
        if (call.output && call.output !== task.model) {
          task.model = call.output;
          task.changed = call.changed;
        }
      }
      if (data.model) {
        saved.push({
          id: event,
          time,
          text: call.args.file ?? "",
          detail: "",
          images: [],
          model: data.model,
          asks: false,
          calls: unsaved,
        });
        unsaved = [];
      }
    } else if (type === "note") {
      task.steps.push({
        id: event,
        time,
        text: data.text,
        detail: data.detail ?? "",
        images: data.images ?? [],
        model: data.model ?? null,
        asks: data.state === "ask",
        calls: task.open,
      });
      task.open = [];
      task.state = { ask: "asking", done: "done" }[data.state] ?? "working";
    }
  }
  task.model ??= loaded;
  task.running = [...calls.values()].filter((call) => call.ended === null);
  if (!task.steps.length && saved.length) {
    task.steps = saved;
    task.open = unsaved;
  }
  task.open = task.open.filter(matters);
  task.steps.forEach((step, index) => {
    step.calls = step.calls.filter(matters);
    step.changed = [...new Set(step.calls.filter(made).flatMap((call) => call.changed))];
    step.before = task.steps[index - 1]?.model ?? null;
  });
  return task;
}

// The newest picture Kata made for what is on screen. Live, that reaches back to the last step.
export function pictured(task, step) {
  const shown = step ?? task.steps.at(-1);
  const calls = [...(shown?.calls ?? []), ...(step ? [] : task.open)];
  const image = calls.findLast((call) => call.image)?.image ?? null;
  return shown?.images.includes(image) ? null : image;
}

const ORDER = ["asking", "working", "done"];

export function group(tasks) {
  return ORDER.map((state) => ({
    state,
    tasks: tasks.filter((task) => task.state === state).sort((a, b) => b.updated - a.updated),
  }));
}

function plain(value) {
  if (value === null || typeof value !== "object") return String(value);
  if (Array.isArray(value)) return value.map(plain).join(", ");
  return leaves(value);
}

function leaves(value) {
  return Object.entries(value)
    .filter(([, inner]) => inner !== false && inner !== null)
    .map(([key, inner]) =>
      inner && typeof inner === "object" && !Array.isArray(inner) ? leaves(inner) : `${key} ${plain(inner)}`,
    )
    .join("  ");
}

// Where a call worked and the values it was given, the part a person can read.
export function explain(call) {
  const { path, ...rest } = call.args;
  return { where: path ?? "", values: leaves(rest) };
}
