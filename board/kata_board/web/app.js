// The page: what the person picked, and the parts of the screen that follow from it.
import { append, derive, explain, group, pictured } from "./fold.js";
import { make, patch, write } from "./patch.js";
import { createViewer } from "./viewer.js";

const STATES = { asking: "Needs input", working: "Working", done: "Done" };
const AGENTS = { codex: "Codex", "claude-code": "Claude Code" };
const LOOKS = { shown: "faint", faint: "hidden", hidden: "shown" };
const STEP_MS = 1800;
const $ = (id) => document.getElementById(id);
const [through, clarity] = $("through").querySelectorAll("input");
const [enabled, depth] = $("cut").querySelectorAll("input");

const sessions = new Map();
const viewer = start();
let tasks = [];
let ready = false;
let offline = false;
let picked = null; // task id
let step = null; // id of the step on screen, null while following the live model
let held = false;
let player = null;
let unfolded = null; // whether the person wants the calls open, null until they say

// Without a graphics context the tasks and notes still read.
function start() {
  try {
    return createViewer($("view"));
  } catch {
    return null;
  }
}

function ago(time) {
  const minutes = Math.floor((Date.now() - time) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  if (minutes < 1440) return `${Math.floor(minutes / 60)}h ago`;
  return `${Math.floor(minutes / 1440)}d ago`;
}

const clock = (time) => new Date(time).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
const task = () => tasks.find(({ id }) => id === picked);
const at = () => task()?.steps.findIndex(({ id }) => id === step) ?? -1;
const address = (id, kind, name) => `/record/${id}/${kind}/${name}`;

function title(one) {
  return one.steps.at(-1)?.text || one.open.at(-1)?.op || one.name || "No activity yet";
}

function drawTasks() {
  const items = [];
  for (const { state, tasks: list } of group(tasks)) {
    if (!list.length) continue;
    items.push({
      key: state,
      create: () => make("h2", state),
      fill: (element) => write(element, `${STATES[state]} ${list.length}`),
    });
    for (const one of list)
      items.push({ key: one.id, create: () => card(one.id), fill: (element) => fillCard(element, one) });
  }
  patch($("tasks"), items);
}

function card(id) {
  const button = make("button");
  button.type = "button";
  button.append(make("strong"), make("span"), make("time"));
  button.onclick = () => pick(id);
  return button;
}

function fillCard(button, one) {
  const [said, who, when] = button.children;
  button.className = `task ${one.state}`;
  button.ariaCurrent = String(one.id === picked);
  write(said, title(one));
  write(who, [AGENTS[one.agent] ?? one.agent, one.name].filter(Boolean).join(", "));
  write(when, ago(one.updated));
}

function drawCall(call) {
  const { where, values } = explain(call);
  const item = make("li", call.error ? "failed" : call.dry ? "dry" : "");
  const head = make("div", "call");
  head.append(make("b", "", call.op), make("span", "", where), make("em"));
  item.append(head);
  if (values) item.append(make("p", "values", values));
  if (call.changed?.length) {
    const more = call.changed.length > 4 ? ` and ${call.changed.length - 4} more` : "";
    const maybe = call.args.uncomputed ? "may have changed: " : "";
    item.append(make("p", "changed", maybe + call.changed.slice(0, 4).join(", ") + more));
  }
  for (const warning of call.warnings ?? []) item.append(make("p", "warning", warning));
  if (call.error) item.append(make("p", "warning", call.error));
  if (call.image) item.append(picture(call.image));
  return item;
}

function took(call) {
  if (call.ended === null) return `running, ${Math.round((Date.now() - call.started) / 1000)}s`;
  return `${call.dry ? "dry run " : ""}${clock(call.started)}`;
}

function picture(name) {
  const button = make("button", "picture");
  button.type = "button";
  const image = make("img");
  image.src = address(picked, "images", name);
  image.alt = "Enlarge image";
  image.loading = "lazy";
  button.append(image);
  button.onclick = () => {
    $("picture").firstElementChild.src = image.src;
    $("picture").showModal();
  };
  return button;
}

function drawSaid(shown) {
  const said = make("article", shown.asks ? "asks" : "");
  said.append(make("time", "", clock(shown.time)), make("p", "said", shown.text));
  if (shown.detail) said.append(make("p", "detail", shown.detail));
  said.append(...shown.images.map(picture));
  return said;
}

function drawMade(image) {
  const made = make("figure", "made");
  made.append(make("figcaption", "quiet", "Latest Kata render"), picture(image));
  return made;
}

function drawCalls() {
  const details = make("details", "calls");
  const summary = make("summary");
  summary.onclick = () => {
    unfolded = !details.open;
  };
  details.append(summary, make("ol"));
  return details;
}

function fillCalls(details, calls, open) {
  details.open = unfolded ?? open;
  write(details.firstElementChild, `${calls.length} Kata ${calls.length === 1 ? "call" : "calls"}`);
  patch(
    details.lastElementChild,
    calls
      .slice(-200)
      .reverse()
      .map((call) => ({
        key: `${call.id} ${call.ended !== null}`,
        create: () => drawCall(call),
        fill: (item) => write(item.querySelector("em"), took(call)),
      })),
  );
}

function drawNow() {
  const one = task();
  if (!one) return patch($("now"), []);
  const live = step === null;
  const shown = live ? one.steps.at(-1) : one.steps[at()];
  const fresh = live && one.open.length > 0;
  const calls = fresh ? one.open : (shown?.calls ?? []);
  const image = pictured(one, live ? null : shown);
  const items = [];
  if (shown) items.push({ key: shown.id, create: () => drawSaid(shown) });
  if (image) items.push({ key: image, create: () => drawMade(image) });
  if (calls.length) {
    items.push({ key: `${one.id} calls`, create: drawCalls, fill: (details) => fillCalls(details, calls, fresh) });
  } else if (!shown) items.push({ key: "quiet", create: () => make("p", "quiet", "No operations yet.") });
  patch($("now"), items);
}

let centred = "";

function drawSteps() {
  const list = $("steps");
  const steps = task()?.steps ?? [];
  const following = list.scrollLeft + list.clientWidth >= list.scrollWidth - 24;
  patch(
    list,
    steps.map((each) => ({
      key: each.id,
      create: () => {
        const item = make("li");
        const button = make("button", each.asks ? "asks" : "");
        button.type = "button";
        button.append(make("time", "", clock(each.time)), make("span", "", each.text));
        button.onclick = () => {
          stop();
          go(each.id);
        };
        item.append(button);
        return item;
      },
      fill: (item) => {
        item.firstElementChild.ariaCurrent = String(each.id === step);
      },
    })),
  );
  $("live").ariaPressed = String(step === null);
  write($("play"), player ? "Pause" : "Play");
  $("play").disabled = steps.length < 2;
  // Only a choice moves the timeline; new steps move it when its end was in view.
  const choice = `${picked} ${step}`;
  if (step === null && (following || choice !== centred)) list.scrollLeft = list.scrollWidth;
  else if (choice !== centred) {
    const item = list.children[at()];
    if (item) list.scrollLeft = item.offsetLeft - list.offsetLeft - (list.clientWidth - item.offsetWidth) / 2;
  }
  centred = choice;
}

let names = [];

function drawLayers() {
  $("tools").hidden = false;
  through.checked = names.some((name) => viewer.layer(name) === "faint");
  clarity.disabled = !through.checked;
  patch(
    $("layers"),
    names.map((name) => ({
      key: name,
      create: () => {
        const button = make("button", "", name);
        button.type = "button";
        button.onclick = () => {
          viewer.setLayer(name, LOOKS[viewer.layer(name)]);
          drawLayers();
        };
        return button;
      },
      fill: (button) => {
        const look = viewer.layer(name);
        button.className = look;
        button.title = `${name}: ${look} (click for ${LOOKS[look]})`;
        button.ariaLabel = button.title;
      },
    })),
  );
}

let drawn = "";
let trouble = "";

function drawStatus(text = trouble) {
  trouble = text;
  write($("status"), offline ? "Disconnected from board server. Reconnecting." : trouble);
}

function emptyView(text) {
  viewer.clear();
  $("tools").hidden = true;
  drawStatus(text);
}

async function drawModel() {
  if (!viewer) return drawStatus("3D is unavailable in this browser; other content still works.");
  const one = task();
  const shown = step === null ? null : one?.steps[at()];
  const before = shown ? shown.before : one?.steps.at(-1)?.model;
  const version = held && before ? before : shown ? shown.model : one?.model;
  $("before").disabled = !before || before === (shown ? shown.model : one?.model);
  const key = `${picked}/${version}`;
  if (key === drawn) return;
  drawn = key;
  if (!version) {
    if (shown) return emptyView("No model was saved for this step.");
    return emptyView(one ? "No model for this task yet." : "Ready. Models appear here when an agent runs Kata.");
  }
  try {
    const changed = held ? [] : (shown ?? one).changed;
    const found = await viewer.show(address(one.id, "models", `${version}.gltf`), { subject: one.id, changed });
    if (found === null) return;
    names = found;
    drawStatus(found.length ? "" : "Nothing to show: this model has no part with a value yet.");
    drawLayers();
  } catch (error) {
    if (drawn !== key) return;
    const missing = error?.response?.status === 404;
    // Anything but a missing file may work next time.
    if (!missing) drawn = "";
    const reason = missing ? "This model version was not saved" : "Failed to load this model version";
    if (viewer.subject() === one.id) drawStatus(`${reason}; showing the previous version.`);
    else emptyView(`${reason}.`);
  }
}

function draw() {
  drawTasks();
  drawNow();
  drawSteps();
  drawModel();
}

function pick(id) {
  stop();
  picked = id;
  step = null;
  draw();
}

function go(id) {
  step = id;
  drawNow();
  drawSteps();
  drawModel();
}

function stop() {
  clearInterval(player);
  player = null;
}

$("play").onclick = () => {
  if (player) {
    stop();
    return drawSteps();
  }
  const next = () => task().steps[at() + 1]?.id;
  player = setInterval(() => {
    const id = next();
    if (id !== undefined) return go(id);
    stop();
    drawSteps();
  }, STEP_MS);
  go(step === null || next() === undefined ? task().steps[0].id : step);
};
$("live").onclick = () => {
  stop();
  centred = "";
  go(null);
};
$("frame").onclick = () => viewer.reframe();
const hold = (value) => () => {
  held = value;
  drawModel();
};
$("before").onpointerdown = hold(true);
for (const end of ["onpointerup", "onpointerleave", "onblur"]) $("before")[end] = hold(false);
$("before").onkeydown = (event) => {
  if (event.key === " ") hold(true)();
};
$("before").onkeyup = hold(false);
enabled.onchange = depth.oninput = () => {
  depth.disabled = !enabled.checked;
  viewer.setCut(enabled.checked ? Number(depth.value) : null);
};
through.onchange = () => {
  viewer.seeThrough(through.checked);
  drawLayers();
};
clarity.oninput = () => viewer.setGhost(0.65 - Number(clarity.value));
$("picture").onclick = () => $("picture").close();
document.onkeydown = (event) => {
  const steps = task()?.steps ?? [];
  if (event.target.matches("input") || !["ArrowLeft", "ArrowRight"].includes(event.key) || !steps.length) return;
  event.preventDefault();
  stop();
  const to = (step === null ? steps.length : at()) + (event.key === "ArrowLeft" ? -1 : 1);
  go(steps[Math.max(to, 0)]?.id ?? null);
};

const stream = new EventSource("/events");
stream.onmessage = ({ data }) => {
  // A reconnect sends everything again.
  if (!ready) sessions.clear();
  const batch = JSON.parse(data);
  append(sessions, batch);
  const fresh = new Set(batch.map(({ session }) => session));
  const kept = new Map(ready ? tasks.map((one) => [one.id, one]) : []);
  tasks = [...sessions].map(([id, writers]) => (fresh.has(id) || !kept.has(id) ? derive(id, writers) : kept.get(id)));
  if (!task()) picked = group(tasks).flatMap(({ tasks: list }) => list)[0]?.id ?? null;
  // A first note replaces the steps that saves had stood in for.
  if (step !== null && at() < 0) step = null;
  ready = true;
  offline = false;
  drawStatus();
  draw();
};
stream.onerror = () => {
  ready = false;
  offline = true;
  drawStatus();
};
setInterval(() => {
  drawTasks();
  if (task()?.running.length) drawNow();
}, 15000);
