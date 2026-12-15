const REFRESH_MS = 3000;
const COLUMNS = [["running", "进行中"], ["waiting", "等待中"], ["done", "完成"]];
const board = document.getElementById("board");
const detail = document.getElementById("detail");
let sessions = [];

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function ago(iso) {
  const s = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  if (s < 60) return "刚刚";
  if (s < 3600) return `${Math.floor(s / 60)} 分钟前`;
  if (s < 86400) return `${Math.floor(s / 3600)} 小时前`;
  return `${Math.floor(s / 86400)} 天前`;
}

const imageUrl = (s) => `/file/${encodeURIComponent(s.id)}/image?t=${encodeURIComponent(s.updated)}`;

function card(s) {
  const node = el("div", "card");
  if (s.image) {
    const img = el("img");
    img.src = imageUrl(s);
    node.append(img);
  }
  node.append(el("div", "task", s.task || s.id));
  if (s.step) node.append(el("div", "step", s.step));
  const metrics = el("div", "metrics");
  for (const [k, v] of Object.entries(s.metrics || {})) metrics.append(el("span", "", `${k} ${v}`));
  node.append(metrics);
  if (s.decision) node.append(el("div", "decision", `需你决定：${s.decision}`));
  node.append(el("div", "meta", `${s.agent || ""} · ${ago(s.updated)}`));
  node.onclick = () => open(s);
  return node;
}

function render() {
  board.replaceChildren(...COLUMNS.map(([status, label]) => {
    const col = el("section", "col");
    const items = sessions.filter((s) => s.status === status);
    col.append(el("h2", "", `${label} ${items.length}`));
    col.append(...items.map(card));
    return col;
  }));
}

function open(s) {
  const panes = el("div", "panes");
  if (s.image) {
    const img = el("img");
    img.src = imageUrl(s);
    panes.append(img);
  }
  if (s.model) {
    const frame = el("iframe");
    frame.src = `viewer.html?src=${encodeURIComponent(`/file/${s.id}/model`)}`;
    panes.append(frame);
  }
  const bar = el("div", "bar");
  bar.append(el("code", "", s.model || ""));
  const close = el("button", "", "关闭");
  close.onclick = () => { detail.hidden = true; detail.replaceChildren(); };
  bar.append(close);
  detail.replaceChildren(panes, bar);
  detail.hidden = false;
}

async function refresh() {
  sessions = await (await fetch("/api/sessions")).json();
  render();
}

refresh();
setInterval(refresh, REFRESH_MS);
