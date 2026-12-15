from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from urllib.parse import quote, urlencode

from nicegui import ui

from kata.board import server
from kata.board.herdr import POLL_SECONDS
from kata.board.history import Session

STALE_MINUTES = 15
STATUS = {"running": "进行中", "waiting": "等待中", "idle": "空闲", "done": "已完成"}
EVENT = {
    "snapshot": "模型快照",
    "save": "保存模型",
    "export": "导出模型",
    "convert": "转换模型",
    "revise": "更新配方",
    "verify.pass": "验证通过",
    "verify.fail": "验证未通过",
}
DIM = "text-slate-400 text-sm"


def clock(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone().strftime("%m-%d %H:%M")


def age(s: Session) -> int:
    delta = datetime.now(UTC) - datetime.fromisoformat(s["updated"])
    return max(0, int(delta.total_seconds() // 60))


def step(s: Session) -> str:
    value = str(s.get("step") or "")
    if "track" not in s:
        return value
    label = EVENT.get(value, value)
    layers = s.get("changes", {}).get("layers")
    return f"{label} · {layers[0]}" if layers else label


def summary(s: Session) -> None:
    minutes = age(s)
    with ui.row().classes("items-center gap-3 w-full"):
        ui.label(" · ".join(filter(None, [s.get("agent") or s["id"], s.get("kind")]))).classes("actor")
        ui.label(STATUS[s["status"]]).classes(f"state {s['status']}")
        if s.get("decision"):
            ui.label("需要你").classes("decision")
        if minutes >= STALE_MINUTES and s["status"] != "done":
            ui.label("久未更新").classes(DIM)
    ui.label(s.get("task") or s.get("track") or s["id"]).classes("task")
    if s.get("step"):
        ui.label(step(s)).classes("step")
    if s.get("decision"):
        ui.label(s["decision"]).classes("question")
    if "model" in s and "revision" not in s:
        ui.label("模型文件暂不可用").classes("question")
    if s.get("cwd"):
        ui.label(s["cwd"]).classes(DIM)
    start = "首次看到" if "kind" in s else "开始"
    hours = minutes // 60
    ago = f"{hours} 小时前" if hours else f"{minutes} 分钟前" if minutes else "刚刚"
    ui.label(f"{start} {clock(s['started'])}   ·   {ago}更新").classes(DIM)


def url(s: Session, model: str = "", v: int = 0) -> str:
    return "/?" + urlencode({"sid": s["id"], "model": model, "v": v})


def viewer(s: Session, model: str, version: int, *, preview: bool) -> None:
    sid = quote(s["id"], safe="")
    src = f"/file/{sid}/model?v={s['revision']}"
    if version:
        src = f"/revision/{sid}/{quote(model, safe='')}/{version}"
    options = {"src": src, "preview": str(int(preview)), "view": f"{sid}/{model}"}
    if not preview and version - 1 in s["tracks"].get(model, []):
        options["previous"] = src.rsplit("/", 1)[0] + f"/{version - 1}"
        peak = changes_for(s, model, version).get("peak")
        if peak:
            options["peak"] = ",".join(map(str, peak))
    query = urlencode(options)
    frame = ui.element("iframe").classes("w-full border-0")
    frame.props(f'src="/viewer/viewer.html?{query}" loading=lazy')
    frame.classes("preview pointer-events-none" if preview else "studio")


def card(s: Session, *, featured: bool = False) -> None:
    with ui.card().props("flat").classes("w-full gap-2 cursor-pointer session") as node:
        node.on("click", partial(ui.navigate.to, url(s)))
        node.classes("attention" if s.get("decision") else "")
        summary(s)
        if "revision" in s:
            name = s.get("track") or Path(s["model"]).name
            version = max(s["tracks"].get(name, []), default=0)
            if featured:
                viewer(s, name, version, preview=True)
            with ui.row().classes("items-center w-full gap-2 pt-2"):
                ui.icon("view_in_ar").classes("accent")
                ui.label(f"{name}   ·   v{version}" if version else name).classes(DIM)
                ui.label("查看模型 ↗").classes("accent ml-auto")


def overview(items: list[Session]) -> None:
    models = [s for s in items if "revision" in s]
    if models:
        main = max(models, key=lambda s: (s["status"] != "done", s["updated"]))
        with ui.column().classes("feature"):
            ui.label("当前模型").classes("section-title")
            card(main, featured=True)
        items = [s for s in items if s is not main]
    if items:
        with ui.column().classes("feed"):
            ui.label(f"其他会话  ·  {len(items)}" if models else f"全部会话  ·  {len(items)}").classes("section-title")
            with ui.element("div").classes("cards"):
                for s in sorted(items, key=lambda s: (not s.get("decision"), s["status"] in {"done", "idle"})):
                    card(s)


def image(url: str, label: str) -> None:
    with ui.dialog() as dialog, ui.card().classes("!max-w-[94vw] w-full"):
        ui.label(label)
        ui.image(url).props("fit=contain").classes("h-[78vh]")
        ui.button("关闭", on_click=dialog.close)
    ui.image(url).props("fit=contain").classes("w-36 h-24 cursor-zoom-in").on("click", dialog.open)
    ui.label(label).classes(DIM)


def timeline(s: Session) -> None:
    ui.label("步骤记录").classes("section-title")
    with ui.timeline(color="teal"):
        for entry in reversed(s.get("history", [s])):
            with ui.timeline_entry(title=step(entry) or STATUS[entry["status"]], subtitle=clock(entry["updated"])):
                if "revision" in entry and "track" in entry:
                    name, version = entry["track"], entry["revision"]
                    if version in s["tracks"].get(name, []):
                        ui.link(f"{name} · v{version}", url(s, name, version)).classes("accent")
                if "image" in entry:
                    kind = entry["image"] if "history" in s else "image"
                    image(f"/file/{quote(s['id'])}/{quote(kind)}", entry.get("label", entry["image"]))


def changes_for(s: Session, model: str, version: int) -> Session:
    return next(
        (e.get("changes", {}) for e in s["history"] if e.get("track") == model and e.get("revision") == version), {}
    )


def workspace(s: Session, model: str, v: int) -> None:
    tracks = s["tracks"]
    versions = tracks.get(model, [])
    version = v or max(versions, default=0)
    with ui.row().classes("items-center w-full gap-4"):
        for name in tracks:
            ui.link(name, url(s, name)).classes("accent" if name == model else DIM)
        if not version:
            ui.label(Path(s["model"]).name).classes("section-title")
        else:
            ui.label(f"v{version}").classes("state")
            if v:
                ui.link("返回最新", url(s, model)).classes("accent")
    if v and v not in versions:
        ui.label("该版本已清理")
        return
    viewer(s, model, version, preview=False)
    if version:
        changes = changes_for(s, model, version)
        if "layers" in changes:
            ui.label("变化部件  " + ("、".join(changes["layers"]) or "几何未变")).classes(DIM)
        if changes.get("partial"):
            ui.label("拓扑变化的部件未计入位移").classes(DIM)
        if "max_mm" in changes:
            ui.label(f"顶点位移   最大 {changes['max_mm']:.2f} mm   ·   P95 {changes['p95_mm']:.2f} mm").classes(DIM)


def board(sid: str = "", model: str = "", v: int = 0) -> None:
    ui.add_css((server.STATIC / "board.css").read_text())
    with ui.row().classes("masthead"):
        ui.icon("view_in_ar").classes("accent text-3xl")
        ui.label("KATA").classes("brand")
        ui.label("开发看板").classes("section-title")
        if sid:
            ui.link("返回看板", "/").classes("accent")
        ui.label(f"●   每 {POLL_SECONDS} 秒同步").classes("ml-auto live")
        ui.label("herdr 离线").classes("question").bind_visibility_from(server, "panes", lambda p: p is None)
    with ui.row().classes("layout"):
        main = ui.element("div").classes("main")
        side = ui.column().classes("sidebar")
    watch(main, side, sid, model, v)


def watch(main: ui.element, side: ui.column, sid: str, model: str, v: int) -> None:
    previous = None
    revision = None

    def update() -> None:
        nonlocal previous, revision
        items = [s for s in server.sessions() if not sid or s["id"] == sid]
        state = [(s, age(s)) for s in items]
        if state == previous:
            return
        previous = state
        side.visible = bool(sid and items and "revision" in items[0])
        if not sid or not items:
            revision = None
            main.clear()
            with main:
                if items:
                    overview(items)
                else:
                    ui.label("暂无活动会话")
            return
        s = items[0]
        name = model or s.get("track", "")
        key = (name, tuple(s["tracks"]), s["tracks"].get(name, s.get("revision")))
        if revision != key:
            revision = key
            main.clear()
            if side.visible:
                with main, ui.column().classes("w-full gap-2"):
                    workspace(s, name, v)
        target = side if side.visible else main
        target.clear()
        with target, ui.column().classes("w-full gap-2"):
            summary(s)
            if s.get("metrics"):
                ui.label(" · ".join(f"{k} {val}" for k, val in s["metrics"].items())).classes(DIM)
            ui.separator()
            timeline(s)

    update()
    ui.timer(POLL_SECONDS, update)
