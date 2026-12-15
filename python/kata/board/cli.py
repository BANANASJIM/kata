import argparse
from collections.abc import Sequence

from kata.board import store


def _metric(text: str) -> tuple[str, str]:
    key, _, value = text.partition("=")
    return key, value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kata-board")
    commands = parser.add_subparsers(dest="command", required=True)
    rep = commands.add_parser("report", help="create or update this agent's card")
    rep.add_argument("--id", help=f"session id (default: ${store.SESSION_ENV} or a slug of --task)")
    rep.add_argument("--agent")
    rep.add_argument("--task")
    rep.add_argument("--status", choices=store.STATUSES)
    rep.add_argument("--step")
    rep.add_argument("--image", help="render image to copy into the session")
    rep.add_argument("--model", help="glb path shown on the card")
    rep.add_argument("--metric", action="append", type=_metric, default=[], metavar="K=V")
    rep.add_argument("--decision", help="what the user must decide; empty string clears it")
    serve = commands.add_parser("serve", help="serve the board on 127.0.0.1")
    serve.add_argument("--herdr", action="store_true", help="also discover Herdr panes (read only)")
    args = parser.parse_args(argv)
    if args.command == "serve":
        from kata.board import server  # noqa: PLC0415

        server.serve(discover=args.herdr)
        return 0
    session = store.report(
        id=args.id,
        agent=args.agent,
        task=args.task,
        status=args.status,
        step=args.step,
        image=args.image,
        model=args.model,
        metrics=dict(args.metric),
        decision=args.decision,
    )
    print(session)  # noqa: T201
    return 0
