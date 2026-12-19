"""Read a recorded session through the board's local HTTP server."""

import json
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

from kata_board import server


def test_board_serves_events_and_recorded_model(tmp_path: Path) -> None:
    session = "a" * 32
    run = tmp_path / server.LAYOUT / session
    (run / "events").mkdir(parents=True)
    events = [{"data": {"text": text}} for text in ("first", "last")]
    lines = [json.dumps(events[0]), "{broken", json.dumps(events[1])]
    (run / "events" / "writer.jsonl").write_text("\n".join(lines) + "\n")
    model = f"models/{'b' * 64}.gltf"
    (run / "models").mkdir()
    content = b'{"asset":{"version":"2.0"}}'
    (run / model).write_bytes(content)

    with server.serve(tmp_path, 0) as board:
        thread = Thread(target=board.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        client = HTTPConnection("127.0.0.1", board.server_port, timeout=5)
        try:
            client.request("GET", f"/record/{session}/{model}")
            with client.getresponse() as response:
                assert response.read() == content
                assert response.getheader("Content-Type") == "model/gltf+json"
            client.request("GET", "/events")
            with client.getresponse() as response:
                assert response.getheader("Content-Type") == "text/event-stream"
                batch = json.loads(response.readline().removeprefix(b"data: "))
                assert batch == [{"session": session, "writer": "writer", "events": events}]
        finally:
            client.close()
            board.shutdown()
            thread.join()
