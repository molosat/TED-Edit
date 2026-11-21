"""Wire framing and result round trips without a GUI or real profile writes."""

import pytest

from tededit.agent.bridge_protocol import LineDecoder, encode_frame, result_from_wire, result_to_wire
from tededit.agent.registry import AgentToolError
from tededit.agent.results import RenderedImage, ToolResult


def test_partial_and_coalesced_frames() -> None:
    decoder: LineDecoder = LineDecoder()
    hello: bytes = encode_frame({"op": "hello", "id": "hello", "token": "secret"})
    assert decoder.feed(hello[:-1]) == []
    assert decoder.feed(hello[-1:] + hello) == [
        {"op": "hello", "id": "hello", "token": "secret"},
        {"op": "hello", "id": "hello", "token": "secret"},
    ]


@pytest.mark.parametrize("frame", [b"[]\n", b"broken\n", b"\xff\n"])
def test_invalid_frames_are_refused(frame: bytes) -> None:
    with pytest.raises(AgentToolError):
        LineDecoder().feed(frame)


def test_frame_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from tededit.agent import bridge_protocol

    monkeypatch.setattr(bridge_protocol, "MAX_FRAME_BYTES", 1)
    with pytest.raises(AgentToolError, match="too large"):
        LineDecoder().feed(b"{}\n")
    with pytest.raises(AgentToolError, match="too large"):
        LineDecoder().feed(b"xx")
    with pytest.raises(AgentToolError, match="too large"):
        encode_frame({"op": "hello"})


def test_images_and_committed_warning_round_trip() -> None:
    result: ToolResult = ToolResult("Changed", {"changed": 1}, (RenderedImage(b"png", "overview"),), "Listener failed")
    assert result_from_wire(result_to_wire(result)) == result
