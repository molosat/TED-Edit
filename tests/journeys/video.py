"""A journey's screen recording and what the supervisor does with it afterwards: ffmpeg
``ddagrab`` of the editor's client rectangle (the M0 spikes' chosen method, docs/testing/
journeys-spikes.md, "Video capture"), one frame cut per step, the flat-viewport check on that
frame, and blanking time ranges that must not be shown. It launches no editor and judges no
journey; supervisor.py does both.

Every ffmpeg runs in the video's folder with relative file names, so its messages (which end
up in journey.json) carry no absolute path, and the run folder sits under the owner's profile."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtGui import QImage

from .job_object import kill_with_this_process

VIDEO_FILE_NAME = "video.mp4"
FFMPEG = "ffmpeg"
FRAMES_PER_SECOND = 30
# The spikes' encoder settings, used for the recording and for the blanked re-encode.
ENCODER_ARGUMENTS: tuple[str, ...] = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p")
# The spikes saw the first frame reported 1.2-1.7 s after launch.
FIRST_FRAME_TIMEOUT_SECONDS = 15
# Writing q finalised the MP4 in 0.23 s in the spikes; kill only after this long.
STOP_TIMEOUT_SECONDS = 10
# Cutting one frame or re-encoding a whole journey's video.
CUT_TIMEOUT_SECONDS = 60
BLANK_TIMEOUT_SECONDS = 10 * 60
MICROSECONDS_PER_SECOND = 1_000_000
# A viewport whose every colour channel varies less than this is one flat colour (a covered
# window, or a display that is off, reads #151515). The spikes used the same threshold.
FLAT_CHANNEL_STD_MAX = 3.0
RGB_CHANNELS = 3
BYTES_PER_PIXEL_RGB32 = 4
WINDOW_NOT_VISIBLE = "window not visible"


class VideoCaptureFailed(Exception):
    """ffmpeg did not start recording, or a cut or re-encode failed."""


@dataclass(frozen=True)
class PixelRect:
    """A rectangle in pixels: the editor's client area on the primary display (ddagrab
    output 0), or a region of a frame."""

    x: int
    y: int
    width: int
    height: int


class ScreenRecording:
    """One ffmpeg ddagrab recording of ``client_rect`` into ``video_path``. A reader thread
    drains ffmpeg's -progress pipe (a full pipe would stall ffmpeg) and notes the first frame.
    ffmpeg dies with this process (job_object.py). Tests replace the screen grab with another
    ffmpeg input through ``input_arguments``."""

    def __init__(self, client_rect: PixelRect, video_path: Path, log_path: Path,
                 input_arguments: list[str] | None = None) -> None:
        self.video_path: Path = video_path
        self._is_stopped: bool = False
        # Wall-clock time (time.time()) of the video's first frame; set by wait_for_first_frame.
        self.first_frame_unix_seconds: float = 0.0
        self._first_frame_seen = threading.Event()
        self._first_report_unix_seconds: float = 0.0
        self._first_report_out_time_seconds: float = 0.0
        self._log = log_path.open("w", encoding="utf-8")
        try:
            self._ffmpeg = subprocess.Popen(
                recording_command(input_arguments or screen_grab_arguments(client_rect), video_path.name),
                cwd=video_path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True)
        except OSError as exc:
            self._log.close()
            raise VideoCaptureFailed(f"ffmpeg did not start: {exc}") from exc
        try:
            kill_with_this_process(self._ffmpeg)
            self._reader = threading.Thread(target=self._read_progress, daemon=True)
            self._reader.start()
        except BaseException as exc:
            # Ctrl+C included: an ffmpeg outside the job would outlive the supervisor.
            self._ffmpeg.kill()
            self._ffmpeg.wait()
            self._log.close()
            if isinstance(exc, OSError):
                raise VideoCaptureFailed(f"could not tie ffmpeg to the supervisor: {exc}") from exc
            raise

    def wait_for_first_frame(self, timeout_seconds: float = FIRST_FRAME_TIMEOUT_SECONDS) -> float:
        """Block until ffmpeg reports a non-zero frame count; return the first frame's time."""
        if not self._first_frame_seen.wait(timeout_seconds):
            exit_code: int | None = self._ffmpeg.poll()
            self.stop()
            why: str = f"ffmpeg exited {exit_code}" if exit_code is not None else f"no frame in {timeout_seconds} s"
            raise VideoCaptureFailed(f"the recording did not start: {why} (see {Path(self._log.name).name})")
        # The report comes when a frame is encoded; its out_time says how much video precedes it.
        self.first_frame_unix_seconds = self._first_report_unix_seconds - self._first_report_out_time_seconds
        return self.first_frame_unix_seconds

    def stop(self) -> None:
        """Ask ffmpeg to finish the file with q on stdin; kill it after STOP_TIMEOUT_SECONDS.
        A second call does nothing."""
        if self._is_stopped:
            return
        self._is_stopped = True
        if self._ffmpeg.poll() is None:
            try:
                self._ffmpeg.stdin.write("q")
                self._ffmpeg.stdin.flush()
            except OSError:
                pass  # ffmpeg closed its stdin while exiting: the wait below still decides
            try:
                self._ffmpeg.wait(STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                self._ffmpeg.kill()
                self._ffmpeg.wait()
        self._reader.join()
        self._log.close()

    def _read_progress(self) -> None:
        """Each -progress block lists frame=, then out_time_us=, and ends with progress=."""
        frame_count: int = 0
        out_time_seconds: float = 0.0
        for line in self._ffmpeg.stdout:
            key, _separator, value = line.strip().partition("=")
            if key == "frame" and value.isdigit():
                frame_count = int(value)
            elif key == "out_time_us" and value.isdigit():
                out_time_seconds = int(value) / MICROSECONDS_PER_SECOND
            elif key == "progress" and frame_count > 0 and not self._first_frame_seen.is_set():
                self._first_report_unix_seconds = time.time()
                self._first_report_out_time_seconds = out_time_seconds
                self._first_frame_seen.set()


def screen_grab_arguments(client_rect: PixelRect) -> list[str]:
    """The spikes' ddagrab input, verbatim but for the rectangle."""
    grab: str = (f"ddagrab=output_idx=0:framerate={FRAMES_PER_SECOND}:draw_mouse=1:offset_x={client_rect.x}"
                 f":offset_y={client_rect.y}:video_size={client_rect.width}x{client_rect.height},"
                 "hwdownload,format=bgra")
    return ["-f", "lavfi", "-i", grab]


def recording_command(input_arguments: list[str], video_name: str) -> list[str]:
    """The spikes' command: progress on stdout, the input, libx264 into ``video_name``."""
    return [FFMPEG, "-hide_banner", "-y", "-nostats", "-progress", "pipe:1", *input_arguments,
            *ENCODER_ARGUMENTS, video_name]


def cut_frame(video_path: Path, at_seconds: float, frame_path: Path) -> None:
    """Save the video's frame at ``at_seconds`` as a PNG."""
    assert at_seconds >= 0.0, f"no frame before the video starts ({at_seconds:.3f} s)"
    command: list[str] = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at_seconds:.3f}",
                          "-i", video_path.name, "-frames:v", "1", os.path.relpath(frame_path, video_path.parent)]
    run_ffmpeg(command, CUT_TIMEOUT_SECONDS, video_path.parent)
    if not frame_path.is_file():
        raise VideoCaptureFailed(f"no frame at {at_seconds:.3f} s of {video_path.name}")


def is_region_flat(frame_path: Path, region: PixelRect) -> bool:
    """Whether ``region`` of the frame is one colour, give or take encoder noise."""
    image: QImage = QImage(str(frame_path)).convertToFormat(QImage.Format.Format_RGB32)
    if image.isNull():
        raise VideoCaptureFailed(f"{frame_path.name} is not a readable image")
    # Format_RGB32 rows may be padded: reshape by bytes per line, then drop the padding.
    rows: np.ndarray = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    pixels: np.ndarray = rows[:, :image.width() * BYTES_PER_PIXEL_RGB32].reshape(image.height(), image.width(),
                                                                                 BYTES_PER_PIXEL_RGB32)
    fits_inside: bool = (region.x >= 0 and region.y >= 0 and region.width > 0 and region.height > 0
                         and region.x + region.width <= image.width()
                         and region.y + region.height <= image.height())
    # An empty or clipped slice would read as "not flat" and pass a window nobody could see.
    assert fits_inside, f"region {region} is not inside the {image.width()}x{image.height()} frame"
    viewport: np.ndarray = pixels[region.y:region.y + region.height, region.x:region.x + region.width, :RGB_CHANNELS]
    channel_std: np.ndarray = viewport.reshape(-1, RGB_CHANNELS).std(axis=0)
    return bool((channel_std < FLAT_CHANNEL_STD_MAX).all())


def blank_time_ranges(video_path: Path, ranges_seconds: list[tuple[float, float]]) -> None:
    """Re-encode the video in place with black frames over each (start, end) range."""
    if not ranges_seconds:
        return
    enable: str = "+".join(f"between(t,{start:.3f},{end:.3f})" for start, end in ranges_seconds)
    blanked_path: Path = video_path.with_name(f"blanked_{video_path.name}")
    command: list[str] = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", video_path.name,
                          "-vf", f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='{enable}'",
                          *ENCODER_ARGUMENTS, blanked_path.name]
    run_ffmpeg(command, BLANK_TIMEOUT_SECONDS, video_path.parent)
    blanked_path.replace(video_path)


def run_ffmpeg(command: list[str], timeout_seconds: float, folder: Path) -> None:
    """Run ``command`` in ``folder``; its relative file names resolve there."""
    try:
        completed = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=timeout_seconds,
                                   check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoCaptureFailed(f"ffmpeg did not finish: {exc}") from exc
    if completed.returncode != 0:
        raise VideoCaptureFailed(f"ffmpeg exited {completed.returncode}: {completed.stderr.strip()}")
