# Copyright © 2026 Apple Inc.

"""Image inputs for `mlx_lm.server` chat completions.

The OpenAI chat API sends images as `{"type": "image_url", "image_url":
{"url": "data:image/png;base64,..."}}` content parts. Before this module the
server rejected any non-text part outright ("Only 'text' content type is
supported"), so any client that attached an image got a failed request.

Flow for a request carrying images (vision-capable models only):

1. `extract_images` (HTTP thread) pulls the raw image bytes out of the
   messages, in document order, and rewrites each image part to the
   `{"type": "image"}` form chat templates expect.
2. The chat template renders one image placeholder token per image.
3. `ImageInputs.build` (generation thread) preprocesses the images, expands
   each placeholder into the model's real soft-token span, and runs the
   model's own multimodal fusion once to get the full-prompt input
   embeddings. The server then hands those embeddings to the normal
   `stream_generate` path (it already supports `input_embeddings`, chunked in
   lock-step with the tokens), so chunked prefill can't split an image away
   from its placeholders.

Prompt caching: the server's prompt cache is keyed by token ids, and two
different images produce identical placeholder ids. `build` therefore also
returns a cache key where each image's positions hold a pseudo id derived
from a hash of that image's bytes -- the same image in a later turn reuses
the cache, a different image only matches the text before it.

Only Gemma 4 is wired up so far (its image preprocessing is HF's
`Gemma4ImageProcessorPil`, which needs Pillow but not torch).

Limits (requests are untrusted input): images come as `data:` URIs; http(s)
URLs are fetched only when the server runs with `--allow-image-urls` (else a
client could make the server request any address it can reach, loopback and
LAN included), then with a size cap and an overall deadline. Every image is
checked from its header -- format, pixel count -- in the HTTP thread, before
anything is decoded, and a request carries at most MAX_IMAGES images.
"""

import base64
import hashlib
import http.client
import io
import json
import math
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from .processors.muse_glimmer import (
    VIDEO_END,
    VIDEO_SEP,
    VIDEO_START,
    VideoProcessor,
    sample_frame_indices,
)

# Pseudo token ids for image positions in prompt-cache keys only. Far above
# any real vocabulary so they can never collide with a real token.
_IMAGE_KEY_BASE = 1 << 40
# An audio clip's pseudo ids, apart from images' (5 hash bytes stay below
# 1 << 40 above the base): vision_spans must not take audio for an image.
_AUDIO_KEY_BASE = 1 << 41

# Set by the server from --allow-image-urls.
ALLOW_IMAGE_URLS = False
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 20 * 1024 * 1024
# 4000 x 4000 per image, 48 MP per request. Checked from the header: a tiny
# PNG can declare a huge canvas (a 20 KB file decoding to gigabytes). The
# processor resizes to at most max_soft_tokens patches anyway, so nothing
# larger is ever needed; decoded, 48 MP is about 1 GB at the peak.
MAX_IMAGE_PIXELS = 16_000_000
MAX_REQUEST_PIXELS = 48_000_000

# Audio clips per request and their length together (Gemma 4 takes 30 s a
# clip in training; a long one is many soft tokens).
MAX_AUDIOS = 8
# Gemma 4's extractor takes 30 s a clip (it would cut a longer one).
MAX_CLIP_SECONDS = 30
MAX_AUDIO_SECONDS = MAX_AUDIOS * MAX_CLIP_SECONDS
MAX_AUDIO_BYTES = 20 * 1024 * 1024
AUDIO_RATE = 16_000
URL_FETCH_SECONDS = 30
# Formats whose Image.open reads only the header (ICO, for one, decodes its
# embedded PNG right there -- the size check would come after the cost).
IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "GIF", "BMP"}
# Progressive JPEG decode time grows with its number of scans, not its size
# or pixels: 50 000 tiny scans in 1.6 MB took 30 s of the generation thread.
# Real encoders write about 10.
MAX_JPEG_SCANS = 100


class _HTTPOnlyRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith(("http://", "https://")):
            raise ValueError(
                f"Image URL redirected to an unsupported scheme: {newurl[:32]}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _RegisteringContext:
    """An SSL context whose sockets are registered before their handshake:
    wrapping moves the connection's descriptor into a new SSLSocket (the
    raw socket's shutdown then fails), and the handshake itself reads."""

    def __init__(self, context, register):
        self._context, self._register = context, register

    def wrap_socket(self, sock, **kwargs):
        wrapped = self._context.wrap_socket(
            sock, do_handshake_on_connect=False, **kwargs
        )
        self._register(wrapped)
        try:
            wrapped.do_handshake()
        except BaseException:
            wrapped.close()  # as the handshake inside wrap_socket would
            raise
        return wrapped

    def __getattr__(self, name):
        return getattr(self._context, name)


def _fetch(url: str) -> bytes:
    """An http(s) image, at most MAX_IMAGE_BYTES, within URL_FETCH_SECONDS
    overall. A deadline checked between reads can't stop a read already
    blocked (a header or chunk line dripped a byte at a time keeps each
    one inside the socket timeout): at the deadline the connections'
    sockets are shut down, which wakes it."""
    sockets, expired = [], threading.Event()
    deadline = time.monotonic() + URL_FETCH_SECONDS

    def shut(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def register(sock):
        sockets.append(sock)
        if expired.is_set():
            shut(sock)
        return sock

    def connect(address, timeout=None, source_address=None, **_):
        """socket.create_connection, each attempt within what's left of
        the deadline (each address could take the whole socket timeout),
        registered as soon as it exists: a proxy's CONNECT response is
        read inside connect(), before TLS."""
        # Resolved aside: getaddrinfo can't be interrupted, only waited for
        # up to the deadline (the resolver's own timeouts end it).
        resolved = {}

        def resolve():
            try:
                resolved["infos"] = socket.getaddrinfo(*address, 0, socket.SOCK_STREAM)
            except OSError as e:
                resolved["error"] = e

        resolver = threading.Thread(target=resolve, daemon=True)
        resolver.start()
        resolver.join(max(0.0, deadline - time.monotonic()))
        if "error" in resolved:
            raise resolved["error"]
        if "infos" not in resolved:
            raise TimeoutError(f"Resolving {address[0]} took too long.")
        error = None
        for family, kind, proto, _, addr in resolved["infos"]:
            left = deadline - time.monotonic()
            if left <= 0 or expired.is_set():
                break
            sock = None
            try:
                sock = register(socket.socket(family, kind, proto))
                sock.settimeout(
                    min(timeout, left) if isinstance(timeout, (int, float)) else left
                )
                if source_address:
                    sock.bind(source_address)
                sock.connect(addr)
                sock.settimeout(timeout if isinstance(timeout, (int, float)) else None)
                return sock
            except OSError as e:
                error = e
                if sock is not None:
                    sock.close()
        raise error or TimeoutError(f"Connecting to {address[0]} took too long.")

    def tracked(base):
        class Connection(base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._create_connection = connect
                if getattr(self, "_context", None) is not None:
                    self._context = _RegisteringContext(self._context, register)

        return Connection

    class HTTP(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(tracked(http.client.HTTPConnection), req)

    class HTTPS(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(
                tracked(http.client.HTTPSConnection), req, context=self._context
            )

    def expire():
        expired.set()
        for sock in list(sockets):
            shut(sock)

    timer = threading.Timer(URL_FETCH_SECONDS, expire)
    timer.daemon = True
    timer.start()
    request = urllib.request.Request(url, headers={"User-Agent": "mlx-lm-server"})
    opener = urllib.request.build_opener(_HTTPOnlyRedirects, HTTP, HTTPS)
    try:
        with opener.open(request, timeout=10) as resp:
            length = resp.headers.get("Content-Length")
            if (
                length is not None
                and length.isdigit()
                and int(length) > MAX_IMAGE_BYTES
            ):
                raise ValueError(
                    f"Image at {url[:64]} is larger than {MAX_IMAGE_BYTES} bytes."
                )
            chunks, total = [], 0
            while True:
                chunk = resp.read1(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_IMAGE_BYTES:
                    raise ValueError(
                        f"Image at {url[:64]} is larger than {MAX_IMAGE_BYTES} bytes."
                    )
                chunks.append(chunk)
    except Exception as e:
        if expired.is_set() or time.monotonic() >= deadline:
            raise ValueError(
                f"Fetching {url[:64]} took longer than {URL_FETCH_SECONDS}s."
            ) from e
        raise
    finally:
        timer.cancel()
    if expired.is_set():
        # Shut down between reads: what arrived may be cut short.
        raise ValueError(f"Fetching {url[:64]} took longer than {URL_FETCH_SECONDS}s.")
    return b"".join(chunks)


def _jpeg_scans(blob: bytes) -> int:
    """An upper bound on a JPEG's scans: every SOS marker (FF DA) counts,
    except those inside the metadata segments (APPn, COM) right after SOI,
    which every decoder skips by their length -- a comment full of FF DA
    rejected a valid image. Mirroring a decoder's resync over junk isn't
    attempted: past the metadata, every FF DA counts."""
    total, i, n = blob.count(b"\xff\xda"), 2, len(blob)
    while (
        i + 4 <= n
        and blob[i] == 0xFF
        and (0xE0 <= blob[i + 1] <= 0xEF or blob[i + 1] == 0xFE)
    ):
        end = i + 2 + int.from_bytes(blob[i + 2 : i + 4], "big")
        if end > n or end < i + 4:
            break
        total -= blob.count(b"\xff\xda", i + 4, end)
        i = end
    return total


def _image_bytes_from_url(url: str) -> bytes:
    if url.startswith("data:"):
        try:
            _, b64 = url.split(",", 1)
        except ValueError:
            raise ValueError("Malformed image data URI.") from None
        if len(b64) > MAX_IMAGE_BYTES * 4 // 3 + 4096:
            raise ValueError(f"Image is larger than {MAX_IMAGE_BYTES} bytes.")
        # validate=True: the default silently drops non-alphabet characters,
        # turning garbage into b"" that only fails later, deep in the
        # generation thread.
        blob = base64.b64decode("".join(b64.split()), validate=True)
        if len(blob) > MAX_IMAGE_BYTES:
            raise ValueError(f"Image is larger than {MAX_IMAGE_BYTES} bytes.")
        return blob
    if url.startswith(("http://", "https://")):
        if not ALLOW_IMAGE_URLS:
            raise ValueError(
                "Image URLs aren't fetched by this server: send the image as a "
                "data: URI (base64), or start the server with --allow-image-urls."
            )
        return _fetch(url)
    raise ValueError(f"Unsupported image URL scheme: {url[:32]}...")


MAX_VIDEOS = 2
MAX_VIDEO_BYTES = 256 * 1024 * 1024
# Vision tokens all videos of a request may add (the checkpoint allows 600
# frames x 256 tokens per frame pair; prefill on a laptop wants far fewer):
# longer videos are sampled more sparsely.
MAX_VIDEO_TOKENS = 16384


def extract_videos(messages: List[Any]) -> List[bytes]:
    """Collect video files from ``video_url`` content parts (base64 data:
    URIs), in order, and rewrite those parts in place to ``{"type":
    "video"}`` for the chat template. ValueError (a 400) for anything
    malformed."""
    videos: List[bytes] = []
    if not isinstance(messages, list):
        return videos
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for i, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            if part.get("type") == "video":
                # Only this function makes those.
                raise ValueError("Send videos as video_url parts.")
            if part.get("type") not in ("video_url", "input_video"):
                continue
            if len(videos) >= MAX_VIDEOS:
                raise ValueError(f"At most {MAX_VIDEOS} videos per request.")
            ref = part.get(part["type"])
            url = ref.get("url") if isinstance(ref, dict) else ref
            if not isinstance(url, str) or not url.startswith("data:"):
                raise ValueError("Send a video as a data: URI (base64).")
            try:
                _, b64 = url.split(",", 1)
            except ValueError:
                raise ValueError("Malformed video data URI.") from None
            if len(b64) > MAX_VIDEO_BYTES * 4 // 3 + 4096:
                raise ValueError(f"A video is larger than {MAX_VIDEO_BYTES} bytes.")
            try:
                blob = base64.b64decode("".join(b64.split()), validate=True)
            except Exception as e:
                raise ValueError(f"video_url data isn't base64: {e}") from e
            if len(blob) > MAX_VIDEO_BYTES:
                raise ValueError(f"A video is larger than {MAX_VIDEO_BYTES} bytes.")
            videos.append(blob)
            content[i] = {"type": "video"}
    return videos


# Containers a video upload may be: self-contained files only (no playlists
# or other formats that reference further resources).
VIDEO_FORMATS = {
    "mov",
    "mp4",
    "m4a",
    "3gp",
    "3g2",
    "mj2",
    "matroska",
    "webm",
    "avi",
    "mpegts",
    "gif",
}
MAX_VIDEO_FRAME_PIXELS = 3840 * 2160 * 2
MAX_VIDEO_DECODE_SECONDS = 300


def decode_video(blob: bytes, pick) -> Tuple[List[np.ndarray], List[int], float]:
    """Frames of a video file as RGB uint8 arrays. ``pick(total, fps, height,
    width)`` returns the frame indices to keep and their (height, width);
    each kept frame is resized to it as it is decoded (LANCZOS, as the
    processor does), so full-size frames are never held. With PyAV if it is
    installed, else the ffmpeg / ffprobe commands. Returns (frames, their
    indices, the video's frame rate)."""
    try:
        import av  # noqa: F401
    except ImportError:
        return _decode_video_ffmpeg(blob, pick)
    return _decode_video_av(blob, pick)


def _check_video(formats: str, height: int, width: int):
    if not set(formats.split(",")) & VIDEO_FORMATS:
        raise ValueError(f"Unsupported video container: {formats}.")
    if height <= 0 or width <= 0 or height * width > MAX_VIDEO_FRAME_PIXELS:
        raise ValueError(f"Video frames of {width}x{height} are not accepted.")


def _resized(image, size):
    from PIL import Image

    h, w = size
    if image.size != (w, h):
        image = image.resize((w, h), Image.Resampling.LANCZOS)
    return np.asarray(image.convert("RGB"))


def _decode_video_av(blob, pick):
    import av

    deadline = time.monotonic() + MAX_VIDEO_DECODE_SECONDS
    try:
        with av.open(io.BytesIO(blob), options={"protocol_whitelist": "file"}) as c:
            stream = c.streams.video[0]
            height, width = stream.codec_context.height, stream.codec_context.width
            _check_video(c.format.name, height, width)
            fps = float(stream.average_rate or stream.guessed_rate or 0)
            total = stream.frames or sum(1 for p in c.demux(stream) if p.size)
        indices, size = pick(total, fps, height, width)
        wanted, frames, kept = set(indices), [], []
        with av.open(io.BytesIO(blob), options={"protocol_whitelist": "file"}) as c:
            for i, frame in enumerate(c.decode(c.streams.video[0])):
                if time.monotonic() > deadline:
                    raise ValueError("Decoding the video took too long.")
                if i in wanted:
                    frames.append(_resized(frame.to_image(), size))
                    kept.append(i)
                if i >= indices[-1]:
                    break
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not decode the video: {e}") from e
    if not frames:
        raise ValueError("The video has no frames.")
    return frames, kept, fps


def _decode_video_ffmpeg(blob, pick):
    import shutil
    import subprocess
    import tempfile

    from PIL import Image

    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise ValueError("Video input needs PyAV (pip install av) or ffmpeg on PATH.")
    with tempfile.NamedTemporaryFile(suffix=".video") as f:
        f.write(blob)
        f.flush()
        try:
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-select_streams",
                    "v:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=nb_read_packets,avg_frame_rate,width,height:format=format_name",
                    "-of",
                    "json",
                    f.name,
                ],
                capture_output=True,
                check=True,
                timeout=120,
            )
            info = json.loads(probe.stdout)
            st = info["streams"][0]
            height, width = int(st["height"]), int(st["width"])
            _check_video(info["format"]["format_name"], height, width)
            num, _, den = st.get("avg_frame_rate", "0/1").partition("/")
            fps = float(num) / float(den) if float(den or 0) else 0.0
            total = int(st["nb_read_packets"])
        except subprocess.CalledProcessError as e:
            raise ValueError(
                f"Could not read the video: {e.stderr.decode()[-300:]}"
            ) from e
        except (KeyError, IndexError, ValueError, json.JSONDecodeError) as e:
            if isinstance(e, ValueError) and str(e).startswith(
                ("Unsupported", "Video frames")
            ):
                raise
            raise ValueError("Could not read the video's stream info.") from e
        indices, size = pick(total, fps, height, width)
        select = "+".join(f"eq(n\\,{i})" for i in indices)
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            f.name,
            "-map",
            "0:v:0",
            "-vf",
            f"select={select}",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        frame_bytes = height * width * 3
        frames = []
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.monotonic() + MAX_VIDEO_DECODE_SECONDS
        try:
            while len(frames) < len(indices):
                if time.monotonic() > deadline:
                    raise ValueError("Decoding the video took too long.")
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                image = Image.frombuffer(
                    "RGB", (width, height), raw, "raw", "RGB", 0, 1
                )
                frames.append(_resized(image, size))
        finally:
            proc.kill()
            proc.wait()
    if not frames:
        raise ValueError("The video has no frames.")
    return frames, list(indices[: len(frames)]), fps


def _check_image(blob: bytes) -> int:
    """Refuses what isn't an image in IMAGE_FORMATS, or declares more than
    MAX_IMAGE_PIXELS -- from the header only, nothing decoded. Returns its
    pixel count."""
    import warnings

    from PIL import Image

    try:
        # Pillow warns above its own limit; ours is lower and checked below.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(blob), formats=sorted(IMAGE_FORMATS)) as im:
                width, height = im.size
    except Image.DecompressionBombError:
        raise ValueError(f"Image is larger than {MAX_IMAGE_PIXELS} pixels.") from None
    except Exception as e:
        raise ValueError(
            f"Unsupported or corrupt image data (accepted: {', '.join(sorted(IMAGE_FORMATS))})."
        ) from e
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image is {width}x{height} pixels; at most {MAX_IMAGE_PIXELS} are accepted."
        )
    if blob[:2] == b"\xff\xd8" and _jpeg_scans(blob) > MAX_JPEG_SCANS:
        raise ValueError(f"JPEG has more than {MAX_JPEG_SCANS} scans.")
    return width * height


def extract_media(messages: List[Any]) -> Tuple[List[bytes], List[np.ndarray]]:
    """Images (``image_url`` parts) as extract_images, and audio clips
    (OpenAI ``input_audio`` parts: base64 WAV) as 16 kHz mono float32,
    each part rewritten in place to ``{"type": "image"}`` / ``{"type":
    "audio"}`` for the chat template. ValueError (a 400) for anything
    malformed."""
    audios: List[np.ndarray] = []
    seconds = 0.0
    if isinstance(messages, list):
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                continue
            for i, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "audio":
                    # Only this function makes those (see extract_images).
                    raise ValueError("Send audio as input_audio parts.")
                if part.get("type") != "input_audio":
                    continue
                if len(audios) >= MAX_AUDIOS:
                    raise ValueError(f"At most {MAX_AUDIOS} audio clips per request.")
                ref = part.get("input_audio")
                data = ref.get("data") if isinstance(ref, dict) else None
                fmt = ref.get("format", "wav") if isinstance(ref, dict) else "wav"
                if not isinstance(data, str):
                    raise ValueError("input_audio part is missing its data.")
                if not isinstance(fmt, str) or fmt.lower() != "wav":
                    raise ValueError(
                        'Only WAV audio is supported (input_audio format "wav").'
                    )
                # As an image's: whitespace in the base64 is fine, the size
                # is the decoded clip's.
                data = "".join(data.split())
                if len(data) > MAX_AUDIO_BYTES * 4 // 3 + 4:
                    raise ValueError(
                        f"An audio clip is over {MAX_AUDIO_BYTES // (1024 * 1024)} MB."
                    )
                try:
                    blob = base64.b64decode(data, validate=True)
                except Exception as e:
                    raise ValueError(f"input_audio data isn't base64: {e}") from e
                if len(blob) > MAX_AUDIO_BYTES:
                    raise ValueError(
                        f"An audio clip is over {MAX_AUDIO_BYTES // (1024 * 1024)} MB."
                    )
                wave_16k = decode_wav(blob)
                seconds += len(wave_16k) / AUDIO_RATE
                if seconds > MAX_AUDIO_SECONDS:
                    raise ValueError(
                        f"The audio adds up to more than {MAX_AUDIO_SECONDS} seconds."
                    )
                audios.append(wave_16k)
                content[i] = {"type": "audio"}
    images = extract_images(messages)
    # A list with audio holds only what the template is given for it.
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") == "audio" for p in content
        ):
            if not all(
                isinstance(p, dict) and p.get("type") in ("text", "image", "audio")
                for p in content
            ):
                raise ValueError(
                    "Only text, image_url and input_audio parts are supported together with audio."
                )
    return images, audios


def decode_wav(blob: bytes) -> np.ndarray:
    """A WAV file (PCM 8/16/24/32-bit) as 16 kHz mono float32 in [-1, 1]:
    channels averaged, other rates resampled (windowed-sinc low-pass, then
    linear interpolation)."""
    import wave

    # The header first: nothing is decoded for a clip out of bounds.
    try:
        with wave.open(io.BytesIO(blob)) as w:
            channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            if (
                not 1 <= channels <= 8
                or not 1 <= width <= 4
                or not 8_000 <= rate <= 192_000
            ):
                raise ValueError(
                    f"Unsupported WAV: {channels} channel(s), {width * 8}-bit, {rate} Hz."
                )
            if w.getnframes() > rate * MAX_CLIP_SECONDS:
                raise ValueError(
                    f"An audio clip is longer than {MAX_CLIP_SECONDS} seconds."
                )
            frames = w.readframes(w.getnframes())
            # A file shorter than its header says: cut off, refused.
            if len(frames) != w.getnframes() * channels * width:
                raise ValueError(
                    "The WAV audio is cut off (shorter than its header says)."
                )
    except ValueError:
        raise
    except Exception as e:  # wave.Error, EOFError, RuntimeError on a bad chunk...
        raise ValueError(f"Could not read the WAV audio: {e}") from e
    if width == 1:
        x = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32) / (1 << 23)
    elif width == 4:
        x = np.frombuffer(frames, dtype="<i4").astype(np.float32) / (1 << 31)
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes.")
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    out = resample(x, rate, AUDIO_RATE)
    if len(out) < AUDIO_RATE // 10:
        raise ValueError("The audio clip is empty (under 0.1 s).")
    return out


def resample(x: np.ndarray, rate: int, target: int) -> np.ndarray:
    """``x`` at ``rate`` Hz to ``target`` Hz: a windowed-sinc low-pass below
    the lower Nyquist when going down, then linear interpolation."""
    if rate == target or len(x) == 0:
        return x.astype(np.float32)
    if target < rate:
        cutoff = 0.5 * target / rate  # cycles per sample
        taps = 63
        n = np.arange(taps) - (taps - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
        x = np.convolve(x, h / h.sum(), mode="same")
    duration = len(x) / rate
    t_out = np.arange(int(round(duration * target))) / target
    return np.interp(t_out, np.arange(len(x)) / rate, x).astype(np.float32)


def extract_images(messages: List[Any]) -> List[bytes]:
    """Collect image bytes from OpenAI-style `image_url` content parts (in
    order) and rewrite those parts in place to `{"type": "image"}`. Raises
    ValueError (the server answers 400) for anything malformed."""
    if not isinstance(messages, list):
        raise ValueError("messages must be a list.")
    images = []
    pixels = 0
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object.")
        content = message.get("content")
        if not isinstance(content, list):
            continue
        if not all(
            isinstance(part, dict) and isinstance(part.get("type"), str)
            for part in content
        ):
            raise ValueError("Each content part must be an object with a string type.")
        types = {part.get("type") for part in content}
        if "image" in types:
            # Only this function makes those: a client's would render an
            # image placeholder with no image behind it.
            raise ValueError("Send images as image_url parts.")
        if "image_url" in types and not types <= {
            "text",
            "image_url",
            "audio",
            "video",
        }:
            # They'd reach the chat template as raw special tokens.
            raise ValueError(
                "Only text, image_url and input_audio parts are supported together with images."
            )
        for i, part in enumerate(content):
            if part.get("type") != "image_url":
                continue
            if len(images) >= MAX_IMAGES:
                raise ValueError(f"At most {MAX_IMAGES} images per request.")
            ref = part.get("image_url")
            url = ref.get("url") if isinstance(ref, dict) else ref
            if not isinstance(url, str):
                raise ValueError("image_url part is missing its url.")
            try:
                blob = _image_bytes_from_url(url)
            except ValueError:
                raise
            except Exception as e:  # network errors, bad base64, ...
                raise ValueError(f"Could not load image_url: {e}") from e
            pixels += _check_image(blob)
            if pixels > MAX_REQUEST_PIXELS:
                raise ValueError(
                    f"The images add up to more than {MAX_REQUEST_PIXELS} pixels."
                )
            images.append(blob)
            content[i] = {"type": "image"}
    return images


def _decode(blob: bytes):
    """The RGB image, upright -- a phone photo's EXIF orientation applied, as
    HF's load_image does (its size was checked by extract_images)."""
    from PIL import Image, ImageOps

    image = Image.open(io.BytesIO(blob), formats=sorted(IMAGE_FORMATS))
    return ImageOps.exif_transpose(image).convert("RGB")


class UnifiedImageProcessor:
    """`Gemma4UnifiedImageProcessor` (gemma4_unified, the 12B) without torch:
    the image resized (aspect kept) to fit `max_soft_tokens` patches of
    (pooling_kernel_size * patch_size)^2 pixels, scaled to [0, 1], cut into
    those patches row by row, each flattened height x width x RGB, and padded
    to `max_soft_tokens` (positions (x, y), (-1, -1) for padding). HF's
    16 px patches merged 3x3 come out in exactly this order and layout."""

    def __init__(
        self,
        patch_size=16,
        max_soft_tokens=280,
        pooling_kernel_size=3,
        rescale_factor=1 / 255,
        **_,
    ):
        self.side = patch_size * pooling_kernel_size
        self.max_soft_tokens = max_soft_tokens
        self.rescale = rescale_factor

    def size(self, height: int, width: int) -> Tuple[int, int]:
        """HF's get_aspect_ratio_preserving_size, in merged-patch units."""
        side, n = self.side, self.max_soft_tokens
        factor = math.sqrt(n * side * side / (height * width))
        h, w = int(math.floor(factor * height / side)), int(
            math.floor(factor * width / side)
        )
        if h == 0 and w == 0:
            raise ValueError(f"image {width}x{height} is too small to patch")
        if h == 0:
            h, w = 1, min(int(math.floor(width / height)), n)
        elif w == 0:
            w, h = 1, min(int(math.floor(height / width)), n)
        return h * side, w * side

    def __call__(self, images, return_tensors="np"):
        from PIL import Image

        pixels, positions, counts = [], [], []
        for image in images:
            h, w = self.size(image.height, image.width)
            if (h, w) != (image.height, image.width):
                image = image.resize((w, h), Image.BICUBIC)
            a = np.asarray(image, dtype=np.float32) * self.rescale
            s = self.side
            gh, gw = h // s, w // s
            patches = (
                a.reshape(gh, s, gw, s, 3)
                .transpose(0, 2, 1, 3, 4)
                .reshape(gh * gw, s * s * 3)
            )
            pos = np.stack(
                np.meshgrid(np.arange(gw), np.arange(gh), indexing="xy"), -1
            ).reshape(-1, 2)
            pad = self.max_soft_tokens - len(patches)
            pixels.append(np.pad(patches, ((0, pad), (0, 0))))
            positions.append(np.pad(pos, ((0, pad), (0, 0)), constant_values=-1))
            counts.append(len(patches))
        return {
            "pixel_values": np.stack(pixels),
            "image_position_ids": np.stack(positions),
            "num_soft_tokens_per_image": counts,
        }


class ImageInputs:
    """Gemma 4 image preprocessing + prompt expansion + fusion."""

    def __init__(self, model, processor_config: dict):
        cfg = processor_config.get("image_processor", processor_config)
        kwargs = {
            k: cfg[k]
            for k in ("patch_size", "max_soft_tokens", "pooling_kernel_size")
            if k in cfg
        }
        if getattr(model, "unified", False):
            self.processor = UnifiedImageProcessor(
                rescale_factor=cfg.get("rescale_factor", 1 / 255), **kwargs
            )
        else:
            from transformers.models.gemma4.image_processing_pil_gemma4 import (
                Gemma4ImageProcessorPil,
            )

            self.processor = Gemma4ImageProcessorPil(**kwargs)
        self.model = model
        args = model.args
        self.image_token_id = args.image_token_id
        self.boi_token_id = args.boi_token_id
        self.eoi_token_id = args.eoi_token_id
        # Audio (E2B/E4B's conformer tower, the 12B's waveform frames): HF's
        # own feature extractor, so the features are exactly HF's.
        self.audio_token_id = getattr(args, "audio_token_id", None)
        self.boa_token_id = getattr(args, "boa_token_id", None)
        self.eoa_token_id = getattr(args, "eoa_token_index", None)
        self.unified = bool(getattr(model, "unified", False))
        self.audio_extractor = None
        fe = processor_config.get("feature_extractor")
        if getattr(model, "embed_audio", None) is not None and isinstance(fe, dict):
            fe = {
                k: v
                for k, v in fe.items()
                if k not in ("feature_extractor_type", "processor_class")
            }
            if self.unified:
                from transformers.models.gemma4_unified.feature_extraction_gemma4_unified import (
                    Gemma4UnifiedAudioFeatureExtractor as Extractor,
                )
            else:
                from transformers.models.gemma4.feature_extraction_gemma4 import (
                    Gemma4AudioFeatureExtractor as Extractor,
                )
            self.audio_extractor = Extractor(**fe)

    @property
    def accepts_audio(self) -> bool:
        return self.audio_extractor is not None and None not in (
            self.audio_token_id,
            self.boa_token_id,
            self.eoa_token_id,
        )

    @property
    def accepts_images(self) -> bool:
        return getattr(self.model, "embed_vision", None) is not None

    def audio_soft_tokens(self, mask) -> int:
        """Soft tokens of one clip from its feature mask, as HF's processor
        counts them: the conformer's two stride-2 convolutions (E2B/E4B),
        or one per frame (the 12B, no downsampling)."""
        mask = np.asarray(mask)
        if not self.unified:
            for _ in range(2):
                t = len(mask)
                mask = mask[::2][: (t + 2 - 3) // 2 + 1]
        return int(mask.sum())

    def build(
        self,
        prompt: List[int],
        images: List[bytes],
        audios: Optional[List[np.ndarray]] = None,
    ) -> Tuple[List[int], mx.array, List[int]]:
        """Returns (expanded token ids, input embeddings [L, H], cache key).
        `audios`: 16 kHz mono clips (extract_media), one per audio placeholder."""
        audios = audios or []
        n_placeholders = sum(1 for t in prompt if t == self.image_token_id)
        if n_placeholders != len(images):
            raise ValueError(
                f"Chat template produced {n_placeholders} image placeholder(s) "
                f"for {len(images)} image(s)."
            )
        if audios and not self.accepts_audio:
            raise ValueError(
                "This model does not accept audio inputs (no audio tower / feature extractor)."
            )
        n_audio = sum(
            1
            for t in prompt
            if self.audio_token_id is not None and t == self.audio_token_id
        )
        if n_audio != len(audios):
            raise ValueError(
                f"Chat template produced {n_audio} audio placeholder(s) for {len(audios)} audio clip(s)."
            )

        feats = {}
        n_soft = []
        if images:
            pil_images = [_decode(b) for b in images]
            feats = self.processor(images=pil_images, return_tensors="np")
            n_soft = [int(n) for n in feats["num_soft_tokens_per_image"]]
        keys = [
            _IMAGE_KEY_BASE + int.from_bytes(hashlib.sha256(b).digest()[:5], "big")
            for b in images
        ]
        audio_feats = None
        n_audio_soft = []
        audio_keys = []
        if audios:
            # Whole clips (each at most MAX_CLIP_SECONDS, extract_media):
            # never the extractor's own cut.
            audio_feats = self.audio_extractor(
                audios,
                sampling_rate=AUDIO_RATE,
                return_tensors="np",
                max_length=MAX_CLIP_SECONDS * AUDIO_RATE,
                truncation=False,
            )
            n_audio_soft = [
                self.audio_soft_tokens(m) for m in audio_feats["input_features_mask"]
            ]
            audio_keys = [
                _AUDIO_KEY_BASE
                + int.from_bytes(hashlib.sha256(a.tobytes()).digest()[:5], "big")
                for a in audios
            ]

        expanded, cache_key = [], []
        img = 0
        aud = 0
        for t in prompt:
            if self.audio_token_id is not None and t == self.audio_token_id:
                span = [self.audio_token_id] * n_audio_soft[aud]
                expanded += [self.boa_token_id] + span + [self.eoa_token_id]
                cache_key += (
                    [self.boa_token_id]
                    + [audio_keys[aud]] * n_audio_soft[aud]
                    + [self.eoa_token_id]
                )
                aud += 1
            elif t == self.image_token_id:
                span = [self.image_token_id] * n_soft[img]
                expanded += [self.boi_token_id] + span + [self.eoi_token_id]
                cache_key += (
                    [self.boi_token_id]
                    + [keys[img]] * n_soft[img]
                    + [self.eoi_token_id]
                )
                img += 1
            else:
                expanded.append(t)
                cache_key.append(t)

        fused, _ = self.model._fuse_multimodal_inputs(
            mx.array(expanded)[None],
            mx.array(feats["pixel_values"]) if images else None,
            mx.array(feats["image_position_ids"]) if images else None,
            mx.array(audio_feats["input_features"]) if audios else None,
            mx.array(audio_feats["input_features_mask"]) if audios else None,
        )
        embeddings = fused[0]
        mx.eval(embeddings)

        # The ids generation runs on must have image positions replaced by
        # pad, exactly like the fusion does internally: models with per-layer
        # embeddings (Gemma 4 E2B/E4B, hidden_size_per_layer_input > 0) derive
        # them from these ids, and HF computes them from the pad-substituted
        # ids. Passing the raw image-token ids here instead measurably
        # changed the output (last-token logits off by ~26) and the model
        # answered as if no image had been given.
        pad = self.model.language_model.model.config.pad_token_id
        soft = {self.image_token_id, self.audio_token_id} - {None}
        gen_ids = [pad if t in soft else t for t in expanded]
        return gen_ids, embeddings, cache_key


class Qwen35ImageInputs:
    """Qwen3.5 image preprocessing (as HF Qwen2VLImageProcessor), prompt
    expansion, fusion and mRoPE positions (as HF get_rope_index)."""

    # Lower than the checkpoint limit (16.7 MP) to keep prefill short.
    MAX_PIXELS = 1_048_576

    def __init__(self, model, processor_config: dict):
        cfg = processor_config.get("image_processor", processor_config)
        self.model = model
        self.patch = int(cfg.get("patch_size", 16))
        self.merge = int(cfg.get("merge_size", 2))
        self.temporal = int(cfg.get("temporal_patch_size", 2))
        size = cfg.get("size", {})
        self.min_pixels = int(size.get("shortest_edge", cfg.get("min_pixels", 65536)))
        self.max_pixels = min(
            int(size.get("longest_edge", cfg.get("max_pixels", self.MAX_PIXELS))),
            self.MAX_PIXELS,
        )
        self.mean = np.array(cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.std = np.array(cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.image_token_id = model.args.image_token_id

    def _resize(self, h: int, w: int) -> Tuple[int, int]:
        factor = self.patch * self.merge
        # Same limit as HF smart_resize. Thin images exceed the pixel cap.
        if max(h, w) / max(1, min(h, w)) > 200:
            raise ValueError(
                f"Image aspect ratio {max(h, w) / max(1, min(h, w)):.0f}:1 is over 200:1."
            )
        h_bar = max(factor, round(h / factor) * factor)
        w_bar = max(factor, round(w / factor) * factor)
        if h_bar * w_bar > self.max_pixels:
            beta = math.sqrt((h * w) / self.max_pixels)
            h_bar = max(factor, math.floor(h / beta / factor) * factor)
            w_bar = max(factor, math.floor(w / beta / factor) * factor)
        elif h_bar * w_bar < self.min_pixels:
            beta = math.sqrt(self.min_pixels / (h * w))
            h_bar = math.ceil(h * beta / factor) * factor
            w_bar = math.ceil(w * beta / factor) * factor
        while h_bar * w_bar > self.max_pixels and max(h_bar, w_bar) > factor:
            if h_bar >= w_bar:
                h_bar -= factor
            else:
                w_bar -= factor
        return h_bar, w_bar

    def _patches(self, image) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        from PIL import Image

        h, w = self._resize(image.height, image.width)
        image = image.convert("RGB").resize((w, h), Image.BICUBIC)
        x = (
            np.asarray(image, dtype=np.float32) / 255.0 - self.mean
        ) / self.std  # [H, W, C]
        x = np.repeat(x.transpose(2, 0, 1)[None], self.temporal, axis=0)  # [T, C, H, W]
        gt, gh, gw = 1, h // self.patch, w // self.patch
        m, p, t, c = self.merge, self.patch, self.temporal, x.shape[1]
        x = x.reshape(gt, t, c, gh // m, m, p, gw // m, m, p)
        x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return x.reshape(gt * gh * gw, c * t * p * p), (gt, gh, gw)

    def build(
        self, prompt: List[int], images: List[bytes]
    ) -> Tuple[List[int], mx.array, List[int]]:
        n_placeholders = sum(1 for t in prompt if t == self.image_token_id)
        if n_placeholders != len(images):
            raise ValueError(
                f"Chat template produced {n_placeholders} image placeholder(s) "
                f"for {len(images)} image(s)."
            )
        patches, grids = [], []
        for blob in images:
            pv, grid = self._patches(_decode(blob))
            patches.append(pv)
            grids.append(grid)
        keys = [
            _IMAGE_KEY_BASE + int.from_bytes(hashlib.sha256(b).digest()[:5], "big")
            for b in images
        ]

        expanded, cache_key, axes = [], [], [[], [], []]
        next_pos, img = 0, 0
        for tok in prompt:
            if tok != self.image_token_id:
                expanded.append(tok)
                cache_key.append(tok)
                for a in axes:
                    a.append(next_pos)
                next_pos += 1
                continue
            _, gh, gw = grids[img]
            lh, lw = gh // self.merge, gw // self.merge
            expanded += [self.image_token_id] * (lh * lw)
            cache_key += [keys[img]] * (lh * lw)
            for i in range(lh):
                for j in range(lw):
                    axes[0].append(next_pos)
                    axes[1].append(next_pos + i)
                    axes[2].append(next_pos + j)
            next_pos += max(lh, lw)
            img += 1

        embeddings = self.model.embed_with_images(
            mx.array(expanded)[None],
            mx.array(np.concatenate(patches)),
            mx.array(grids, dtype=mx.int32),
        )[0]
        mx.eval(embeddings)
        positions = mx.array(axes, dtype=mx.int32)
        self.media_positions = (positions, next_pos - len(expanded))
        return expanded, embeddings, cache_key


class Lfm3VlImageInputs(Qwen35ImageInputs):
    """LFM3-VL: Qwen3.5's image processing and expansion, without mRoPE."""

    def build(self, prompt, images):
        out = super().build(prompt, images)
        self.media_positions = None
        return out


class Lfm2VlImageInputs:
    """LFM2-VL image preprocessing (as HF Lfm2VlImageProcessor): a large
    image is cut into tile_size tiles on the grid closest to its aspect ratio,
    plus a thumbnail; a small one is resized whole. Prompt expansion follows
    Lfm2VlProcessor, with the image special tokens."""

    def __init__(self, model, processor_config: dict, token_ids: dict):
        cfg = processor_config.get("image_processor", processor_config)
        self.model = model
        self.patch = int(cfg.get("encoder_patch_size", 16))
        self.factor = int(cfg.get("downsample_factor", 2))
        self.tile = int(cfg.get("tile_size", 512))
        self.min_tiles = int(cfg.get("min_tiles", 2))
        self.max_tiles = int(cfg.get("max_tiles", 10))
        if not cfg.get("do_image_splitting", True):
            self.min_tiles = self.max_tiles = 1
        self.thumbnail = bool(cfg.get("use_thumbnail", True))
        self.min_tokens = int(cfg.get("min_image_tokens", 64))
        self.max_tokens = int(cfg.get("max_image_tokens", 256))
        self.tolerance = float(cfg.get("max_pixels_tolerance", 2.0))
        # PIL's filter number, as HF reads it (2 bilinear in older
        # checkpoints, 3 bicubic).
        self.resample = int(cfg.get("resample", 3))
        self.mean = np.array(cfg.get("image_mean", [0.5] * 3), dtype=np.float32)
        self.std = np.array(cfg.get("image_std", [0.5] * 3), dtype=np.float32)
        self.image_token_id = model.args.image_token_id
        self.ids = token_ids  # special token name -> id
        self.ratios = sorted(
            {
                (w, h)
                for n in range(self.min_tiles, self.max_tiles + 1)
                for w in range(1, n + 1)
                for h in range(1, n + 1)
                if self.min_tiles <= w * h <= self.max_tiles
            },
            key=lambda r: r[0] * r[1],
        )

    def _smart_resize(self, h: int, w: int) -> Tuple[int, int]:
        f = self.patch * self.factor
        lo, hi = self.min_tokens * f * f, self.max_tokens * f * f
        h_bar, w_bar = max(f, round(h / f) * f), max(f, round(w / f) * f)
        if h_bar * w_bar > hi:
            beta = math.sqrt(h * w / hi)
            h_bar = max(f, math.floor(h / beta / f) * f)
            w_bar = max(f, math.floor(w / beta / f) * f)
        elif h_bar * w_bar < lo:
            beta = math.sqrt(lo / (h * w))
            h_bar, w_bar = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
        return h_bar, w_bar

    def _too_large(self, h: int, w: int) -> bool:
        f = self.patch * self.factor
        h_bar, w_bar = max(self.patch, round(h / f) * f), max(
            self.patch, round(w / f) * f
        )
        return h_bar * w_bar > self.max_tokens * f * f * self.tolerance

    def _grid(self, h: int, w: int) -> Tuple[int, int]:
        """(columns, rows): HF find_closest_aspect_ratio."""
        aspect, best, best_diff = w / h, (1, 1), float("inf")
        for cols, rows in self.ratios:
            diff = abs(aspect - cols / rows)
            if diff < best_diff:
                best, best_diff = (cols, rows), diff
            elif (
                diff == best_diff and h * w > 0.5 * self.tile * self.tile * cols * rows
            ):
                best = (cols, rows)
        return best

    def _patches(self, image) -> Tuple[np.ndarray, int, int]:
        x = (np.asarray(image, dtype=np.float32) / 255.0 - self.mean) / self.std
        p = self.patch
        gh, gw = x.shape[0] // p, x.shape[1] // p
        x = x.reshape(gh, p, gw, p, 3).transpose(0, 2, 1, 3, 4)
        return x.reshape(gh * gw, p * p * 3), gh, gw

    def crops(self, image) -> Tuple[list, int, int, int]:
        """The crops [(patches, h, w)], the grid rows and columns, and the
        image tokens of the whole-image crop (single or thumbnail)."""
        from PIL import Image

        H, W = image.height, image.width
        new_h, new_w = self._smart_resize(H, W)
        rows = cols = 1
        out = []
        if self._too_large(H, W) and not self.min_tiles == self.max_tiles == 1:
            cols, rows = self._grid(H, W)
            big = image.resize(
                (cols * self.tile, rows * self.tile), Image.Resampling(self.resample)
            )
            for r in range(rows):
                for c in range(cols):
                    box = (
                        c * self.tile,
                        r * self.tile,
                        (c + 1) * self.tile,
                        (r + 1) * self.tile,
                    )
                    out.append(self._patches(big.crop(box)))
            if self.thumbnail and rows * cols > 1:
                out.append(
                    self._patches(
                        image.resize((new_w, new_h), Image.Resampling(self.resample))
                    )
                )
        else:
            out.append(
                self._patches(
                    image.resize((new_w, new_h), Image.Resampling(self.resample))
                )
            )
        n = math.ceil(new_h // self.patch / self.factor) * math.ceil(
            new_w // self.patch / self.factor
        )
        return out, rows, cols, n

    def build(
        self, prompt: List[int], images: List[bytes]
    ) -> Tuple[List[int], mx.array, List[int]]:
        n_placeholders = sum(1 for t in prompt if t == self.image_token_id)
        if n_placeholders != len(images):
            raise ValueError(
                f"Chat template produced {n_placeholders} image placeholder(s) "
                f"for {len(images)} image(s)."
            )
        keys = [
            _IMAGE_KEY_BASE + int.from_bytes(hashlib.sha256(b).digest()[:5], "big")
            for b in images
        ]
        per_tile = math.ceil(self.tile // self.patch / self.factor) ** 2
        expanded, cache_key, crops, img = [], [], [], 0
        for tok in prompt:
            if tok != self.image_token_id:
                expanded.append(tok)
                cache_key.append(tok)
                continue
            image_crops, rows, cols, n_image = self.crops(_decode(images[img]))
            crops += [(mx.array(p), h, w) for p, h, w in image_crops]
            spans = []  # (marker token or None, image tokens)
            if rows * cols > 1:
                for r in range(rows):
                    for c in range(cols):
                        spans.append(
                            (self.ids[f"<|img_row_{r + 1}_col_{c + 1}|>"], per_tile)
                        )
                if self.thumbnail:
                    spans.append((self.ids["<|img_thumbnail|>"], n_image))
            else:
                spans.append((None, n_image))
            seq = [self.ids["<|image_start|>"]]
            key = list(seq)
            for marker, n in spans:
                if marker is not None:
                    seq.append(marker)
                    key.append(marker)
                seq += [self.image_token_id] * n
                key += [keys[img]] * n
            seq.append(self.ids["<|image_end|>"])
            key.append(self.ids["<|image_end|>"])
            expanded += seq
            cache_key += key
            img += 1

        embeddings = self.model.embed_with_images(mx.array(expanded)[None], crops)[0]
        mx.eval(embeddings)
        return expanded, embeddings, cache_key


class MuseSparkImageInputs:
    """Muse Spark images (processors.muse_spark): each image placeholder of
    the prompt becomes <|image_start|>, one <|patch|> per image token and
    <|image_end|>; the vision rows go at the patch tokens (embed_inputs)."""

    def __init__(self, model, config: dict, token_ids: dict):
        from .processors.muse_spark import IMAGE_END, IMAGE_START, Processor

        self.model = model
        self.processor = Processor.from_config(config)
        self.patch_id = model.args.image_token_id
        self.start_id = token_ids[IMAGE_START]
        self.end_id = token_ids[IMAGE_END]

    def build(
        self, prompt: List[int], images: List[bytes]
    ) -> Tuple[List[int], mx.array, List[int]]:
        n_placeholders = sum(1 for t in prompt if t == self.patch_id)
        if n_placeholders != len(images):
            raise ValueError(
                f"Chat template produced {n_placeholders} image placeholder(s) "
                f"for {len(images)} image(s)."
            )
        pixel_values, counts = [], []
        for blob in images:
            pixels, n = self.processor.preprocess_image(
                np.asarray(_decode(blob).convert("RGB"))
            )
            pixel_values.append(pixels)
            counts.append(n)
        keys = [
            _IMAGE_KEY_BASE + int.from_bytes(hashlib.sha256(b).digest()[:5], "big")
            for b in images
        ]
        expanded, cache_key, img = [], [], 0
        for tok in prompt:
            if tok != self.patch_id:
                expanded.append(tok)
                cache_key.append(tok)
                continue
            expanded += [self.start_id] + [self.patch_id] * counts[img] + [self.end_id]
            cache_key += [self.start_id] + [keys[img]] * counts[img] + [self.end_id]
            img += 1
        embeddings = self.model.embed_inputs(
            mx.array(expanded), pixel_values=pixel_values
        )
        mx.eval(embeddings)
        return expanded, embeddings, cache_key


class _LazyTokenizer:
    """tokenizer.json, loaded at the first encode (video time stamps)."""

    def __init__(self, path):
        self.path, self.tok = path, None

    def encode(self, text, add_special_tokens=False):
        if self.tok is None:
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(self.path))
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids


class MuseGlimmerImageInputs:
    """Muse Glimmer images (processors.muse_glimmer): each <|patch|> the chat
    template puts for an image becomes <|image_start|>, one <|patch|> per
    image token and <|image_end|>; the vision rows go at the patch tokens
    (embed_with_images)."""

    # Lower than the checkpoint limit (4096 tokens) to keep prefill short,
    # as for Qwen3.5 and Qwen4.
    MAX_IMAGE_TOKENS = 1024

    def __init__(self, model, processor_config: dict, token_ids: dict, tokenizer=None):
        from .processors.muse_glimmer import IMAGE_END, IMAGE_START, Processor

        base = Processor.from_config(processor_config)
        self.processor = Processor(
            patch_size=base.patch_size,
            merge_size=base.merge_size,
            temporal_patch_size=base.temporal_patch_size,
            max_image_tokens=min(base.max_image_tokens, self.MAX_IMAGE_TOKENS),
            image_mean=base.image_mean,
            image_std=base.image_std,
        )
        self.model = model
        self.patch_id = model.args.image_token_id
        self.start_id = token_ids[IMAGE_START]
        self.end_id = token_ids[IMAGE_END]
        self.video = None
        video_id = getattr(model.args, "video_token_id", None)
        if (
            video_id is not None
            and tokenizer is not None
            and all(t in token_ids for t in (VIDEO_START, VIDEO_SEP, VIDEO_END))
        ):
            self.video = VideoProcessor.from_config(
                processor_config, model.args.vision_config or {}
            )
            # One ratio for the prompt and the tower (the vision config's,
            # else the processor's, as the reference resolves it).
            model.vision_tower.config.video_compression_ratio = (
                self.video.video_compression_ratio
            )
            self.video_id = video_id
            self.vstart, self.vsep, self.vend = (
                token_ids[VIDEO_START],
                token_ids[VIDEO_SEP],
                token_ids[VIDEO_END],
            )
            self.tokenizer = tokenizer

    @property
    def accepts_video(self) -> bool:
        return self.video is not None

    def _video_inputs(self, videos: List[bytes]):
        """Each video's patches, grid and prompt span (vid_start, per frame
        pair "Time: X.Xs" and its tokens, separators, vid_end)."""
        vp, out = self.video, []
        budget = MAX_VIDEO_TOKENS // max(1, len(videos))
        for blob in videos:

            def pick(total, fps, height, width):
                th, tw = vp.frame_grid(height, width)
                per_pair = vp.tokens_per_pair(
                    np.array([1, th // vp.patch_size, tw // vp.patch_size])
                )
                max_frames = min(
                    vp.num_frames,
                    vp.temporal_patch_size * max(1, budget // max(1, per_pair)),
                )
                indices = sample_frame_indices(
                    total, fps, vp.fps, max_frames, vp.temporal_patch_size
                )
                return indices, (th, tw)

            frames, indices, fps = decode_video(blob, pick)
            patches, grid, times = vp.preprocess(frames, indices, fps)
            n = vp.tokens_per_pair(grid)
            span, key_span = [self.vstart], [self.vstart]
            key = _IMAGE_KEY_BASE + int.from_bytes(
                hashlib.sha256(blob).digest()[:5], "big"
            )
            for g, ts in enumerate(times):
                stamp = self.tokenizer.encode(
                    f"Time: {ts:.1f}s", add_special_tokens=False
                )
                end = self.vsep if g < len(times) - 1 else self.vend
                span += stamp + [self.video_id] * n + [end]
                key_span += stamp + [key] * n + [end]
            out.append((patches, grid, span, key_span))
        return out

    def build(
        self, prompt: List[int], images: List[bytes], videos: List[bytes] = None
    ) -> Tuple[List[int], mx.array, List[int]]:
        videos = videos or []
        n_placeholders = sum(1 for t in prompt if t == self.patch_id)
        if n_placeholders != len(images):
            raise ValueError(
                f"Chat template produced {n_placeholders} image placeholder(s) "
                f"for {len(images)} image(s)."
            )
        if videos and self.video is None:
            raise ValueError("This model does not accept video inputs.")
        n_video = sum(
            1 for t in prompt if self.video is not None and t == self.video_id
        )
        if n_video != len(videos):
            raise ValueError(
                f"Chat template produced {n_video} video placeholder(s) for {len(videos)} video(s)."
            )
        vids = self._video_inputs(videos) if videos else []
        pixel_values, grids, counts = [], [], []
        merge = self.processor.merge_size**2
        for blob in images:
            pixels, grid = self.processor.preprocess_image(
                np.asarray(_decode(blob).convert("RGB"))
            )
            pixel_values.append(pixels)
            grids.append(grid)
            counts.append(int(grid.prod()) // merge)
        keys = [
            _IMAGE_KEY_BASE + int.from_bytes(hashlib.sha256(b).digest()[:5], "big")
            for b in images
        ]
        expanded, cache_key, img, vid = [], [], 0, 0
        for tok in prompt:
            if vids and tok == self.video_id:
                expanded += vids[vid][2]
                cache_key += vids[vid][3]
                vid += 1
                continue
            if tok != self.patch_id:
                expanded.append(tok)
                cache_key.append(tok)
                continue
            expanded += [self.start_id] + [self.patch_id] * counts[img] + [self.end_id]
            cache_key += [self.start_id] + [keys[img]] * counts[img] + [self.end_id]
            img += 1
        embeddings = self.model.embed_with_images(
            mx.array(expanded)[None],
            mx.array(np.concatenate(pixel_values)) if images else None,
            np.stack(grids) if images else None,
            mx.array(np.concatenate([v[0] for v in vids])) if vids else None,
            np.stack([v[1] for v in vids]) if vids else None,
        )[0]
        mx.eval(embeddings)
        return expanded, embeddings, cache_key


class Qwen4ImageInputs:
    """Qwen4 MoE images (models.qwen4_exp.processor): each <|image_pad|> of
    the prompt becomes one per image token; the vision rows and the image's
    mRoPE positions are set by the model's embed_inputs."""

    # Lower than the checkpoint limit (16.7 MP) to keep prefill short, as
    # for Qwen3.5.
    MAX_PIXELS = 1_048_576

    def __init__(self, model, config: dict, processor_config: dict):
        from .models.qwen4_exp.processor import Processor

        cfg = processor_config.get("image_processor", processor_config)
        size = cfg.get("size", {})
        base = Processor.from_config(config)
        self.model = model
        self.processor = Processor(
            patch_size=base.patch_size,
            merge_size=base.merge_size,
            min_pixels=int(size.get("shortest_edge", base.min_pixels)),
            max_pixels=min(
                int(size.get("longest_edge", base.max_pixels)), self.MAX_PIXELS
            ),
            image_mean=tuple(cfg.get("image_mean", base.image_mean)),
            image_std=tuple(cfg.get("image_std", base.image_std)),
        )
        self.image_token_id = model.args.image_token_id

    def build(
        self, prompt: List[int], images: List[bytes]
    ) -> Tuple[List[int], mx.array, List[int]]:
        n_placeholders = sum(1 for t in prompt if t == self.image_token_id)
        if n_placeholders != len(images):
            raise ValueError(
                f"Chat template produced {n_placeholders} image placeholder(s) "
                f"for {len(images)} image(s)."
            )
        # The model finds each image as a run of image tokens.
        if any(a == b == self.image_token_id for a, b in zip(prompt, prompt[1:])):
            raise ValueError("Two image placeholders with nothing between them.")
        pixel_values, counts = [], []
        for blob in images:
            pixels, n = self.processor.preprocess_image(
                np.asarray(_decode(blob).convert("RGB"))
            )
            pixel_values.append(pixels)
            counts.append(n)
        keys = [
            _IMAGE_KEY_BASE + int.from_bytes(hashlib.sha256(b).digest()[:5], "big")
            for b in images
        ]
        expanded, cache_key, img = [], [], 0
        for tok in prompt:
            if tok != self.image_token_id:
                expanded.append(tok)
                cache_key.append(tok)
                continue
            expanded += [self.image_token_id] * counts[img]
            cache_key += [keys[img]] * counts[img]
            img += 1
        # The whole prompt: the server feeds the part past its prompt cache,
        # and the model takes the image positions from there.
        embeddings = self.model.embed_inputs(
            mx.array(expanded)[None], pixel_values=pixel_values, whole_prompt=True
        )[0]
        mx.eval(embeddings)
        return expanded, embeddings, cache_key


def _special_token_ids(model_path) -> dict:
    """Added-token name -> id, from the model's tokenizer.json."""
    path = Path(model_path) / "tokenizer.json"
    if not path.exists():
        return {}
    added = json.loads(path.read_text()).get("added_tokens", [])
    return {t["content"]: t["id"] for t in added}


def vision_spans(cache_key: List[int]) -> List[Tuple[int, int]]:
    """[start, end) of each image's soft tokens, from a cache key built by
    ImageInputs.build (its image positions hold pseudo ids >= _IMAGE_KEY_BASE;
    images are always separated by their begin / end tokens)."""
    spans, start = [], None
    for i, t in enumerate(list(cache_key) + [0]):
        image = _IMAGE_KEY_BASE <= t < _AUDIO_KEY_BASE
        if image and start is None:
            start = i
        elif not image and start is not None:
            spans.append((start, i))
            start = None
    return spans


def load_image_inputs(model, model_path) -> Optional[ImageInputs]:
    """ImageInputs for a vision-capable Gemma 4, Qwen3.5, Qwen4, LFM2-VL, LFM3-VL,
    Muse Spark or Muse Glimmer model, else None."""
    if getattr(model, "model_type", None) in ("qwen4_moe", "qwen4_exp"):
        if "vision_tower" not in model.model:
            return None
        from .utils import _download, load_config

        path = Path(_download(str(model_path)))
        cfg_path = path / "preprocessor_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        return Qwen4ImageInputs(model, load_config(path), cfg)
    if getattr(model, "model_type", None) in ("qwen3_5", "qwen3_5_moe"):
        if getattr(model, "vision_tower", None) is None:
            return None
        from .utils import _download

        cfg_path = Path(_download(str(model_path))) / "preprocessor_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        return Qwen35ImageInputs(model, cfg)
    if getattr(model, "model_type", None) == "lfm3_vl":
        if getattr(model, "vision_tower", None) is None:
            return None
        from .utils import _download

        # Same patching and prompt expansion as Qwen3.5; LFM3 text positions are 1D.
        cfg_path = Path(_download(str(model_path))) / "processor_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        return Lfm3VlImageInputs(model, cfg)
    if getattr(model, "model_type", None) in ("lfm2_vl", "lfm2-vl"):
        if getattr(model, "vision_tower", None) is None:
            return None
        from .utils import _download

        path = Path(_download(str(model_path)))
        # The image settings: processor_config.json's image_processor, with
        # preprocessor_config.json over it (where older checkpoints keep them).
        cfg = {}
        for name in ("processor_config.json", "preprocessor_config.json"):
            if (path / name).exists():
                data = json.loads((path / name).read_text())
                cfg.update(data.get("image_processor", data))
        ids = _special_token_ids(path)
        # Without its image tokens a prompt can't be expanded: no image
        # inputs (a clear "doesn't accept images"), not a KeyError later.
        inputs = Lfm2VlImageInputs(model, cfg, ids)
        needed = {"<|image_start|>", "<|image_end|>", "<|img_thumbnail|>"}
        # A marker for every tile of every grid the settings allow.
        for cols, rows in inputs.ratios:
            needed |= {
                f"<|img_row_{r + 1}_col_{c + 1}|>"
                for r in range(rows)
                for c in range(cols)
            }
        if any(t not in ids for t in needed):
            return None
        return inputs
    if getattr(model, "model_type", None) == "muse_spark":
        if getattr(model.model, "vision_tower", None) is None:
            return None
        from .utils import _download, load_config

        path = Path(_download(str(model_path)))
        ids = _special_token_ids(path)
        if "<|image_start|>" not in ids or "<|image_end|>" not in ids:
            return None
        return MuseSparkImageInputs(model, load_config(path), ids)
    # A nested text_config names the text model muse_glimmer_text.
    if getattr(model, "model_type", None) in ("muse_glimmer", "muse_glimmer_text"):
        if getattr(model, "vision_tower", None) is None:
            return None
        from .utils import _download

        path = Path(_download(str(model_path)))
        ids = _special_token_ids(path)
        if "<|image_start|>" not in ids or "<|image_end|>" not in ids:
            return None
        cfg_path = path / "processor_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        tokenizer = None
        if (path / "tokenizer.json").exists():
            tokenizer = _LazyTokenizer(path / "tokenizer.json")
        return MuseGlimmerImageInputs(model, cfg, ids, tokenizer)
    if getattr(model, "model_type", None) not in ("gemma4", "gemma4_unified"):
        return None
    # Images, audio or both.
    if (
        getattr(model, "embed_vision", None) is None
        and getattr(model, "embed_audio", None) is None
    ):
        return None
    from .utils import _download

    cfg_path = Path(_download(str(model_path))) / "processor_config.json"
    if not cfg_path.exists():
        return None
    return ImageInputs(model, json.loads(cfg_path.read_text()))
