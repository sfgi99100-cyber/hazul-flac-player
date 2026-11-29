"""SHOUTcast v1 Raw FLAC -> Standard HTTP FLAC Relay & Web Player Server.

Connects to a SHOUTcast v1 ICY stream (e.g. http://live03.inlive.co.kr:14090/),
strips ICY metadata (icy-metaint) while extracting live StreamTitle updates,
locates the first CRC-8-verified FLAC frame boundary, synthesizes a standard
42-byte fLaC + STREAMINFO header, and serves standard HTTP/1.1 audio/flac
for web browsers and external players (PotPlayer, foobar2000, VLC, BASS).
"""

import argparse
import json
import os
import re
import socket
import struct
import subprocess
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_STREAM_URL = os.environ.get("DEFAULT_STREAM_URL", "http://live03.inlive.co.kr:14090/")
ALLOWED_HOST_SUFFIXES = tuple(
    s.strip().lower()
    for s in os.environ.get("ALLOWED_HOST_SUFFIXES", "inlive.co.kr").split(",")
    if s.strip()
)
BASE_DIR = Path(__file__).resolve().parent

SAMPLE_RATE_TABLE = {
    1: 88200,
    2: 176400,
    3: 192000,
    4: 8000,
    5: 16000,
    6: 22050,
    7: 24000,
    8: 32000,
    9: 44100,
    10: 48000,
    11: 96000,
}

BPS_TABLE = {
    1: 8,
    2: 12,
    4: 16,
    5: 20,
    6: 24,
    7: 32,
}

BLOCK_SIZE_TABLE = {
    1: 192,
    2: 576,
    3: 1152,
    4: 2304,
    5: 4608,
    8: 256,
    9: 512,
    10: 1024,
    11: 2048,
    12: 4096,
    13: 8192,
    14: 16384,
    15: 32768,
}

_STATUS_LOCK = threading.Lock()
_LATEST_STATUS: dict[str, object] = {
    "url": DEFAULT_STREAM_URL,
    "connected": False,
    "codec": "",
    "icy_name": "",
    "icy_genre": "",
    "icy_br": "",
    "song_title": "",
    "sample_rate": 0,
    "bits_per_sample": 0,
    "channels": 0,
    "error": "",
    "updated_at": 0.0,
}


def update_status(**kwargs: object) -> None:
    with _STATUS_LOCK:
        _LATEST_STATUS.update(kwargs)
        _LATEST_STATUS["updated_at"] = time.time()


def get_status() -> dict[str, object]:
    with _STATUS_LOCK:
        return dict(_LATEST_STATUS)


def flac_crc8(data: bytes) -> int:
    """Compute FLAC frame header CRC-8 (polynomial 0x07)."""
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def decode_utf8_number_len(buf: bytes, pos: int) -> int | None:
    """Return byte length of FLAC's UTF-8-like coded sample/frame number, or None."""
    if pos >= len(buf):
        return None
    b0 = buf[pos]
    if b0 < 0x80:
        return 1
    if (b0 & 0xE0) == 0xC0:
        n = 2
    elif (b0 & 0xF0) == 0xE0:
        n = 3
    elif (b0 & 0xF8) == 0xF0:
        n = 4
    elif (b0 & 0xFC) == 0xF8:
        n = 5
    elif (b0 & 0xFE) == 0xFC:
        n = 6
    elif b0 == 0xFE:
        n = 7
    else:
        return None
    if pos + n > len(buf):
        return None
    for k in range(1, n):
        if (buf[pos + k] & 0xC0) != 0x80:
            return None
    return n


def parse_flac_frame_header(
    buf: bytes,
    pos: int,
    fallback_sr: int = 0,
    fallback_bps: int = 0,
) -> tuple[int, int, int, int] | None:
    """Validate FLAC frame header at buf[pos] via CRC-8.

    Returns (sample_rate, channels, bits_per_sample, block_size) or None.
    """
    if pos + 6 > len(buf):
        return None
    if buf[pos] != 0xFF or (buf[pos + 1] & 0xFE) != 0xF8:
        return None
    if (buf[pos + 3] & 0x01) != 0:
        return None

    bs_code = (buf[pos + 2] >> 4) & 0x0F
    sr_code = buf[pos + 2] & 0x0F
    ch_code = (buf[pos + 3] >> 4) & 0x0F
    bps_code = (buf[pos + 3] >> 1) & 0x07

    if bs_code == 0 or sr_code == 15 or ch_code > 10 or bps_code in (3, 7):
        return None

    num_len = decode_utf8_number_len(buf, pos + 4)
    if num_len is None:
        return None

    cur = pos + 4 + num_len

    if bs_code == 6:
        if cur + 1 >= len(buf):
            return None
        block_size = buf[cur] + 1
        cur += 1
    elif bs_code == 7:
        if cur + 2 >= len(buf):
            return None
        block_size = struct.unpack_from(">H", buf, cur)[0] + 1
        cur += 2
    else:
        block_size = BLOCK_SIZE_TABLE.get(bs_code, 4096)

    if sr_code == 12:
        if cur + 1 >= len(buf):
            return None
        sample_rate = buf[cur] * 1000
        cur += 1
    elif sr_code == 13:
        if cur + 2 >= len(buf):
            return None
        sample_rate = struct.unpack_from(">H", buf, cur)[0]
        cur += 2
    elif sr_code == 14:
        if cur + 2 >= len(buf):
            return None
        sample_rate = struct.unpack_from(">H", buf, cur)[0] * 10
        cur += 2
    elif sr_code == 0:
        if fallback_sr <= 0:
            return None
        sample_rate = fallback_sr
    else:
        sample_rate = SAMPLE_RATE_TABLE[sr_code]

    if cur >= len(buf):
        return None

    expected_crc = buf[cur]
    if flac_crc8(buf[pos:cur]) != expected_crc:
        return None

    channels = (ch_code + 1) if ch_code < 8 else 2
    bits_per_sample = fallback_bps if bps_code == 0 else BPS_TABLE[bps_code]
    if bits_per_sample <= 0 or sample_rate <= 0:
        return None

    return sample_rate, channels, bits_per_sample, block_size


def find_first_flac_frame(buf: bytes) -> tuple[int, int, int, int, int] | None:
    """Scan buffer for the first CRC-8-verified FLAC frame."""
    for i in range(len(buf) - 10):
        if buf[i] == 0xFF and (buf[i + 1] & 0xFE) == 0xF8:
            parsed = parse_flac_frame_header(buf, i)
            if parsed is not None:
                sr, ch, bps, bs = parsed
                return i, sr, ch, bps, bs
    return None


def build_flac_streaminfo_bytes(
    sample_rate: int,
    channels: int,
    bits_per_sample: int,
    block_size: int = 4096,
) -> bytes:
    """Build the 34-byte FLAC STREAMINFO payload."""
    min_bs = max(16, min(65535, block_size))
    max_bs = max(min_bs, min(65535, block_size))
    packed_info = (
        ((sample_rate & 0xFFFFF) << 44)
        | (((channels - 1) & 0x7) << 41)
        | (((bits_per_sample - 1) & 0x1F) << 36)
    )
    return (
        struct.pack(">HH", min_bs, max_bs)
        + b"\x00\x00\x00"  # min_frame_size
        + b"\x00\x00\x00"  # max_frame_size
        + struct.pack(">Q", packed_info)
        + b"\x00" * 16     # MD5 (unknown for live stream)
    )


def build_flac_streaminfo_header(
    sample_rate: int,
    channels: int,
    bits_per_sample: int,
    block_size: int = 4096,
) -> bytes:
    """Build a standard 42-byte fLaC + STREAMINFO metadata header."""
    return b"fLaC\x80\x00\x00\x22" + build_flac_streaminfo_bytes(
        sample_rate, channels, bits_per_sample, block_size
    )


def _make_ogg_crc_table() -> list[int]:
    table = []
    for i in range(256):
        r = i << 24
        for _ in range(8):
            r = ((r << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if (r & 0x80000000) else (r << 1) & 0xFFFFFFFF
        table.append(r)
    return table


_OGG_CRC_TABLE = _make_ogg_crc_table()


def ogg_crc32(data: bytes) -> int:
    crc = 0
    for b in data:
        crc = ((crc << 8) ^ _OGG_CRC_TABLE[((crc >> 24) ^ b) & 0xFF]) & 0xFFFFFFFF
    return crc


ADTS_SR_TABLE = [
    96000, 88200, 64000, 48000, 44100, 32000,
    24000, 22050, 16000, 12000, 11025, 8000, 7350,
]


def find_first_adts_frame(buf: bytes) -> tuple[int, int, int] | None:
    """Find first valid AAC ADTS sync frame; return (offset, sample_rate, channels)."""
    for i in range(len(buf) - 7):
        if buf[i] == 0xFF and (buf[i + 1] & 0xF6) == 0xF0:
            sr_idx = (buf[i + 2] >> 2) & 0x0F
            if sr_idx >= len(ADTS_SR_TABLE):
                continue
            ch = ((buf[i + 2] & 0x01) << 2) | ((buf[i + 3] >> 6) & 0x03)
            frame_len = ((buf[i + 3] & 0x03) << 11) | (buf[i + 4] << 3) | ((buf[i + 5] >> 5) & 0x07)
            if frame_len < 7 or i + frame_len + 2 > len(buf):
                continue
            # Cross-check next ADTS sync word
            if buf[i + frame_len] == 0xFF and (buf[i + frame_len + 1] & 0xF6) == 0xF0:
                return i, ADTS_SR_TABLE[sr_idx], ch or 2
    return None


def build_ogg_page(
    serial: int,
    seq: int,
    granule_pos: int,
    header_type: int,
    packet: bytes,
) -> bytes:
    """Wrap a single packet into a valid Ogg page with CRC-32."""
    n = len(packet)
    segments = [255] * (n // 255)
    segments.append(n % 255)
    hdr_wo_crc = (
        b"OggS\x00"
        + struct.pack("<BqIIIB", header_type, granule_pos, serial, seq, 0, len(segments))
        + bytes(segments)
    )
    crc = ogg_crc32(hdr_wo_crc + packet)
    hdr = hdr_wo_crc[:22] + struct.pack("<I", crc) + hdr_wo_crc[26:]
    return hdr + packet


def parse_icy_headers(raw_header: bytes) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw_header.decode("utf-8", errors="replace").splitlines()[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return headers


def decode_icy_meta(meta_bytes: bytes) -> str:
    txt = meta_bytes.rstrip(b"\x00").decode("utf-8", errors="replace")
    m = re.search(r"StreamTitle='(.*?)';", txt)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"StreamTitle='([^']*)", txt)
    return m2.group(1).strip() if m2 else ""


def open_shoutcast_stream(stream_url: str, timeout: float = 8.0):
    """Connect to SHOUTcast v1/HTTP stream and yield (headers, audio_chunk_generator)."""
    parsed = urllib.parse.urlparse(stream_url)
    host = parsed.hostname
    if not host:
        raise ValueError("유효하지 않은 URL입니다.")
    host_l = host.lower()
    if ALLOWED_HOST_SUFFIXES and not any(
        host_l == suf or host_l.endswith("." + suf) for suf in ALLOWED_HOST_SUFFIXES
    ):
        raise ValueError("허용되지 않은 스트림 호스트입니다.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    sock = socket.create_connection((host, port), timeout=timeout)
    req = (
        f"GET {path} HTTP/1.0\r\n"
        f"Host: {host}:{port}\r\n"
        f"User-Agent: WinampMPEG/5.0\r\n"
        f"Icy-MetaData: 1\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")
    sock.sendall(req)

    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            sock.close()
            raise ConnectionError("스트림 서버에서 헤더를 받지 못했습니다.")
        buf += chunk
        if len(buf) > 32768:
            sock.close()
            raise ValueError("응답 헤더가 너무 큽니다.")

    hdr_end = buf.find(b"\r\n\r\n")
    headers = parse_icy_headers(buf[:hdr_end])
    initial_body = buf[hdr_end + 4 :]
    metaint = int(headers.get("icy-metaint", "0") or "0")

    def iter_audio():
        nonlocal initial_body
        pending = initial_body
        initial_body = b""
        audio_rem = metaint
        try:
            while True:
                if metaint > 0:
                    while len(pending) < audio_rem:
                        if pending:
                            yield pending
                            audio_rem -= len(pending)
                            pending = b""
                        chunk = sock.recv(8192)
                        if not chunk:
                            return
                        pending = chunk
                    if audio_rem > 0:
                        yield pending[:audio_rem]
                        pending = pending[audio_rem:]
                    # Read 1-byte metadata length
                    while len(pending) < 1:
                        chunk = sock.recv(4096)
                        if not chunk:
                            return
                        pending += chunk
                    meta_len = pending[0] * 16
                    pending = pending[1:]
                    if meta_len > 0:
                        while len(pending) < meta_len:
                            chunk = sock.recv(4096)
                            if not chunk:
                                return
                            pending += chunk
                        title = decode_icy_meta(pending[:meta_len])
                        pending = pending[meta_len:]
                        if title:
                            update_status(song_title=title)
                    audio_rem = metaint
                else:
                    if pending:
                        yield pending
                        pending = b""
                    chunk = sock.recv(8192)
                    if not chunk:
                        return
                    yield chunk
        finally:
            sock.close()

    return headers, iter_audio()


class RelayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _log_req(self, note: str = "") -> None:
        try:
            log_path = BASE_DIR / "debug.log"
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%H:%M:%S')}] {self.command} {self.path} {note} | UA={self.headers.get('User-Agent','')} | Range={self.headers.get('Range','')}\n")
        except Exception:
            pass

    def _send_json(self, code: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self) -> None:
        self._log_req("HEAD")
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/play.flac", "/stream.flac", "/play.ogg", "/stream.ogg", "/play", "/stream", "/play.aac", "/play.aac96", "/play.wav"):
            if parsed.path.endswith(".ogg"):
                ctype = "audio/ogg"
            elif parsed.path.endswith(".aac") or parsed.path.endswith(".aac96"):
                ctype = "audio/aac"
            elif parsed.path.endswith(".wav"):
                ctype = "audio/wav"
            else:
                ctype = "audio/flac"
            raw = (
                b"HTTP/1.0 200 OK\r\n"
                + f"Content-Type: {ctype}\r\n".encode("ascii")
                + b"Cache-Control: no-cache, no-store\r\n"
                + b"Accept-Ranges: none\r\n"
                + b"Connection: close\r\n\r\n"
            )
            self.wfile.write(raw)
            self.wfile.flush()
            self.close_connection = True
            return
        if parsed.path in ("/listen.m3u", "/listen.pls"):
            ctype = "audio/x-mpegurl; charset=utf-8" if parsed.path == "/listen.m3u" else "audio/x-scpls; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if parsed.path in ("/", "/index.html"):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_GET(self) -> None:
        self._log_req("GET_IN")
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (BASE_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/status":
            self._send_json(HTTPStatus.OK, get_status())
            return

        if parsed.path == "/play":
            self._handle_auto_stream(DEFAULT_STREAM_URL)
            return

        if parsed.path == "/stream":
            qs = urllib.parse.parse_qs(parsed.query)
            target_url = (qs.get("url") or [DEFAULT_STREAM_URL])[0].strip() or DEFAULT_STREAM_URL
            self._handle_auto_stream(target_url)
            return

        if parsed.path == "/play.flac":
            self._handle_flac_stream(DEFAULT_STREAM_URL)
            return

        if parsed.path == "/play.ogg":
            self._handle_ogg_flac_stream(DEFAULT_STREAM_URL)
            return

        if parsed.path == "/play.aac":
            self._handle_transcoded_stream(DEFAULT_STREAM_URL, "aac")
            return

        if parsed.path == "/play.aac96":
            self._handle_transcoded_stream(DEFAULT_STREAM_URL, "aac96")
            return

        if parsed.path == "/play.wav":
            self._handle_transcoded_stream(DEFAULT_STREAM_URL, "wav")
            return

        if parsed.path == "/stream.ogg":
            qs = urllib.parse.parse_qs(parsed.query)
            target_url = (qs.get("url") or [DEFAULT_STREAM_URL])[0].strip() or DEFAULT_STREAM_URL
            self._handle_ogg_flac_stream(target_url)
            return

        if parsed.path in ("/listen.m3u", "/listen.pls"):
            qs = urllib.parse.parse_qs(parsed.query)
            target_url = (qs.get("url") or [DEFAULT_STREAM_URL])[0].strip() or DEFAULT_STREAM_URL
            host_hdr = self.headers.get("Host") or "127.0.0.1:18090"
            scheme = self.headers.get("X-Forwarded-Proto") or "http"
            stream_link = (
                f"{scheme}://{host_hdr}/play.ogg"
                if target_url == DEFAULT_STREAM_URL
                else f"{scheme}://{host_hdr}/stream?url={urllib.parse.quote(target_url, safe='')}"
            )
            if parsed.path == "/listen.m3u":
                body = f"#EXTM3U\n#EXTINF:-1,Hazul Music Broadcast (FLAC Lossless)\n{stream_link}\n".encode("utf-8")
                ctype = "audio/x-mpegurl; charset=utf-8"
                fname = "hazul_flac.m3u"
            else:
                body = (
                    f"[playlist]\nNumberOfEntries=1\nFile1={stream_link}\n"
                    f"Title1=Hazul Music Broadcast (FLAC Lossless)\nLength1=-1\nVersion=2\n"
                ).encode("utf-8")
                ctype = "audio/x-scpls; charset=utf-8"
                fname = "hazul_flac.pls"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/stream.flac":
            qs = urllib.parse.parse_qs(parsed.query)
            target_url = (qs.get("url") or [DEFAULT_STREAM_URL])[0].strip() or DEFAULT_STREAM_URL
            self._handle_flac_stream(target_url)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def _handle_flac_stream(self, target_url: str) -> None:
        try:
            headers, audio_gen = open_shoutcast_stream(target_url)
        except Exception as exc:
            update_status(url=target_url, connected=False, error=str(exc))
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return

        ctype_in = headers.get("content-type", "").lower()
        if ctype_in and "flac" not in ctype_in:
            # Not a raw FLAC stream (e.g. Opus/Ogg/AAC/MP3) -> auto-detect relay
            update_status(
                url=target_url,
                connected=True,
                icy_name=headers.get("icy-name", ""),
                icy_genre=headers.get("icy-genre", ""),
                icy_br=headers.get("icy-br", ""),
                error="",
            )
            self._relay_non_flac(ctype_in, audio_gen)
            return

        # Buffer until we find fLaC magic or a CRC-8-verified FLAC frame
        sync_buf = b""
        found_header = False
        header_bytes = b""
        initial_tail = b""
        sr = 0

        try:
            for chunk in audio_gen:
                sync_buf += chunk
                if b"fLaC" in sync_buf[:64]:
                    idx = sync_buf.find(b"fLaC")
                    found_header = True
                    initial_tail = sync_buf[idx:]
                    break

                res = find_first_flac_frame(sync_buf)
                if res is not None:
                    off, sr, ch, bps, bs = res
                    header_bytes = build_flac_streaminfo_header(sr, ch, bps, bs)
                    initial_tail = sync_buf[off:]
                    update_status(codec="FLAC", sample_rate=sr, channels=ch, bits_per_sample=bps)
                    found_header = True
                    break

                if len(sync_buf) > 131072:
                    raise ValueError("유효한 FLAC 프레임을 찾지 못했습니다.")

            if not found_header:
                raise ConnectionError("FLAC 프레임을 찾기 전에 스트림이 종료되었습니다.")

            self._log_req(f"FLAC_STREAM sr={sr if found_header else 0}")
            raw_hdr = (
                b"HTTP/1.0 200 OK\r\n"
                b"Content-Type: audio/flac\r\n"
                b"Cache-Control: no-cache, no-store\r\n"
                b"Accept-Ranges: none\r\n"
                b"Connection: close\r\n\r\n"
            )
            self.wfile.write(raw_hdr)

            if header_bytes:
                self.wfile.write(header_bytes)
            if initial_tail:
                self.wfile.write(initial_tail)
            self.wfile.flush()

            for chunk in audio_gen:
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            update_status(connected=False, error=str(exc))
        finally:
            self.close_connection = True

    def _handle_transcoded_stream(self, target_url: str, fmt: str) -> None:
        """Relay FLAC stream through ffmpeg into iOS-compatible AAC (320k) or lossless WAV."""
        try:
            headers, audio_gen = open_shoutcast_stream(target_url)
        except Exception as exc:
            update_status(url=target_url, connected=False, error=str(exc))
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return

        ctype_in = headers.get("content-type", "").lower()
        is_flac = (not ctype_in) or ("flac" in ctype_in)
        update_status(
            url=target_url,
            connected=True,
            icy_name=headers.get("icy-name", ""),
            icy_genre=headers.get("icy-genre", ""),
            icy_br=headers.get("icy-br", ""),
            error="",
        )

        sync_buf = b""
        sr = ch = bps = bs = 0
        if is_flac:
            found = False
            try:
                for chunk in audio_gen:
                    sync_buf += chunk
                    res = find_first_flac_frame(sync_buf)
                    if res is not None:
                        off, sr, ch, bps, bs = res
                        sync_buf = build_flac_streaminfo_header(sr, ch, bps, bs) + sync_buf[off:]
                        found = True
                        break
                    if len(sync_buf) > 131072:
                        raise ValueError("유효한 FLAC 프레임을 찾지 못했습니다.")
                if not found:
                    raise ConnectionError("FLAC 프레임을 찾기 전에 스트림이 종료되었습니다.")
            except Exception as exc:
                update_status(connected=False, error=str(exc))
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return
            in_fmt_args = ["-f", "flac"]
        else:
            # Non-FLAC stream (e.g. 1440k AAC / Opus / Ogg / MP3) -> let ffmpeg auto-detect input
            ch = 2
            sr = 48000
            bps = 24
            try:
                for chunk in audio_gen:
                    sync_buf += chunk
                    if "aac" in ctype_in:
                        res = find_first_adts_frame(sync_buf)
                        if res is not None:
                            sync_buf = sync_buf[res[0]:]
                            sr, ch = res[1], res[2]
                            break
                    elif "ogg" in ctype_in or "opus" in ctype_in:
                        idx = sync_buf.find(b"OggS")
                        if idx != -1:
                            sync_buf = sync_buf[idx:]
                            break
                    else:
                        break
                    if len(sync_buf) > 65536:
                        break
            except Exception as exc:
                update_status(connected=False, error=str(exc))
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return
            in_fmt_args = []

        if fmt in ("aac", "aac96"):
            out_ctype = "audio/aac"
            br = "96k" if fmt == "aac96" else "320k"
            label = "AAC 96k (데이터 절약)" if fmt == "aac96" else "AAC 320k (iOS)"
            ff_args = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                *in_fmt_args, "-i", "pipe:0",
                "-vn", "-c:a", "aac", "-b:a", br, "-ar", "48000", "-f", "adts", "pipe:1",
            ]
            update_status(codec=label, sample_rate=48000, channels=ch, bits_per_sample=0)
        else:
            out_ctype = "audio/wav"
            ff_args = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                *in_fmt_args, "-i", "pipe:0",
                "-vn", "-c:a", "pcm_s24le", "-f", "wav", "pipe:1",
            ]
            update_status(codec="WAV (무손실)", sample_rate=sr, channels=ch, bits_per_sample=bps)

        proc = subprocess.Popen(
            ff_args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def feed_stdin() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(sync_buf)
                for chunk in audio_gen:
                    proc.stdin.write(chunk)
                proc.stdin.close()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        feeder = threading.Thread(target=feed_stdin, daemon=True)
        feeder.start()

        try:
            self.wfile.write(
                b"HTTP/1.0 200 OK\r\n"
                + f"Content-Type: {out_ctype}\r\n".encode("ascii")
                + b"Cache-Control: no-cache, no-store\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n"
            )
            self.wfile.flush()
            assert proc.stdout is not None
            while True:
                out_chunk = proc.stdout.read(4096)
                if not out_chunk:
                    break
                self.wfile.write(out_chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            try:
                proc.kill()
            except Exception:
                pass
            self.close_connection = True
        try:
            headers, audio_gen = open_shoutcast_stream(target_url)
        except Exception as exc:
            update_status(url=target_url, connected=False, error=str(exc))
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return

        ctype_in = headers.get("content-type", "").lower()
        if ctype_in and "flac" not in ctype_in:
            # Not a raw FLAC stream (e.g. Opus/Ogg/AAC/MP3) -> auto-detect relay
            update_status(
                url=target_url,
                connected=True,
                icy_name=headers.get("icy-name", ""),
                icy_genre=headers.get("icy-genre", ""),
                icy_br=headers.get("icy-br", ""),
                error="",
            )
            self._relay_non_flac(ctype_in, audio_gen)
            return

        sync_buf = b""
        sr = ch = bps = bs = 0
        found = False

        try:
            for chunk in audio_gen:
                sync_buf += chunk
                res = find_first_flac_frame(sync_buf)
                if res is not None:
                    off, sr, ch, bps, bs = res
                    sync_buf = sync_buf[off:]
                    update_status(codec="FLAC", sample_rate=sr, channels=ch, bits_per_sample=bps)
                    found = True
                    break
                if len(sync_buf) > 131072:
                    raise ValueError("유효한 FLAC 프레임을 찾지 못했습니다.")

            if not found:
                raise ConnectionError("FLAC 프레임을 찾기 전에 스트림이 종료되었습니다.")

            self._log_req(f"OGG_FLAC_STREAM sr={sr} bps={bps}")
            raw_hdr = (
                b"HTTP/1.0 200 OK\r\n"
                b"Content-Type: audio/ogg\r\n"
                b"Cache-Control: no-cache, no-store\r\n"
                b"Accept-Ranges: none\r\n"
                b"Connection: close\r\n\r\n"
            )
            self.wfile.write(raw_hdr)

            serial = int(time.time()) & 0x7FFFFFFF
            streaminfo = build_flac_streaminfo_bytes(sr, ch, bps, bs)
            bos_packet = b"\x7fFLAC\x01\x00\x00\x01fLaC\x00\x00\x00\x22" + streaminfo
            vorbis_packet = b"\x84\x00\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00"

            self.wfile.write(build_ogg_page(serial, 0, 0, 0x02, bos_packet))
            self.wfile.write(build_ogg_page(serial, 1, 0, 0x00, vorbis_packet))
            self.wfile.flush()

            seq = 2
            granule = 0
            cur_bs = bs

            for chunk in audio_gen:
                sync_buf += chunk
                # Find next matching FLAC frame boundary
                search_pos = 16
                while search_pos <= len(sync_buf) - 10:
                    if sync_buf[search_pos] == 0xFF and (sync_buf[search_pos + 1] & 0xFE) == 0xF8:
                        parsed = parse_flac_frame_header(
                            sync_buf, search_pos, fallback_sr=sr, fallback_bps=bps
                        )
                        if parsed is not None and parsed[0] == sr and parsed[1] == ch and parsed[2] == bps:
                            frame = sync_buf[:search_pos]
                            sync_buf = sync_buf[search_pos:]
                            granule += cur_bs
                            cur_bs = parsed[3]
                            self.wfile.write(build_ogg_page(serial, seq, granule, 0x00, frame))
                            self.wfile.flush()
                            seq += 1
                            search_pos = 16
                            continue
                    search_pos += 1
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            update_status(connected=False, error=str(exc))
        finally:
            self.close_connection = True

    def _handle_auto_stream(self, target_url: str) -> None:
        """Auto-detect FLAC, AAC (ADTS), Opus (Ogg), or MP3 and relay cleanly."""
        try:
            headers, audio_gen = open_shoutcast_stream(target_url)
        except Exception as exc:
            update_status(url=target_url, connected=False, error=str(exc))
            self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return

        ctype_in = headers.get("content-type", "").lower()
        update_status(
            url=target_url,
            connected=True,
            icy_name=headers.get("icy-name", ""),
            icy_genre=headers.get("icy-genre", ""),
            icy_br=headers.get("icy-br", ""),
            error="",
        )

        # If FLAC, reuse FLAC header synthesis
        if "flac" in ctype_in:
            self._relay_flac_from_gen(audio_gen)
            return

        self._relay_non_flac(ctype_in, audio_gen)

    def _relay_non_flac(self, ctype_in: str, audio_gen) -> None:
        # AAC / AAC+ (ADTS sync)
        if "aac" in ctype_in:
            sync_buf = b""
            sr = ch = 0
            tail = b""
            try:
                for chunk in audio_gen:
                    sync_buf += chunk
                    res = find_first_adts_frame(sync_buf)
                    if res is not None:
                        off, sr, ch = res
                        tail = sync_buf[off:]
                        break
                    if len(sync_buf) > 65536:
                        tail = sync_buf
                        break
                update_status(codec="AAC", sample_rate=sr, channels=ch, bits_per_sample=0)
                self.wfile.write(
                    b"HTTP/1.0 200 OK\r\nContent-Type: audio/aac\r\n"
                    b"Cache-Control: no-cache, no-store\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n"
                )
                if tail:
                    self.wfile.write(tail)
                self.wfile.flush()
                for chunk in audio_gen:
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:
                update_status(connected=False, error=str(exc))
            finally:
                self.close_connection = True
            return

        # Ogg / Opus or MP3 passthrough (aligned to OggS page if Ogg)
        is_ogg = "ogg" in ctype_in or "opus" in ctype_in
        out_ctype = "audio/ogg" if is_ogg else (ctype_in or "audio/mpeg")
        codec_label = "Opus/Ogg" if is_ogg else ("MP3" if "mpeg" in out_ctype else out_ctype)
        try:
            first_buf = b""
            for chunk in audio_gen:
                first_buf += chunk
                if is_ogg:
                    idx = first_buf.find(b"OggS")
                    if idx != -1:
                        first_buf = first_buf[idx:]
                        if b"OpusHead" in first_buf[:128]:
                            codec_label = "Opus"
                            update_status(sample_rate=48000, channels=2, bits_per_sample=0)
                        break
                    if len(first_buf) > 65536:
                        break
                else:
                    break
            update_status(codec=codec_label)
            self.wfile.write(
                b"HTTP/1.0 200 OK\r\n"
                + f"Content-Type: {out_ctype}\r\n".encode("ascii")
                + b"Cache-Control: no-cache, no-store\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n"
            )
            if first_buf:
                self.wfile.write(first_buf)
            self.wfile.flush()
            for chunk in audio_gen:
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            update_status(connected=False, error=str(exc))
        finally:
            self.close_connection = True

    def _relay_flac_from_gen(self, audio_gen) -> None:
        sync_buf = b""
        found_header = False
        header_bytes = b""
        initial_tail = b""
        sr = 0
        try:
            for chunk in audio_gen:
                sync_buf += chunk
                if b"fLaC" in sync_buf[:64]:
                    idx = sync_buf.find(b"fLaC")
                    found_header = True
                    initial_tail = sync_buf[idx:]
                    break
                res = find_first_flac_frame(sync_buf)
                if res is not None:
                    off, sr, ch, bps, bs = res
                    header_bytes = build_flac_streaminfo_header(sr, ch, bps, bs)
                    initial_tail = sync_buf[off:]
                    update_status(codec="FLAC", sample_rate=sr, channels=ch, bits_per_sample=bps)
                    found_header = True
                    break
                if len(sync_buf) > 131072:
                    raise ValueError("유효한 FLAC 프레임을 찾지 못했습니다.")
            if not found_header:
                raise ConnectionError("FLAC 프레임을 찾기 전에 스트림이 종료되었습니다.")
            self.wfile.write(
                b"HTTP/1.0 200 OK\r\nContent-Type: audio/flac\r\n"
                b"Cache-Control: no-cache, no-store\r\nAccept-Ranges: none\r\nConnection: close\r\n\r\n"
            )
            if header_bytes:
                self.wfile.write(header_bytes)
            if initial_tail:
                self.wfile.write(initial_tail)
            self.wfile.flush()
            for chunk in audio_gen:
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            update_status(connected=False, error=str(exc))
        finally:
            self.close_connection = True


def main() -> None:
    parser = argparse.ArgumentParser(description="SHOUTcast v1 Raw FLAC Relay & Player")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "18090")))
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), RelayHandler)
    print(f"SHOUTcast FLAC Relay running at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
