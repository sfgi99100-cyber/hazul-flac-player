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


def build_flac_streaminfo_header(
    sample_rate: int,
    channels: int,
    bits_per_sample: int,
    block_size: int = 4096,
) -> bytes:
    """Build a standard 42-byte fLaC + STREAMINFO metadata header."""
    min_bs = max(16, min(65535, block_size))
    max_bs = max(min_bs, min(65535, block_size))
    packed_info = (
        ((sample_rate & 0xFFFFF) << 44)
        | (((channels - 1) & 0x7) << 41)
        | (((bits_per_sample - 1) & 0x1F) << 36)
    )
    streaminfo = (
        struct.pack(">HH", min_bs, max_bs)
        + b"\x00\x00\x00"  # min_frame_size
        + b"\x00\x00\x00"  # max_frame_size
        + struct.pack(">Q", packed_info)
        + b"\x00" * 16     # MD5 (unknown for live stream)
    )
    return b"fLaC\x80\x00\x00\x22" + streaminfo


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
        if parsed.path in ("/play.flac", "/stream.flac"):
            raw = (
                b"HTTP/1.0 200 OK\r\n"
                b"Content-Type: audio/flac\r\n"
                b"Cache-Control: no-cache, no-store\r\n"
                b"Accept-Ranges: none\r\n"
                b"Connection: close\r\n\r\n"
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

        if parsed.path == "/play.flac":
            self._handle_flac_stream(DEFAULT_STREAM_URL)
            return

        if parsed.path in ("/listen.m3u", "/listen.pls"):
            qs = urllib.parse.parse_qs(parsed.query)
            target_url = (qs.get("url") or [DEFAULT_STREAM_URL])[0].strip() or DEFAULT_STREAM_URL
            host_hdr = self.headers.get("Host") or "127.0.0.1:18090"
            scheme = self.headers.get("X-Forwarded-Proto") or "http"
            stream_link = (
                f"{scheme}://{host_hdr}/play.flac"
                if target_url == DEFAULT_STREAM_URL
                else f"{scheme}://{host_hdr}/stream.flac?url={urllib.parse.quote(target_url, safe='')}"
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

        update_status(
            url=target_url,
            connected=True,
            icy_name=headers.get("icy-name", ""),
            icy_genre=headers.get("icy-genre", ""),
            icy_br=headers.get("icy-br", ""),
            error="",
        )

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
                    update_status(sample_rate=sr, channels=ch, bits_per_sample=bps)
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
