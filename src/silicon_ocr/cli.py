"""CLI and zero-dependency persistent HTTP server for silicon-ocr."""
from __future__ import annotations

import argparse
import base64
import binascii
import errno
import fcntl
import json
import os
import re
import socket
import stat
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from ._constants import CLI_NAME, DEFAULT_BUNDLE_VERSION, DEFAULT_CACHE_ROOT, PACKAGE_NAME
from .compat import RapidOCR
from .models import download_bundle, inspect_models, install_bundle_archive

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
# Only an exact `application/json` media type is parsed as JSON (the only path that can carry
# `image_path`). Every other Content-Type — including curl's default
# `application/x-www-form-urlencoded` and a missing header — is treated as raw image bytes, so a
# cross-site `text/plain` request can never inject `image_path`.
JSON_MEDIA_TYPE = "application/json"


_CONTENT_LENGTH_RE = re.compile(r"[0-9]{1,15}")


def _read_allowed_file(path_str: str, allow_dir: Path, max_bytes: int) -> bytes:
    """Read `path_str` only if the file actually opened lies inside `allow_dir`.

    The path is opened without following a final symlink, and the opened descriptor's real path is
    checked afterwards, so swapping the file (or a parent directory) for a symlink between the
    check and the read cannot leak files from outside `allow_dir`. Raises PermissionError (outside),
    FileNotFoundError / IsADirectoryError / ValueError (bad path) or OverflowError (too large).
    """
    p = Path(path_str)
    if not p.is_absolute():
        p = allow_dir / p
    try:
        resolved = p.resolve()
    except (OSError, RuntimeError) as exc:  # e.g. EINVAL while a component is being replaced
        raise FileNotFoundError(f"image_path cannot be resolved: {exc.strerror or exc}") from None
    try:
        resolved.relative_to(allow_dir)
    except ValueError:
        raise PermissionError("image_path is outside allowed directory") from None
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(resolved, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError("image_path is a symlink") from None
        if exc.errno == errno.ENOENT:
            raise FileNotFoundError("image_path does not exist") from None
        raise FileNotFoundError(f"image_path cannot be opened: {exc.strerror}") from None
    try:
        real = Path(fcntl.fcntl(fd, fcntl.F_GETPATH, b"\0" * 1024).split(b"\0", 1)[0].decode("utf-8", "surrogateescape"))
        try:
            real.relative_to(allow_dir)
        except ValueError:
            raise PermissionError("image_path is outside allowed directory") from None
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise IsADirectoryError("image_path is not a regular file")
        if st.st_size > max_bytes:
            raise OverflowError("image_path file exceeds limit")
        chunks, total = [], 0
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                break
            total += len(b)
            if total > max_bytes:
                raise OverflowError("image_path file exceeds limit")
            chunks.append(b)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _extract_host_name(host_header: str) -> str:
    h = host_header.strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end != -1 else h
    return h.split(":", 1)[0]


def cmd_download(args: argparse.Namespace) -> int:
    dest = Path(args.dest)
    if args.archive:
        archive = Path(args.archive)
        print(f"Installing local bundle {archive} -> {dest / args.version} ...", flush=True)
        out = install_bundle_archive(
            archive,
            expected_sha256=args.sha256,
            dest_root=dest,
            version=args.version,
        )
        print(f"Done! Models verified and installed to {out}")
        return 0

    print(f"Downloading model bundle ({args.version}) -> {dest / args.version} ...", flush=True)
    out = download_bundle(
        url=args.url,
        dest_root=dest,
        version=args.version,
        mirror=args.mirror,
        expected_sha256=args.sha256,
    )
    print(f"Done! Models verified and extracted to {out}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    root, rep = inspect_models(args.model_dir)
    print(f"Model root: {root}")
    for group, items in rep.items():
        ok_n = sum(1 for _, ok, _ in items if ok)
        c_n = sum(1 for _, _, c in items if c)
        print(f"  [{group}] {ok_n}/{len(items)} present" + (f" ({c_n} compiled .mlmodelc cached)" if "coreml" in group else ""))
        for nm, ok, cached in items:
            tag = "OK" if ok else "MISSING"
            ctag = " [cached]" if cached else ""
            print(f"    - {nm:30s} {tag}{ctag}")
    return 0


def cmd_ocr(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    ocr = RapidOCR(
        model_dir=args.model_dir,
        mode=args.mode,
        rec_engine=args.rec_engine,
        det_limit_side_len=args.det_max,
        cascade_thr=args.cascade_thr,
        text_score=args.text_score,
        decode_half=args.decode_half,
    )
    load_ms = (time.perf_counter() - t0) * 1000.0
    # Results are keyed by path, so a path given twice is read once (and said so) instead of
    # silently collapsing in the output.
    images = list(dict.fromkeys(args.images))
    if len(images) < len(args.images):
        print(f"[{PACKAGE_NAME}] {len(args.images) - len(images)} duplicate path(s) ignored", file=sys.stderr)
    args.images = images
    if len(args.images) == 1:
        res = ocr(args.images[0])
        payload = {
            args.images[0]: [
                {"box": b, "text": t, "score": round(s, 4)}
                for b, t, s in zip(res._page.boxes, res._page.txts, res._page.scores)
            ]
        }
        print(
            f"[{PACKAGE_NAME}] 1 img, {len(res)} lines, load={load_ms:.0f}ms, "
            f"det={res._page.det_ms:.1f}ms, rec={res._page.rec_ms:.1f}ms, total={res._page.total_ms:.1f}ms",
            file=sys.stderr,
        )
    else:
        outs, total_s = ocr.batch(args.images)
        payload = {
            p: [
                {"box": b, "text": t, "score": round(s, 4)}
                for b, t, s in zip(r._page.boxes, r._page.txts, r._page.scores)
            ]
            for p, r in zip(args.images, outs)
        }
        print(
            f"[{PACKAGE_NAME}] {len(args.images)} imgs, load={load_ms:.0f}ms, "
            f"total={total_s:.3f}s ({total_s/len(args.images)*1000:.1f}ms/img, "
            f"{len(args.images)/max(total_s,1e-6):.1f} img/s)",
            file=sys.stderr,
        )

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    else:
        for path, lines in payload.items():
            if len(payload) > 1:
                print(f"=== {path} ===")
            for ln in lines:
                print(ln["text"])
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    if args.host not in LOOPBACK_HOSTS:
        print(
            f"[{PACKAGE_NAME}] WARNING: binding HTTP server to non-loopback host {args.host!r}. "
            f"Ensure network access is restricted by firewall or reverse proxy.",
            file=sys.stderr,
            flush=True,
        )

    allow_dir: Optional[Path] = Path(args.allow_path).resolve() if args.allow_path else None
    max_body_bytes = int(args.max_body_mb * 1024 * 1024)

    t0 = time.perf_counter()
    ocr = RapidOCR(
        model_dir=args.model_dir,
        mode=args.mode,
        rec_engine=args.rec_engine,
        det_limit_side_len=args.det_max,
        cascade_thr=args.cascade_thr,
        text_score=args.text_score,
        decode_half=args.decode_half,
    )
    print(
        f"[{PACKAGE_NAME}] Server ready on http://{('[' + args.host + ']') if ':' in args.host else args.host}:{args.port} "
        f"(mode={args.mode}, load={(time.perf_counter()-t0)*1000:.0f}ms, "
        f"max_body={args.max_body_mb}MB, allow_path={str(allow_dir) if allow_dir else 'disabled'})",
        flush=True,
    )

    is_loopback = args.host in LOOPBACK_HOSTS
    req_timeout = float(getattr(args, "timeout", 30.0))
    if req_timeout <= 0:
        raise SystemExit("--timeout must be > 0")
    conn_slots = threading.BoundedSemaphore(max(1, int(getattr(args, "max_connections", 32))))

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(req_timeout)
            # settimeout() only bounds each recv(); a client trickling one byte at a time would never
            # trip it. The watchdog bounds the whole request (headers + body) instead: when it
            # fires, the socket is shut down and the pending read returns EOF.
            self._watchdog = threading.Timer(req_timeout, self._expire)
            self._watchdog.daemon = True
            self._watchdog.start()

        def _expire(self) -> None:
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        def _request_received(self) -> None:
            self._watchdog.cancel()

        def finish(self) -> None:
            self._watchdog.cancel()
            super().finish()

        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_host_header(self) -> bool:
            if not is_loopback:
                return True
            raw_host = self.headers.get("Host", "")
            if not raw_host:
                return True
            hostname = _extract_host_name(raw_host)
            if hostname not in LOOPBACK_HOSTS:
                self._send_json(403, {"error": f"Forbidden Host header: {raw_host!r}"})
                return False
            return True

        def do_GET(self) -> None:
            self._request_received()
            if not self._check_host_header():
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "mode": args.mode})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_host_header():
                return
            if self.path != "/ocr":
                self._send_json(404, {"error": "use POST /ocr"})
                return
            if self.headers.get("Transfer-Encoding"):
                self._request_received()
                self.close_connection = True
                self._send_json(400, {"error": "Transfer-Encoding is not supported; send Content-Length"})
                return
            cl = self.headers.get("Content-Length", "0").strip()
            if not _CONTENT_LENGTH_RE.fullmatch(cl):
                self._request_received()
                self.close_connection = True
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            length = int(cl)
            if length > max_body_bytes:
                self.close_connection = True
                self._send_json(413, {"error": f"request body exceeds limit ({args.max_body_mb} MB)"})
                # Read (and drop) a bounded part of the body still in flight, so the client can read
                # the 413 instead of getting a connection reset mid-upload. The watchdog caps the time.
                left = min(length, 8 << 20)
                try:
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 16))
                        if not chunk:
                            break
                        left -= len(chunk)
                except OSError:
                    pass
                self._request_received()
                return

            ctype = self.headers.get("Content-Type", "")
            media_type = ctype.split(";", 1)[0].strip().lower()

            raw = self.rfile.read(length)
            self._request_received()
            if len(raw) < length:
                self.close_connection = True
                self._send_json(408, {"error": f"request body not received within {req_timeout:g}s"})
                return
            try:
                if media_type == JSON_MEDIA_TYPE:
                    try:
                        req = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                        self._send_json(400, {"code": 400, "error": f"invalid JSON payload: {exc}"})
                        return
                    if not isinstance(req, dict):
                        self._send_json(400, {"code": 400, "error": "JSON payload must be an object"})
                        return
                    if "image_base64" in req:
                        if not isinstance(req["image_base64"], str):
                            self._send_json(400, {"code": 400, "error": "image_base64 must be a string"})
                            return
                        try:
                            img_in: Any = base64.b64decode(req["image_base64"], validate=True)
                        except (binascii.Error, ValueError) as exc:
                            self._send_json(400, {"code": 400, "error": f"invalid base64 data: {exc}"})
                            return
                    elif "image_path" in req:
                        if allow_dir is None:
                            self._send_json(
                                403,
                                {"error": "image_path is disabled; start server with --allow-path DIR to enable"},
                            )
                            return
                        if not isinstance(req["image_path"], str) or "\0" in req["image_path"]:
                            self._send_json(400, {"code": 400, "error": "image_path must be a string without NUL bytes"})
                            return
                        try:
                            img_in = _read_allowed_file(req["image_path"], allow_dir, max_body_bytes)
                        except PermissionError as exc:
                            self._send_json(403, {"error": str(exc)})
                            return
                        except OverflowError:
                            self._send_json(413, {"error": f"image_path file exceeds limit ({args.max_body_mb} MB)"})
                            return
                        except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
                            self._send_json(400, {"code": 400, "error": str(exc)})
                            return
                    else:
                        self._send_json(400, {"error": "provide image_base64 (or image_path if enabled)"})
                        return
                else:
                    if not raw:
                        self._send_json(400, {"code": 400, "error": "empty request body"})
                        return
                    img_in = raw

                try:
                    res = ocr(img_in)
                except (ValueError, TypeError, FileNotFoundError) as exc:
                    self._send_json(400, {"code": 400, "error": str(exc)})
                    return
                except RuntimeError as exc:
                    msg = str(exc)
                    if any(k in msg.lower() for k in ("decode", "empty", "invalid", "exceeds", "cannot open", "truncated",
                                                      "not a regular file")):
                        self._send_json(400, {"code": 400, "error": msg})
                        return
                    raise

                self._send_json(200, {
                    "code": 100,
                    "data": [
                        {"box": b, "text": t, "score": round(s, 4)}
                        for b, t, s in zip(res._page.boxes, res._page.txts, res._page.scores)
                    ],
                    "elapse_ms": round(res._page.total_ms, 2),
                })
            except Exception:
                # Details (which may include local paths) go to the server log, not to the client.
                traceback.print_exc(file=sys.stderr)
                self._send_json(500, {"code": 500, "error": "internal error"})

    class _Server(ThreadingHTTPServer):
        daemon_threads = True
        address_family = socket.AF_INET6 if ":" in args.host else socket.AF_INET  # IPv6 literal such as ::1

        def process_request(self, request: Any, client_address: Any) -> None:
            # One thread per connection: cap them so slow or idle clients cannot exhaust threads.
            if not conn_slots.acquire(blocking=False):
                try:
                    request.settimeout(1.0)  # this runs on the accept thread: never block it
                    request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass
                self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except Exception:
                conn_slots.release()
                raise

        def process_request_thread(self, request: Any, client_address: Any) -> None:
            try:
                super().process_request_thread(request, client_address)
            finally:
                conn_slots.release()

        def handle_error(self, request: Any, client_address: Any) -> None:
            # A client that disconnects or times out is routine, not a server error worth a traceback.
            if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout)):
                return
            super().handle_error(request, client_address)

    server = _Server((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        ocr.close()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog=CLI_NAME, description="Apple Silicon ANE-accelerated PP-OCRv6")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, fn in [("ocr", cmd_ocr), ("serve", cmd_serve)]:
        sp = sub.add_parser(name)
        sp.add_argument("--model-dir", default=None)
        sp.add_argument("--mode", choices=["cascade", "accurate", "tiny"], default="cascade")
        sp.add_argument("--rec-engine", choices=["gpu", "ane", "both"], default=None)
        sp.add_argument("--det-max", type=int, default=1280)
        sp.add_argument("--cascade-thr", type=float, default=0.5)
        sp.add_argument("--text-score", type=float, default=0.5)
        sp.add_argument("--decode-half", action="store_true")
        if name == "ocr":
            sp.add_argument("--out", default=None)
            sp.add_argument("images", nargs="+")
        else:
            sp.add_argument("--host", default="127.0.0.1")
            sp.add_argument("--port", type=int, default=8123)
            sp.add_argument("--allow-path", default=None, help="Restrict JSON image_path reads to this directory (disabled by default)")
            sp.add_argument("--max-body-mb", type=float, default=50.0, help="Maximum HTTP request body size in MB (default 50)")
            sp.add_argument("--timeout", type=float, default=30.0,
                            help="Seconds a client has to send a complete request, headers and body (default 30)")
            sp.add_argument("--max-connections", type=int, default=32,
                            help="Maximum simultaneous connections; further ones get 503 (default 32)")
        sp.set_defaults(func=fn)

    mp = sub.add_parser("models", help="Inspect installed CoreML/MNN models and .mlmodelc cache")
    mp.add_argument("--model-dir", default=None)
    mp.set_defaults(func=cmd_models)

    dp = sub.add_parser("download", help="Download/install and SHA-256 verify a model bundle (.tar.gz)")
    dp.add_argument("--url", default=None, help="HTTPS URL to model bundle (.tar.gz)")
    dp.add_argument("--archive", default=None, help="Local model bundle (.tar.gz) to verify and install")
    dp.add_argument("--sha256", default=None, help="Expected 64-char hex SHA-256 checksum")
    dp.add_argument("--version", default=DEFAULT_BUNDLE_VERSION, help="Bundle version subdirectory")
    dp.add_argument("--mirror", choices=["github", "huggingface", "modelscope"], default="github")
    dp.add_argument("--dest", default=str(DEFAULT_CACHE_ROOT), help="Target cache root directory")
    dp.set_defaults(func=cmd_download)

    args = p.parse_args()
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        # Expected failures (missing file, bad checksum, no mirror URL, ...) get one clear line on
        # stderr and exit status 1; set SILICON_OCR_DEBUG=1 for the traceback.
        if os.environ.get("SILICON_OCR_DEBUG"):
            raise
        print(f"{CLI_NAME}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
