"""Read single files out of a large zip on a web server, without downloading the whole zip.

Why: the Mosquito Alert archive is 10.4 GB, but mask annotation needs about 300 of its photos. A zip file keeps a
table of contents at its END, and each member can be found from that table. If the server accepts HTTP "Range"
requests (Zenodo does), we can download just the table of contents and then just the bytes of the members we want.

    with RemoteFile(url) as f, zipfile.ZipFile(f) as z:
        data = z.read("some/member.jpeg")

Python's zipfile only needs an object that can seek() and read(); RemoteFile provides that over HTTP.
"""
from __future__ import annotations

import io
import time
from typing import Dict, Optional

import requests

USER_AGENT = "mosquitovision-research-client/0.1 (python-requests; academic, non-commercial)"
BLOCK = 1 << 20                     # fetch at least 1 MB per request: the table of contents is read in small pieces


class RemoteFile(io.RawIOBase):
    """A read-only, seekable file whose bytes come from HTTP Range requests (with a small block cache)."""

    def __init__(self, url: str, session: Optional[requests.Session] = None, retries: int = 6, timeout: int = 120):
        super().__init__()
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.retries, self.timeout = retries, timeout
        head = self._get(url, "bytes=0-0", allow_redirects=True)
        if head.status_code != 206:
            raise OSError(f"server does not support range requests (HTTP {head.status_code})")
        self.url = head.url                                       # follow redirects once
        self.size = int(head.headers["Content-Range"].rsplit("/", 1)[1])
        self.pos = 0
        self.cache: Dict[int, bytes] = {}                         # block index -> bytes
        self.bytes_downloaded = 0

    def _get(self, url: str, byte_range: str, **kw) -> requests.Response:
        problem = ""
        for attempt in range(self.retries):
            try:
                r = self.session.get(url, headers={"Range": byte_range}, timeout=self.timeout, **kw)
                if r.status_code in (200, 206):
                    return r
                problem = f"HTTP {r.status_code}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break
            except (requests.ConnectionError, requests.Timeout) as exc:
                problem = str(exc)
            time.sleep(min(60, 2 ** (attempt + 1)))
        raise OSError(f"range request {byte_range} failed: {problem}")

    def _fetch(self, start: int, end: int) -> bytes:
        """Bytes [start, end) straight from the server."""
        r = self._get(self.url, f"bytes={start}-{end - 1}")
        if r.status_code != 206 or len(r.content) != end - start:
            raise OSError(f"short or full answer for bytes {start}-{end - 1}: HTTP {r.status_code}, {len(r.content)} B")
        self.bytes_downloaded += len(r.content)
        return r.content

    # --- io.RawIOBase interface ------------------------------------------------------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n >= BLOCK:                                            # big reads (a whole photo): one direct request
            data = self._fetch(self.pos, self.pos + n)
        else:                                                     # small reads (zip headers): go through the cache
            out, pos, end = [], self.pos, self.pos + n
            while pos < end:
                index = pos // BLOCK
                if index not in self.cache:
                    if len(self.cache) > 64:
                        self.cache.clear()
                    self.cache[index] = self._fetch(index * BLOCK, min(self.size, (index + 1) * BLOCK))
                block = self.cache[index]
                take = block[pos - index * BLOCK: min(len(block), end - index * BLOCK)]
                out.append(take)
                pos += len(take)
            data = b"".join(out)
        self.pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def _member_bytes(url: str, info, session: requests.Session, retries: int = 6) -> bytes:
    """Download and unpack one zip member with a single Range request; the CRC-32 checksum is verified."""
    import struct
    import zlib

    # local header = 30 fixed bytes + name + "extra" field (its length is only known once the header is read,
    # so ask for a generous 1 KB more than the central directory's extra field)
    end = info.header_offset + 30 + len(info.orig_filename.encode()) + 1024 + info.compress_size
    remote = RemoteFile.__new__(RemoteFile)                      # reuse the retry logic without a HEAD request
    io.RawIOBase.__init__(remote)
    remote.session, remote.retries, remote.timeout, remote.url = session, retries, 180, url
    raw = remote._get(url, f"bytes={info.header_offset}-{end - 1}").content
    if raw[:4] != b"PK\x03\x04":
        raise OSError(f"{info.filename}: no local file header at offset {info.header_offset}")
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    start = 30 + name_len + extra_len
    packed = raw[start:start + info.compress_size]
    if len(packed) != info.compress_size:
        raise OSError(f"{info.filename}: got {len(packed)} of {info.compress_size} bytes")
    if info.compress_type == 0:
        data = packed
    elif info.compress_type == 8:
        data = zlib.decompressobj(-15).decompress(packed)
    else:
        raise OSError(f"{info.filename}: unsupported compression {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise OSError(f"{info.filename}: CRC mismatch")
    return data


def fetch_members(url: str, names, out_dir, workers: int = 8, log=print) -> dict:
    """Save the zip members `names` into `out_dir` (flat, by base name). Files already there are skipped, so an
    interrupted run continues. Returns {name: path or error message}."""
    import zipfile
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {n: out_dir / Path(n).name for n in names}
    todo = [n for n, p in wanted.items() if not p.is_file()]
    result = {n: str(p) for n, p in wanted.items() if p.is_file()}
    if not todo:
        return result
    with RemoteFile(url) as f, zipfile.ZipFile(f) as z:            # only the table of contents is downloaded here
        infos = {i.filename: i for i in z.infolist()}
        final_url = f.url
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    t0 = time.time()

    def one(name):
        if name not in infos:
            raise KeyError(f"{name} is not in the zip")
        data = _member_bytes(final_url, infos[name], session)
        part = wanted[name].with_suffix(wanted[name].suffix + ".part")
        part.write_bytes(data)
        part.replace(wanted[name])                                  # never leave a half-written image behind
        return name

    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(one, n): n for n in todo}
        for k, job in enumerate(as_completed(jobs), 1):
            name = jobs[job]
            try:
                job.result()
                result[name] = str(wanted[name])
            except Exception as exc:
                result[name] = f"ERROR: {exc}"
            if k % 20 == 0 or k == len(todo):
                log(f"fetched {k}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
    return result
