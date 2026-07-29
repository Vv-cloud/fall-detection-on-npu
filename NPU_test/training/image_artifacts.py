"""训练与评测图片产物的 JPEG 编码与校验写入工具。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import cv2


JPEG_CONTAINER_SUFFIX = ".jpg.bin"


def encode_jpeg_bytes(frame, jpeg_quality: int) -> bytes:
    """按统一参数编码 JPEG，供写入与正式证据重放共用。"""

    if (
        not isinstance(jpeg_quality, int)
        or isinstance(jpeg_quality, bool)
        or not 0 <= jpeg_quality <= 100
    ):
        raise ValueError("JPEG 质量必须是 0 到 100 的整数")
    encoded_ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
    )
    if not encoded_ok:
        raise RuntimeError("JPEG 编码失败")
    return encoded.tobytes()


def write_jpeg_atomic(
    destination: Path,
    frame,
    jpeg_quality: int,
    *,
    durable: bool = False,
) -> str:
    """按指定质量编码 JPEG，核对写入后再原子替换，并返回内容 SHA-256。

    批量数据准备默认依靠关闭文件和原子替换保证进程内一致性；逐图 ``fsync``
    会在 Windows/NTFS 上反复刷新整个卷，严重阻塞并发抽帧。只有调用方明确
    需要断电级单文件持久化时才启用 ``durable``。
    """

    try:
        payload = encode_jpeg_bytes(frame, jpeg_quality)
    except RuntimeError as exc:
        raise RuntimeError(f"JPEG 编码失败：{destination}") from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as output:
            output.write(payload)
            if durable:
                output.flush()
                os.fsync(output.fileno())
        if temporary_path.stat().st_size != len(payload):
            raise RuntimeError(f"JPEG 临时文件长度不一致：{destination}")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return hashlib.sha256(payload).hexdigest()


def write_jpeg_verified(
    destination: Path,
    frame,
    jpeg_quality: int,
    *,
    durable: bool = False,
) -> str:
    """直接写入 JPEG，关闭后复算实文件 SHA-256 并返回。

    部分 Windows 文件系统过滤器会让高并发 ``os.replace`` 长时间阻塞。
    数据准备采用该写法时，只有全部图片写入并复算通过后才会发布 preparation
    report；因此中断产生的残帧不会被正式评测接受，下一次运行也会重新覆盖。
    """

    try:
        payload = encode_jpeg_bytes(frame, jpeg_quality)
    except RuntimeError as exc:
        raise RuntimeError(f"JPEG 编码失败：{destination}") from exc
    expected_sha256 = hashlib.sha256(payload).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        output.write(payload)
        if durable:
            output.flush()
            os.fsync(output.fileno())
    if destination.stat().st_size != len(payload):
        raise RuntimeError(f"JPEG 文件长度不一致：{destination}")
    actual_sha256 = hashlib.sha256(destination.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(f"JPEG 文件 SHA-256 不一致：{destination}")
    return actual_sha256
