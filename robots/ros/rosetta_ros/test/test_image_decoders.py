# Copyright 2025 Isaac Blankenau
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the image decoders (sensor_msgs Image / CompressedImage).

Raw-Image tests are fully ROS-free (duck-typed messages, plain numpy).
CompressedImage tests need cv2, which comes from the default pixi env's
lerobot feature (absent in the ``ci`` env) — they importorskip it, matching
the deliberately soft cv2 import in decoders.py.
"""

import types

import numpy as np
import pytest

from rosetta.codecs import DECODERS
from rosetta.contract.robot_interface import discover_codecs


def _image(height, width, encoding, data, step=0, is_bigendian=0):
    return types.SimpleNamespace(
        height=height, width=width, encoding=encoding, step=step, data=data, is_bigendian=is_bigendian
    )


def _decode(msg_type, msg):
    """Decode through the registry, the way ingest reaches these decoders."""
    discover_codecs()
    return DECODERS[msg_type](msg, spec=None)


def _decode_raw(msg):
    return _decode("sensor_msgs/msg/Image", msg)


def _decode_compressed(msg):
    return _decode("sensor_msgs/msg/CompressedImage", msg)


def _rgb_pixels(h, w):
    """An RGB test image with asymmetric channel values so swaps are caught."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = 10  # R
    img[..., 1] = 20  # G
    img[..., 2] = 30  # B
    img[0, 0] = (1, 2, 3)  # one distinct pixel pins spatial layout too
    return img


# --- raw Image: supported encodings ------------------------------------------


@pytest.mark.parametrize("encoding", ["rgb8", "bgr8", "rgba8", "bgra8", "mono8", "8uc1"])
def test_raw_image_decodes_to_rgb(encoding):
    h, w = 4, 5
    rgb = _rgb_pixels(h, w)
    if encoding == "rgb8":
        raw = rgb
    elif encoding == "bgr8":
        raw = rgb[..., ::-1]
    elif encoding == "rgba8":
        raw = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], axis=-1)
    elif encoding == "bgra8":
        raw = np.concatenate([rgb[..., ::-1], np.full((h, w, 1), 255, np.uint8)], axis=-1)
    else:  # mono8 / 8uc1: grayscale replicated to 3 channels
        raw = rgb[..., :1]

    out = _decode_raw(_image(h, w, encoding, raw.tobytes()))
    expected = np.repeat(rgb[..., :1], 3, axis=-1) if encoding in ("mono8", "8uc1") else rgb
    assert out.shape == (h, w, 3)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, expected)
    # frombuffer views of msg.data are read-only; the decoder must hand
    # downstream (resize no-op path, torch.from_numpy) a writable array.
    assert out.flags.writeable


def test_raw_image_row_padding_is_stripped():
    # step > w*ch: rows carry trailing pad bytes that must not leak into pixels.
    h, w, ch, pad = 3, 2, 3, 4
    rgb = _rgb_pixels(h, w)
    rows = np.concatenate([rgb.reshape(h, w * ch), np.full((h, pad), 255, np.uint8)], axis=1)
    out = _decode_raw(_image(h, w, "rgb8", rows.tobytes(), step=w * ch + pad))
    np.testing.assert_array_equal(out, rgb)


# --- raw Image: rejections ----------------------------------------------------


@pytest.mark.parametrize("encoding", ["16uc1", "32fc1"])
def test_a_depth_encoding_on_an_rgb_key_raises_naming_the_fix(encoding):
    with pytest.raises(ValueError, match="dtype: depth"):
        _decode_raw(_image(2, 2, encoding, bytes(16)))


def test_raw_image_unsupported_encoding_raises():
    with pytest.raises(ValueError, match="Unsupported image encoding"):
        _decode_raw(_image(2, 2, "yuv422", bytes(8)))


def test_raw_image_missing_encoding_raises():
    with pytest.raises(ValueError, match="no encoding"):
        _decode_raw(_image(2, 2, "", bytes(12)))


# --- CompressedImage ----------------------------------------------------------


def _compressed(data, fmt):
    return types.SimpleNamespace(format=fmt, data=data)


@pytest.mark.parametrize("fmt", ["bgr8; png compressed bgr8", "png", ""])
def test_compressed_defaults_to_bgr_order(fmt):
    cv2 = pytest.importorskip("cv2")
    # A publisher that imencodes a BGR matrix (the cv_bridge convention), or
    # names no order at all: decode must return it as RGB.
    rgb = _rgb_pixels(6, 8)
    ok, buf = cv2.imencode(".png", rgb[..., ::-1])  # PNG: lossless round-trip
    assert ok
    out = _decode_compressed(_compressed(buf.tobytes(), fmt))
    np.testing.assert_array_equal(out, rgb)
    assert out.flags.writeable


def test_compressed_rgb_order_skips_swap():
    cv2 = pytest.importorskip("cv2")
    # compressed_image_transport records the source matrix order after
    # "compressed"; imdecode round-trips that order, so a declared rgb8
    # stream must NOT be swapped.
    rgb = _rgb_pixels(6, 8)
    ok, buf = cv2.imencode(".png", rgb)  # publisher compressed an RGB matrix as-is
    assert ok
    out = _decode_compressed(_compressed(buf.tobytes(), "rgb8; png compressed rgb8"))
    np.testing.assert_array_equal(out, rgb)


@pytest.mark.parametrize("fmt", ["16UC1; compressedDepth png", "32FC1; compressedDepth", "16uc1; png"])
def test_compressed_depth_on_an_rgb_key_raises_naming_the_fix(fmt):
    # Depth PNGs would silently downcast to 8-bit garbage through
    # IMREAD_COLOR — rejected loudly, naming the key's dtype.
    with pytest.raises(ValueError, match="dtype: depth"):
        _decode_compressed(_compressed(bytes(16), fmt))


def test_compressed_garbage_bytes_raise():
    pytest.importorskip("cv2")
    with pytest.raises(ValueError, match="imdecode failed"):
        _decode_compressed(_compressed(b"not an image", "jpeg"))


# --- depth keys ----------------------------------------------------------------

DEPTH_SPEC = types.SimpleNamespace(key="observation.images.depth", dtype="depth", is_image=True, is_depth=True)


def _decode_depth(msg):
    discover_codecs()
    return DECODERS["sensor_msgs/msg/Image"](msg, spec=DEPTH_SPEC)


def test_16uc1_millimetres_decode_to_float32_metres():
    mm = np.array([[0, 1500], [65535, 250]], dtype=np.uint16)
    out = _decode_depth(_image(2, 2, "16UC1", mm.tobytes(), step=4))
    assert out.dtype == np.float32 and out.shape == (2, 2, 1)
    # Zero is REP 118's invalid depth: no return, as a 32FC1 image says with NaN.
    np.testing.assert_allclose(out[..., 0], [[np.nan, 1.5], [65.535, 0.25]], rtol=1e-6)


@pytest.mark.parametrize(
    ("encoding", "stored", "expected"),
    [("16UC1", ">u2", [[1.5, 0.25]]), ("32FC1", ">f4", [[1500.0, 250.0]])],
    ids=["16uc1", "32fc1"],
)
def test_a_big_endian_depth_image_decodes_to_the_same_metres(encoding, stored, expected):
    pixels = np.array([[1500, 250]], dtype=stored)
    out = _decode_depth(_image(1, 2, encoding, pixels.tobytes(), is_bigendian=1))
    np.testing.assert_allclose(out[..., 0], expected, rtol=1e-6)


def test_a_depth_image_shorter_than_it_declares_raises_naming_its_size():
    with pytest.raises(ValueError, match="holds 6 bytes with step 4, not the 2x2 16uc1 depth map"):
        _decode_depth(_image(2, 2, "16UC1", bytes(6), step=4))


def test_32fc1_metres_decode_as_they_are_with_row_padding_stripped():
    m = np.array([[0.5, 2.25, 3.0]], dtype=np.float32)
    rows = np.concatenate([m.view(np.uint8).reshape(1, -1), np.zeros((1, 4), np.uint8)], axis=1)
    out = _decode_depth(_image(1, 3, "32FC1", rows.tobytes(), step=rows.shape[1]))
    np.testing.assert_array_equal(out[..., 0], m)


@pytest.mark.parametrize("encoding", ["rgb8", "mono8", "mono16"])
def test_a_depth_key_refuses_what_is_not_a_depth_map(encoding):
    with pytest.raises(ValueError, match="not a depth map"):
        _decode_depth(_image(1, 1, encoding, b"\x00\x00\x00"))


# --- compressed depth ----------------------------------------------------------

DEPTH_MM = np.array([[0, 1500], [65535, 250]], dtype=np.uint16)


def _decode_compressed_depth(data, fmt):
    discover_codecs()
    return DECODERS["sensor_msgs/msg/CompressedImage"](_compressed(data, fmt), spec=DEPTH_SPEC)


def _png(image16):
    cv2 = pytest.importorskip("cv2")
    ok, buf = cv2.imencode(".png", image16)
    assert ok
    return buf.tobytes()


def _compressed_depth(png, quant_a=0.0, quant_b=0.0):
    """compressed_depth_image_transport's payload: its 12-byte ConfigHeader, then the PNG."""
    from rosetta_ros.decoders import COMPRESSED_DEPTH_HEADER

    header = np.array([(0, quant_a, quant_b)], dtype=COMPRESSED_DEPTH_HEADER)
    return header.tobytes() + png


def test_compressed_image_transport_16uc1_png_decodes_to_metres():
    out = _decode_compressed_depth(_png(DEPTH_MM), "16UC1; png compressed ")
    assert out.dtype == np.float32 and out.shape == (2, 2, 1)
    np.testing.assert_allclose(out[..., 0], [[np.nan, 1.5], [65.535, 0.25]], rtol=1e-6)


def test_compressed_depth_transport_16uc1_skips_its_header():
    out = _decode_compressed_depth(_compressed_depth(_png(DEPTH_MM)), "16UC1; compressedDepth png")
    np.testing.assert_allclose(out[..., 0], [[np.nan, 1.5], [65.535, 0.25]], rtol=1e-6)


def test_compressed_depth_transport_32fc1_inverts_the_quantization():
    # The transport's encoder with depth_quantization=100 and depth_max=10:
    # q = a / d + b, decoded as a / (q - b); 0 is no return.
    a, b = 100.0 * 101.0, 1.0 - 100.0 * 101.0 / 10.0
    metres = np.array([[2.0, 0.5], [np.nan, 10.1]], dtype=np.float32)
    with np.errstate(invalid="ignore"):
        q = np.where(metres < 10.0, a / metres + b, 0).astype(np.uint16)
    assert q[1, 0] == 0 and q[1, 1] == 0
    out = _decode_compressed_depth(_compressed_depth(_png(q), a, b), "32FC1; compressedDepth png")
    assert out.dtype == np.float32 and out.shape == (2, 2, 1)
    np.testing.assert_allclose(out[0, :, 0], [2.0, 0.5], rtol=1e-4)
    assert np.isnan(out[1, :, 0]).all()


def test_compressed_depth_rvl_is_refused_by_name():
    with pytest.raises(ValueError, match="RVL"):
        _decode_compressed_depth(bytes(32), "16UC1; compressedDepth rvl")


def test_a_depth_key_refuses_a_colour_compressed_image():
    with pytest.raises(ValueError, match="not a depth map"):
        _decode_compressed_depth(bytes(32), "bgr8; jpeg compressed bgr8")


def test_a_32fc1_png_outside_the_depth_transport_is_refused():
    with pytest.raises(ValueError, match="compressed_depth_image_transport"):
        _decode_compressed_depth(_png(DEPTH_MM), "32FC1; png compressed ")


def test_compressed_depth_with_only_a_header_raises():
    pytest.importorskip("cv2")
    with pytest.raises(ValueError, match="no data past"):
        _decode_compressed_depth(bytes(12), "16UC1; compressedDepth png")


def test_compressed_depth_that_is_not_a_16_bit_png_raises():
    rgb = _png(_rgb_pixels(2, 2))
    with pytest.raises(ValueError, match="16-bit single-channel PNG"):
        _decode_compressed_depth(_compressed_depth(rgb), "16UC1; compressedDepth png")
