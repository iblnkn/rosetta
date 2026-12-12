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

"""
ROS message decoders for converting ROS messages to numpy arrays.

Register a new decoder with @register_decoder to support a message type
that isn't handled here yet.

Decoders declare their output dtype at registration time. This is the
single source of truth for what dataset dtype the decoder produces.

Selector-driven decoders (JointState, Imu, Odometry, Twist, TwistStamped,
MultiDOFCommand, JointTrajectory, Joy) require ``select`` in the contract —
registered with ``requires_select=True``, so a select-less channel of these
types fails at contract load. Scalar std_msgs types need no select; a
MultiArray still needs one unless the stream is genuinely 1-wide, because
select declares the width and a select-less numeric stream is a scalar by
contract (see decode_value's width gate).

Image Encoding Support
----------------------
An image decodes to the form core gives its key's dtype
(``rosetta.contract.specs.IMAGE_DTYPES``); this is where the message's
encoding is normalized to it. A ``video`` key is ``(height, width, 3)``
uint8 RGB: the raw encodings are the keys of IMAGE_ENCODINGS (from
sensor_msgs/image_encodings.h): rgb8/bgr8, rgba8/bgra8 (alpha dropped),
mono8/8uc1 (replicated to 3 channels). A ``depth`` key is ``(height, width,
1)`` float32 metres: ``16UC1`` (millimetres, REP 118) is divided by 1000 and
``32FC1`` is taken as is (DEPTH_ENCODINGS). A pixel with no return is NaN:
``16UC1``'s zero (REP 118's invalid depth) becomes it, and ``32FC1`` carries
it already. ``mono16`` is 16-bit grey, not depth, and is unsupported. A depth encoding on a ``video`` key, or a colour
encoding on a ``depth`` key, is an error naming the key's dtype.

A raw image whose data arrives in device memory (a CUDA-backed rosidl
Buffer) decodes there, to the same bytes, as a torch tensor (see
rosetta_ros.buffers).

Tensors
-------
tensor_msgs/ExperimentalTensor (from ros2/rosidl_buffer_backends) carries a
DLTensor: dtype, shape, element strides, byte offset and data. The stream
declares its shape (``shape:``) and dtype; the decoder checks the message's
shape against it and casts to the dtype. Data in device memory stays there.

A ``CompressedImage`` on a ``depth`` key is a 16-bit PNG of a depth map.
compressed_image_transport writes a ``16UC1`` image as a plain PNG of
millimetres (``format`` "16UC1; png compressed"). compressed_depth_image_transport
(``format`` "<encoding>; compressedDepth png") prefixes a 12-byte header, an
int32 format tag and two float32 quantization parameters, and stores a
``32FC1`` image as inverse depth: metres are ``a / (q - b)``, and a zero
means no return, which decodes to NaN as the transport's own decoder does.
Its RVL codec ("compressedDepth rvl") is not decoded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

# cv2 is REQUIRED for compressed image decoding — no fallback decoder.
# Different JPEG decoders (cv2 vs PIL) produce different pixels, so a silent
# fallback would quietly break bag/live parity across machines. The import
# stays soft so environments that never decode compressed images work.
try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

from rosetta.arrays import take, to_host
from rosetta.codecs import Timed, register_decoder
from rosetta.contract.specs import image_channels, image_pixel_dtype
from rosetta_ros.buffers import DLPACK_DTYPES, message_bytes, message_tensor
from rosetta_ros.field_access import (
    JOINT_STATE_FIELDS,
    JOINT_TRAJECTORY_FIELDS,
    JOINT_TRAJECTORY_SPELLING,
    MULTIDOF_FIELDS,
    dot_get,
    field_canonical,
    gather_named_fields,
    joy_canonical,
    parse_joy_selector,
)

DEPTH_ENCODINGS: dict[str, tuple[Any, float]] = {
    # encoding -> (stored pixel dtype, metres per unit)
    "16uc1": (np.uint16, 0.001),
    "32fc1": (np.float32, 1.0),
}
"""Depth encodings a ``depth`` key decodes, each with its stored dtype and its unit in metres."""

COMPRESSED_DEPTH_HEADER = np.dtype([("format", "i4"), ("quant_a", "f4"), ("quant_b", "f4")])
"""compressed_depth_image_transport's ConfigHeader, memcpy'd ahead of the PNG in host byte order."""

if TYPE_CHECKING:
    from rosetta.contract.specs import StreamSpec

# This module must stay importable without ROS: codec discovery
# (rosetta.contract.robot_interface.discover_codecs) imports it during ROS-less contract
# loading. Decoders are duck-typed on the message instance, so no rclpy,
# rosidl, or message-class import belongs at module level.

# =============================================================================
# Image Decoding
# =============================================================================

IMAGE_ENCODINGS: dict[str, tuple[int, bool]] = {
    # encoding -> (channels, stored channel order is BGR)
    "rgb8": (3, False),
    "bgr8": (3, True),
    "rgba8": (4, False),
    "bgra8": (4, True),
    "mono8": (1, False),
    "8uc1": (1, False),
}


_CHANNELS_TO_RGB: dict[tuple[int, bool], np.ndarray | None] = {
    # (channels, BGR) -> source channel for each of R, G, B; None keeps the
    # channels as they are.
    (3, False): None,
    (3, True): np.array([2, 1, 0]),
    (4, False): np.array([0, 1, 2]),
    (4, True): np.array([2, 1, 0]),
    (1, False): np.array([0, 0, 0]),
}


class ImageDataMissing(ValueError):
    """An Image message arrived with no pixel data.

    From a CUDA-backed publisher this means the message was taken after the
    backend recycled its memory, which a deep QoS history or slow callbacks
    allow. The stream drops it like any undecodable message.
    """


def decode_ros_image(msg, dtype: str = "video") -> Any:
    """
    Decode a ROS Image message to the form its key's ``dtype`` takes.

    ``video``: an HWC uint8 RGB array. Host data decodes to numpy. Device
    data decodes in device memory, to the same bytes, as an array of the
    backend that imported it. ``depth``: an ``(h, w, 1)`` float32 array in
    metres, on the host. Resizing is handled by the ``resize`` operator in
    the entry's ``apply`` pipeline, not here.

    Raises
    ------
        ImageDataMissing: If the message carries no pixel data
        ValueError: If the encoding is missing, unsupported, or not the key's kind

    """
    h, w = int(msg.height), int(msg.width)
    enc = msg.encoding
    if not enc:
        # Empty encoding is a real (lazy-publisher) case; attribute absence
        # is not — every sensor_msgs/Image has the field by construction.
        raise ValueError("Image message has no encoding.")
    enc = enc.lower()
    if dtype == "depth":
        return _decode_depth(msg, h, w, enc)
    if enc in DEPTH_ENCODINGS:
        raise ValueError(
            f"Image encoding '{enc}' is a depth map, and this key is an RGB image (dtype video). "
            f"Declare the key with dtype: depth and a range."
        )
    if enc not in IMAGE_ENCODINGS:
        raise ValueError(f"Unsupported image encoding: '{enc}'. Supported: {sorted(IMAGE_ENCODINGS)}")

    if len(msg.data) == 0:
        if getattr(msg.data, "backend_type", "cpu") == "cuda":
            raise ImageDataMissing(
                "Image message has no data: it was taken after the CUDA backend recycled its memory. "
                "Keep the subscription's QoS history shallow and its callbacks fast."
            )
        raise ImageDataMissing(f"Image message has no data for its {h}x{w} {enc} image")

    ch, is_bgr = IMAGE_ENCODINGS[enc]
    step = int(msg.step) or w * ch  # 0 = tightly packed rows
    pixels = message_bytes(msg.data).reshape(h, step)[:, : w * ch].reshape(h, w, ch)
    to_rgb = _CHANNELS_TO_RGB[(ch, is_bgr)]
    if to_rgb is not None:
        # One gather reorders, drops alpha or replicates mono, and detaches
        # from the message's memory.
        return take(pixels, to_rgb, axis=2)
    if isinstance(pixels, np.ndarray):
        # The one materializing copy: detaches from the read-only frombuffer
        # view (resize passes equal-dims arrays through unchanged, and the
        # serve path's torch.from_numpy needs writable memory).
        return pixels.copy()
    # Device memory is left in place: the view holds the message's read
    # handle, so the publisher can't reuse the block while a frame holds it.
    return pixels


def _decode_depth(msg, h: int, w: int, enc: str) -> np.ndarray:
    """A depth message as ``(h, w, 1)`` float32 metres, on the host."""
    if enc not in DEPTH_ENCODINGS:
        raise ValueError(
            f"Image encoding '{enc}' is not a depth map; a depth key takes {sorted(DEPTH_ENCODINGS)} "
            f"(mono16 is 16-bit grey, not depth)."
        )
    stored, metres = DEPTH_ENCODINGS[enc]
    itemsize = np.dtype(stored).itemsize
    if len(msg.data) == 0:
        raise ImageDataMissing(f"Image message has no data for its {h}x{w} {enc} depth map")
    raw = to_host(message_bytes(msg.data))  # a depth map decodes on the host
    step = int(msg.step) or w * itemsize
    if raw.size != h * step or step < w * itemsize:
        raise ValueError(
            f"Image message holds {raw.size} bytes with step {step}, not the {h}x{w} {enc} depth map it declares"
        )
    rows = raw.reshape(h, step)[:, : w * itemsize]
    order = ">" if msg.is_bigendian else "<"
    pixels = np.ascontiguousarray(rows).view(np.dtype(stored).newbyteorder(order)).reshape(h, w, 1)
    return _metres(pixels, stored, metres)


def _metres(pixels: np.ndarray, stored: Any, metres: float) -> np.ndarray:
    """Stored depth pixels as float32 metres. An integer encoding's zero is no return (REP 118): NaN."""
    depth = pixels.astype(np.float32)
    if stored is np.float32:
        return depth
    return np.where(pixels != 0, depth * np.float32(metres), np.float32(np.nan))


@register_decoder("sensor_msgs/msg/Image", dtype="video", device_capable=True)
def _dec_image(msg: Any, spec: StreamSpec) -> Any:
    """Decode sensor_msgs/Image at full resolution.

    HWC uint8 RGB for a ``video`` key, ``(h, w, 1)`` float32 metres for a ``depth`` key.
    """
    return decode_ros_image(msg, "video" if spec is None else spec.dtype)


@register_decoder("sensor_msgs/msg/CompressedImage", dtype="video")
def _dec_compressed_image(msg: Any, spec: StreamSpec) -> np.ndarray:
    """
    Decode sensor_msgs/CompressedImage to full-resolution HWC uint8 RGB.

    Supports jpeg, png, and other formats via cv2 (required — see module
    header: a fallback decoder would break bag/live pixel parity). Resizing
    is handled by the ``resize`` operator in the entry's ``apply`` pipeline, not here.
    On a ``depth`` key the message is a depth PNG (see the module docstring),
    decoded to ``(h, w, 1)`` float32 metres.
    """
    fmt = (getattr(msg, "format", "") or "").lower()
    if spec is not None and spec.is_depth:
        return _decode_compressed_depth(msg, fmt)
    # A depth stream (16UC1/32FC1, or compressed_depth_image_transport's PNGs)
    # would sail through IMREAD_COLOR as silently-downcast 8-bit garbage —
    # reject it loudly.
    if "compresseddepth" in fmt or fmt.split(";", 1)[0].strip() in DEPTH_ENCODINGS:
        raise ValueError(
            f"CompressedImage format '{msg.format}' is a depth map, and this key is an RGB image (dtype video). "
            f"Declare the key with dtype: depth and a range."
        )
    data = _compressed_bytes(msg)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cv2.imdecode failed for format: {msg.format}")
    # compressed_image_transport formats read "<orig>; <codec> compressed
    # <order>", and cv2.imdecode round-trips the publisher's matrix byte
    # order — so <order> IS the decoded channel order. Bare "jpeg"/"png"/empty
    # formats mean bgr (cv_bridge's convention), hence the default swap.
    order = fmt.partition("compressed")[2].strip().split(" ")[0]
    if not order.startswith("rgb"):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _compressed_bytes(msg) -> np.ndarray:
    """The message's bytes as a uint8 array, once cv2 is known to be there."""
    if cv2 is None:
        raise ImportError(
            "CompressedImage decode requires opencv-python (cv2). There is "
            "deliberately no fallback: different JPEG decoders produce "
            "different pixels, which would silently break bag/live parity — "
            "install cv2 instead."
        )
    return np.frombuffer(msg.data, dtype=np.uint8)


def _decode_compressed_depth(msg, fmt: str) -> np.ndarray:
    """A depth PNG from either image transport as ``(h, w, 1)`` float32 metres."""
    encoding, _, codec = (part.strip() for part in fmt.partition(";"))
    if encoding not in DEPTH_ENCODINGS:
        raise ValueError(
            f"CompressedImage format '{msg.format}' is not a depth map; a depth key takes "
            f"{sorted(DEPTH_ENCODINGS)} as a PNG from compressed_image_transport or compressed_depth_image_transport."
        )
    if "rvl" in codec:
        raise ValueError(
            f"CompressedImage format '{msg.format}' is RVL-compressed depth, which is not decoded. "
            f"Publish the depth image as png (compressed_depth_image_transport's default) or record the raw topic."
        )
    data = _compressed_bytes(msg)
    stored, metres = DEPTH_ENCODINGS[encoding]
    header = None
    if "compresseddepth" in codec:
        if data.size <= COMPRESSED_DEPTH_HEADER.itemsize:
            raise ValueError(
                f"CompressedImage '{msg.format}' has no data past its {COMPRESSED_DEPTH_HEADER.itemsize}-byte header"
            )
        header = data[: COMPRESSED_DEPTH_HEADER.itemsize].view(COMPRESSED_DEPTH_HEADER)[0]
        data = data[COMPRESSED_DEPTH_HEADER.itemsize :]
    elif stored is np.float32:
        raise ValueError(
            f"CompressedImage format '{msg.format}' names a 32-bit depth map outside compressed_depth_image_transport, "
            f"which is the only transport that encodes one."
        )
    png = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if png is None or png.ndim != 2 or png.dtype != np.uint16:
        found = "nothing" if png is None else f"a {png.dtype} image of shape {png.shape}"
        raise ValueError(f"CompressedImage '{msg.format}' should hold a 16-bit single-channel PNG; cv2 decoded {found}")
    if stored is np.float32:
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(
                png != 0,
                np.float32(header["quant_a"]) / (png.astype(np.float32) - np.float32(header["quant_b"])),
                np.float32(np.nan),
            )
    else:
        depth = _metres(png, stored, metres)
    return np.ascontiguousarray(depth, dtype=np.float32).reshape(*png.shape, 1)


# =============================================================================
# Tensor Decoder
# =============================================================================


class TensorDataMissing(ValueError):
    """An ExperimentalTensor message arrived with no data.

    From a CUDA-backed publisher this means the message was taken after the
    backend recycled its memory, as with ImageDataMissing.
    """


def decode_tensor(msg: Any, shape: tuple[int, ...], dtype: str) -> Any:
    """
    Decode a tensor_msgs/ExperimentalTensor to an array of ``shape`` and ``dtype``.

    Reads the message as torch_conversions does: one-lane DLPack dtypes,
    element strides (empty means row-major contiguous), and a byte offset into
    ``data``, all bounds-checked (by :func:`message_tensor`). A host message is copied, cast to ``dtype``.
    A message in device memory stays there, cast on the device only when its
    dtype differs.
    """
    msg_shape = tuple(int(n) for n in msg.shape)
    if msg_shape != shape:
        raise ValueError(
            f"ExperimentalTensor has shape {list(msg_shape)}, but the stream declares {list(shape)}; "
            f"set the stream's 'shape:' to the tensor's shape"
        )
    lanes = int(msg.dtype_lanes)
    msg_dtype = DLPACK_DTYPES.get((int(msg.dtype_code), int(msg.dtype_bits))) if lanes == 1 else None
    if msg_dtype is None:
        raise ValueError(
            f"ExperimentalTensor dtype (code {msg.dtype_code}, {msg.dtype_bits} bits, {lanes} lanes) is not supported"
        )
    strides = tuple(int(s) for s in msg.strides)
    if not strides:
        strides = tuple(int(np.prod(shape[i + 1 :])) for i in range(len(shape)))
    if len(strides) != len(shape):
        raise ValueError(f"ExperimentalTensor has {len(strides)} strides for {len(shape)} dimensions")
    if any(s < 0 for s in strides):
        raise ValueError(f"ExperimentalTensor has negative strides {list(strides)}")
    if len(msg.data) == 0:
        raise TensorDataMissing(
            "ExperimentalTensor message has no data. From a CUDA-backed publisher, the message was taken after "
            "its memory was recycled: keep the subscription's QoS history shallow and its callbacks fast."
        )
    tensor = message_tensor(msg.data, msg_dtype, shape, strides, int(msg.byte_offset))
    if isinstance(tensor, np.ndarray):
        return tensor.astype(dtype)  # a copy, so the frame doesn't hold the message's buffer
    if msg_dtype == dtype:
        return tensor  # the view holds the message's read handle, as a device image does
    import torch

    return tensor.to(getattr(torch, dtype))


@register_decoder("tensor_msgs/msg/ExperimentalTensor", dtype="float32", device_capable=True)
def _dec_tensor(msg: Any, spec: StreamSpec) -> Any:
    """Decode tensor_msgs/ExperimentalTensor to the stream's declared shape and dtype.

    On an image key the spec's shape and dtype describe the frame after its
    operators (resized, ``video`` or ``depth``), so the tensor decodes like
    any image: full resolution at the key's channel count and pixel dtype, at
    its declared ``shape`` or else its own, and the resize runs after.
    """
    if spec.is_image:
        channels, pixel = image_channels(spec.dtype), image_pixel_dtype(spec.dtype)
        shape = spec.source.shape or tuple(int(n) for n in msg.shape)
        if len(shape) != 3 or shape[2] != channels:
            raise ValueError(
                f"ExperimentalTensor on image key '{spec.key}' has shape {list(shape)}; "
                f"a {spec.dtype} image tensor is (height, width, {channels})"
            )
        msg_dtype = DLPACK_DTYPES.get((int(msg.dtype_code), int(msg.dtype_bits)))
        if msg_dtype != pixel or int(msg.dtype_lanes) != 1:
            # Casting a float image to uint8 would truncate [0, 1] pixels to black.
            raise ValueError(
                f"ExperimentalTensor on image key '{spec.key}' is {msg_dtype or 'an unsupported dtype'}; "
                f"a {spec.dtype} image tensor is {pixel}"
            )
        return decode_tensor(msg, shape, pixel)
    return decode_tensor(msg, spec.shape, spec.dtype)


# =============================================================================
# JointState Decoder
# =============================================================================


@register_decoder(
    "sensor_msgs/msg/JointState",
    dtype="float64",
    requires_select=True,
    canonical=field_canonical(JOINT_STATE_FIELDS, default="position", msg_type="JointState"),
)
def _dec_joint_state(msg: Any, spec: StreamSpec) -> np.ndarray:
    """
    Decode sensor_msgs/JointState.

    Selector names like ["position.joint1", "velocity.joint2"] extract fields
    by joint-name lookup; a bare name means position.
    """
    if not spec.names:
        raise ValueError("JointState decoder requires select (e.g. [position.joint1, velocity.joint2])")
    return gather_named_fields(spec.names, msg.name, msg, JOINT_STATE_FIELDS, default="position", msg_type="JointState")


# =============================================================================
# Dotted-Path Decoders (Imu / Odometry / Twist / TwistStamped)
# =============================================================================


def _make_dotted_decoder(msg_name: str, example: str):
    """Build a decoder whose selector names are root-relative dotted paths.

    Root-relative for every type — a stamped wrapper (TwistStamped) is NOT
    transparent, so contracts name the wrapped field explicitly
    (``twist.linear.x``, like Odometry's ``twist.twist.angular.z``).
    """

    def decode(msg: Any, spec: StreamSpec) -> np.ndarray:
        if not spec.names:
            raise ValueError(f"{msg_name} decoder requires select (e.g. [{example}])")
        return np.asarray([float(dot_get(msg, name)) for name in spec.names], dtype=np.float64)

    decode.__doc__ = f"Decode {msg_name}: selector names are root-relative dotted paths (e.g. [{example}])."
    return decode


for _type, _name, _example in (
    ("sensor_msgs/msg/Imu", "Imu", "orientation.x, angular_velocity.z"),
    ("nav_msgs/msg/Odometry", "Odometry", "pose.pose.position.x, twist.twist.angular.z"),
    ("geometry_msgs/msg/Twist", "Twist", "linear.x, angular.z"),
    ("geometry_msgs/msg/TwistStamped", "TwistStamped", "twist.linear.x, twist.angular.z"),
):
    register_decoder(_type, dtype="float64", requires_select=True)(_make_dotted_decoder(_name, _example))


# =============================================================================
# MultiDOFCommand Decoder
# =============================================================================


@register_decoder(
    "control_msgs/msg/MultiDOFCommand",
    dtype="float64",
    requires_select=True,
    canonical=field_canonical(MULTIDOF_FIELDS, default="values", msg_type="MultiDOFCommand"),
)
def _dec_multidof_command(msg: Any, spec: StreamSpec) -> np.ndarray:
    """
    Decode control_msgs/MultiDOFCommand.

    Selector names like ["values.joint1", "values_dot.joint1"] extract DOF
    values by name; a bare name means values.
    """
    if not spec.names:
        raise ValueError("MultiDOFCommand decoder requires select (e.g. [values.joint1, values_dot.joint1])")
    return gather_named_fields(
        spec.names, msg.dof_names, msg, MULTIDOF_FIELDS, default="values", msg_type="MultiDOFCommand"
    )


# =============================================================================
# JointTrajectory Decoder
# =============================================================================


@register_decoder(
    "trajectory_msgs/msg/JointTrajectory",
    dtype="float64",
    requires_select=True,
    canonical=field_canonical(
        JOINT_TRAJECTORY_FIELDS,
        default="position",
        msg_type="JointTrajectoryPoint",
        spelling=JOINT_TRAJECTORY_SPELLING,
    ),
)
def _dec_joint_trajectory(msg: Any, spec: StreamSpec) -> np.ndarray | Timed:
    """
    Decode trajectory_msgs/JointTrajectory: each point, from when the one before it is due.

    One point decodes to its values. Several decode to a
    :class:`~rosetta.codecs.Timed` schedule: point ``i`` is the target from
    when point ``i - 1`` is due (from the stamp for point 0) until it is
    due itself, so a frame at each tick gets the point being moved toward.
    A recording of whole trajectories then ports to the action playing at
    each tick.

    Selector names like ["position.joint1", "velocity.joint2"] extract fields
    by joint name from each point; a bare name means position.

    Field name aliases (both singular and plural are accepted):
      position / positions, velocity / velocities,
      acceleration / accelerations, effort
    """
    if not spec.names:
        raise ValueError("JointTrajectory decoder requires select (e.g. [position.joint1, velocity.joint2])")
    if not msg.points:
        # An empty trajectory (a common "cancel" convention) carries none of
        # the selected fields — raise so ingest drops this message with
        # context instead of poisoning the stream with a wrong-width value.
        raise ValueError(f"JointTrajectory message has no points; cannot decode {list(spec.names)}")
    rows = [
        gather_named_fields(
            spec.names,
            msg.joint_names,
            point,
            JOINT_TRAJECTORY_FIELDS,
            default="position",
            msg_type="JointTrajectoryPoint",
        )
        for point in msg.points
    ]
    if len(rows) == 1:
        return rows[0]
    due = [point.time_from_start.sec * 1_000_000_000 + point.time_from_start.nanosec for point in msg.points]
    return Timed(np.array([0, *due[:-1]], np.int64), np.stack(rows), due[-1])


# =============================================================================
# Joy Decoder
# =============================================================================


@register_decoder("sensor_msgs/msg/Joy", dtype="float32", requires_select=True, canonical=joy_canonical)
def _dec_joy(msg: Any, spec: StreamSpec) -> np.ndarray:
    """
    Decode sensor_msgs/Joy.

    Selector names like ["axes.0", "axes.1", "buttons.0"] extract specific
    axes/buttons by index; a bare index means axes. Buttons are cast to
    float32 (0.0 / 1.0).
    """
    if not spec.names:
        raise ValueError("Joy decoder requires select (e.g. [axes.0, buttons.0])")

    out = []
    for selector in spec.names:
        field, idx = parse_joy_selector(selector)
        values = msg.axes if field == "axes" else msg.buttons
        if idx >= len(values):
            raise ValueError(f"Joy {field} index {idx} out of range (len={len(values)})")
        out.append(float(values[idx]))

    return np.asarray(out, dtype=np.float32)


# =============================================================================
# Array Decoders
# =============================================================================


@register_decoder("std_msgs/msg/Float32MultiArray", dtype="float32")
def _dec_float32_array(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Float32MultiArray to float32 array."""
    _ = spec  # Unused - no selector needed for arrays
    return np.asarray(msg.data, dtype=np.float32)


@register_decoder("std_msgs/msg/Float64MultiArray", dtype="float64")
def _dec_float64_array(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Float64MultiArray to float64 array."""
    _ = spec  # Unused - no selector needed for arrays
    return np.asarray(msg.data, dtype=np.float64)


@register_decoder("std_msgs/msg/Int32MultiArray", dtype="int32")
def _dec_int32_array(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Int32MultiArray to int32 array."""
    _ = spec  # Unused - no selector needed for arrays
    return np.asarray(msg.data, dtype=np.int32)


# =============================================================================
# Scalar Decoders
# =============================================================================


@register_decoder("std_msgs/msg/Float32", dtype="float32")
def _dec_float32(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Float32 to float32 scalar."""
    _ = spec  # Unused
    return np.array([msg.data], dtype=np.float32)


@register_decoder("std_msgs/msg/Float64", dtype="float64")
def _dec_float64(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Float64 to float64 scalar."""
    _ = spec  # Unused
    return np.array([msg.data], dtype=np.float64)


@register_decoder("std_msgs/msg/Int8", dtype="int32")
def _dec_int8(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Int8 to an int32 scalar: the dtype vocabulary has no int8."""
    _ = spec  # Unused
    return np.array([msg.data], dtype=np.int32)


@register_decoder("std_msgs/msg/Int32", dtype="int32")
def _dec_int32(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Int32 to int32 scalar."""
    _ = spec  # Unused
    return np.array([msg.data], dtype=np.int32)


@register_decoder("std_msgs/msg/Int64", dtype="int64")
def _dec_int64(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Int64 to int64 scalar."""
    _ = spec  # Unused
    return np.array([msg.data], dtype=np.int64)


@register_decoder("std_msgs/msg/Bool", dtype="bool")
def _dec_bool(msg: Any, spec: StreamSpec) -> np.ndarray:
    """Decode std_msgs/Bool to bool scalar."""
    _ = spec  # Unused
    return np.array([msg.data], dtype=bool)


@register_decoder("std_msgs/msg/String", dtype="string")
def _dec_string(msg: Any, spec: StreamSpec) -> str:
    """Decode std_msgs/String to Python string."""
    _ = spec  # Unused
    return str(msg.data)
