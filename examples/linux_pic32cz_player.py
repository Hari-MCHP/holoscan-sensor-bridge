# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Camera video from a PIC32CZ microcontroller acting as a Holoscan Sensor Bridge
# device (firmware: pic32czca-holoscan-sensor-bridge-mcc-vscode, config.mcc/src/hsb.c).
#
# The board is not an FPGA: it enumerates over BOOTP (UDP 12267/12268), answers ECB
# register access on UDP 8192, and sends RoCE-formatted frames inside UDP datagrams,
# which is what LinuxReceiverOp receives. The payload is raw 320x240 RGB565 from a UVC
# camera, so there is no CSI/Bayer pipeline and no sensor driver:
#
#   LinuxReceiverOp -> Rgb565ToRgbOp -> HolovizOp
#
# Rgb565ToRgbOp unpacks RGB565 to RGB8 on the GPU, because neither this repo's
# CsiToBayerOp/ImageProcessorOp nor HolovizOp handle RGB565.
#
# --frame-limit is the receiver's frame_limit parameter: the receiver ends the run after
# that many frames.
#
# Usage:
#   linux_pic32cz_player.py [OPTIONS]
#
# Options:
#   --hololink IP        IP address of the board (default: 192.168.100.11)
#   --frame-limit N      Number of frames to capture (default: unlimited)
#   --headless           Run without opening a window (still renders, presents nowhere)
#   --fullscreen         Run in fullscreen mode
#   --big-endian         Treat each RGB565 pixel as big-endian (if colors look wrong)
#   --log-level N        Python logging level (default: 20 = INFO)
#
# Raise the socket buffer first or frames will drop on a busy host:
#   sudo sysctl -w net.core.rmem_max=33554432

import argparse
import logging
import sys

import cupy as cp
import holoscan as hs
import holoscan_visualization as hz  # noqa: F401 -- registers "holoscan.visualization.HolovizOp"
from cuda.bindings import driver as cuda_driver

import hololink as hl

WIDTH = 320
HEIGHT = 240
FRAME_SIZE = WIDTH * HEIGHT * 2  # RGB565, 2 bytes per pixel


def _cuda_check(result):
    err = result[0]
    if err != cuda_driver.CUresult.CUDA_SUCCESS:
        _, description = cuda_driver.cuGetErrorString(err)
        raise RuntimeError(f"CUDA error: {description}")
    if len(result) == 2:
        return result[1]
    return result[1:]


class Rgb565ToRgbOp(hs.Operator):
    """Converts a received RGB565 frame (one byte tensor) to an RGB8 image.

    big_endian selects the byte order of each 16-bit pixel. The firmware sends the
    pixels as the camera path stores them (little-endian); flip it if the colors
    look wrong, as with PIXELS_BIG_ENDIAN in the old hvid_haud_receiver.py.
    """

    in_tensor = hs.Input("in_tensor", hs.payload.Tensor)
    output = hs.Output("output", hs.schema.Image)

    width = hs.Param(WIDTH)
    height = hs.Param(HEIGHT)
    big_endian = hs.Param(False)

    def setup(self, spec):
        spec.input(self.in_tensor, queue_depth=1)
        spec.output(self.output).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                dtype=hs.tensor.DLDataType(1, 8, 1),
                rank=3,
            ),
            hs.tensor.byte_span(WIDTH * HEIGHT * 3),
            field="data",
        )

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.in_tensor))

    def start(self):
        self._frames = 0
        self._short = 0

    def compute(self, context):
        with context.stream():
            self._compute(cp.cuda.get_current_stream())

    def _compute(self, stream):
        tensor = self.in_tensor.receive_data()
        raw = cp.from_dlpack(
            tensor.__dlpack__(stream=stream.ptr, max_version=(1, 0), copy=False)
        )

        pixels = self.width * self.height
        if raw.size < pixels * 2:
            # A frame with lost packets is still delivered, but a short buffer
            # cannot be shown.
            self._short += 1
            if self._short in (1, 10, 100):
                logging.warning(
                    "short frame: %d of %d bytes (%d so far)",
                    raw.size,
                    pixels * 2,
                    self._short,
                )
            return

        pair = raw[: pixels * 2].reshape(pixels, 2).astype(cp.uint16)
        if self.big_endian:
            px = (pair[:, 0] << 8) | pair[:, 1]
        else:
            px = (pair[:, 1] << 8) | pair[:, 0]

        r5 = (px >> 11) & 0x1F
        g6 = (px >> 5) & 0x3F
        b5 = px & 0x1F
        rgb = cp.empty((pixels, 3), dtype=cp.uint8)
        rgb[:, 0] = ((r5 << 3) | (r5 >> 2)).astype(cp.uint8)
        rgb[:, 1] = ((g6 << 2) | (g6 >> 4)).astype(cp.uint8)
        rgb[:, 2] = ((b5 << 3) | (b5 >> 2)).astype(cp.uint8)
        rgb = rgb.reshape(self.height, self.width, 3)

        descriptor = hs.schema.Image(
            height=self.height,
            width=self.width,
            encoding=hs.schema.image.ImageEncoding.RGB8,
        )
        request = hs.tensor.LoanRequest(
            shape=rgb.shape, dtype=hs.tensor.DLDataType(1, 8, 1)
        )
        with self.output.allocate_tensors(descriptor, {"data": request}) as loan:
            out = loan.tensors["data"]
            memory = cp.cuda.UnownedMemory(out.data, rgb.nbytes, out)
            destination = cp.ndarray(
                rgb.shape,
                dtype=cp.uint8,
                memptr=cp.cuda.MemoryPointer(memory, 0),
            )
            destination[...] = rgb

        self._frames += 1
        if self._frames % 100 == 0:
            logging.info("displayed %d frames", self._frames)


class DiscardImageOp(hs.Operator):
    """With --headless, HolovizOp renders into a CUDA image on its output; the output
    must be consumed, and this drops each rendered frame."""

    input = hs.Input("input", hs.schema.Image)

    def setup(self, spec):
        spec.input(self.input, queue_depth=1)

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.input))

    def compute(self, context):
        self.input.receive_data()


def run(hololink_ip, frame_limit, headless, fullscreen, big_endian):
    cuda_device_ordinal = 0

    print("Initializing CUDA...")
    _cuda_check(cuda_driver.cuInit(0))
    cu_device = _cuda_check(cuda_driver.cuDeviceGet(cuda_device_ordinal))
    cu_context = _cuda_check(cuda_driver.cuDevicePrimaryCtxRetain(cu_device))
    cuda_driver.cuCtxSetCurrent(cu_context)

    print(f"Waiting for the board at {hololink_ip} (BOOTP broadcast on UDP 12267)...")
    metadata = hl.find_channel(hololink_ip)
    channel = hl.DataChannel(metadata)

    hololink_dev = channel.hololink()
    hololink_dev.start()

    graph = hs.Graph("hsb_camera_player")

    # The board streams as soon as the receiver configures the data channel; there
    # is no sensor to start or stop, so the device callbacks are no-ops.
    rx = graph.op(
        hl.operators.LinuxReceiverOp,
        "rx",
        data_channel=channel,
        frame_context=int(cu_context),
        device_start=lambda: None,
        device_stop=lambda: None,
        frame_size=FRAME_SIZE,
        frame_limit=frame_limit or 0,
        frame_limit_ends_run=True,
    )

    convert = graph.op(
        Rgb565ToRgbOp,
        "rgb565_to_rgb",
        width=WIDTH,
        height=HEIGHT,
        big_endian=big_endian,
    )
    # Keep only the newest frame: a slow display drops old frames instead of
    # backing up the receiver. The receiver's metadata output stays unconnected.
    graph.add_flow(
        rx.tensor,
        convert.in_tensor,
        queue_policy=hs.QueuePolicy.DROP_OLDEST,
        queue_depth=1,
    )

    if headless:
        sink = {
            "kind": "cuda",
            "width": WIDTH,
            "height": HEIGHT,
            "format": "rgba8_srgb",
        }
    else:
        sink = {
            "kind": "window",
            "title": "PIC32CZ camera (Holoscan Sensor Bridge)",
            "width": WIDTH * 2,
            "height": HEIGHT * 2,
            "fullscreen": fullscreen,
            "close_on_escape": True,
        }
    viz = graph.op(
        "holoscan.visualization.HolovizOp",
        "holoviz",
        layers=[
            {
                "port_name": "video",
                "kind": "image",
                "format": "rgb8_unorm",
                "max_width": WIDTH,
                "max_height": HEIGHT,
            }
        ],
        sink=sink,
        trigger={"kind": "layer"},
    )
    graph.add_flow(
        convert.output,
        viz.video,
        queue_policy=hs.QueuePolicy.DROP_OLDEST,
        queue_depth=1,
    )
    if headless:
        discard = graph.op(DiscardImageOp, "discard")
        graph.add_flow(
            viz.output,
            discard.input,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
            queue_depth=1,
        )

    clock_key = graph.add_clock(hs.RealtimeClock, "clock")
    graph.set_default_clock(clock_key)

    options = hs.CompileOptions()
    options.deployment.bind_tensor_output_device(
        operator_path="rx",
        output_port="tensor",
        device=hs.execution.DeviceId(cuda_device_ordinal),
    )
    options.deployment.bind_tensor_output_device(
        operator_path="rgb565_to_rgb",
        output_port="output",
        device=hs.execution.DeviceId(cuda_device_ordinal),
    )
    if headless:
        options.deployment.bind_tensor_output_device(
            operator_path="holoviz",
            output_port="output",
            device=hs.execution.DeviceId(cuda_device_ordinal),
        )

    plan = hs.compile(graph, options)
    if not plan.ok:
        print("Graph compilation failed:", file=sys.stderr)
        for diag in plan.diagnostics:
            print(f"  {diag}", file=sys.stderr)
        hololink_dev.stop()
        _cuda_check(cuda_driver.cuDevicePrimaryCtxRelease(cu_device))
        return 1

    print(f"Receiving {WIDTH}x{HEIGHT} RGB565 -- running (Ctrl+C to stop)...")
    try:
        with hs.run_async(plan) as session:
            try:
                session.wait()
            except KeyboardInterrupt:
                session.request_stop()
                session.wait()
            failed = any(
                diag.severity == hs.diagnostics.DiagnosticSeverity.ERROR
                for diag in session.diagnostics
            )
    finally:
        hololink_dev.stop()
        _cuda_check(cuda_driver.cuDevicePrimaryCtxRelease(cu_device))

    if failed:
        print("Run failed; see runtime diagnostics above.", file=sys.stderr)
        return 1
    print("Done.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="PIC32CZ camera player (HSB)")
    parser.add_argument(
        "--hololink",
        default="192.168.100.11",
        help="IP address of the board (default: 192.168.100.11)",
    )
    parser.add_argument(
        "--frame-limit", type=int, default=None, help="Exit after this many frames"
    )
    parser.add_argument("--headless", action="store_true", help="Do not open a window")
    parser.add_argument("--fullscreen", action="store_true", help="Fullscreen window")
    parser.add_argument(
        "--big-endian",
        action="store_true",
        help="Treat each RGB565 pixel as big-endian (try this if colors look wrong)",
    )
    parser.add_argument(
        "--log-level", type=int, default=20, help="Python logging level (default: 20)"
    )
    args = parser.parse_args()

    logging.basicConfig(level=args.log_level)
    return run(
        args.hololink,
        args.frame_limit,
        args.headless,
        args.fullscreen,
        args.big_endian,
    )


if __name__ == "__main__":
    sys.exit(main())
