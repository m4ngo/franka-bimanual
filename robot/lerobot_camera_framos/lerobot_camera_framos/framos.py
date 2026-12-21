"""FRAMOS D400e camera wrapper using the FRAMOS-built pyrealsense2.

The FRAMOS D415e is a GigE-Vision RealSense module: depth and RGB share one
IP and arrive on different GVSP channels. Using the FRAMOS librealsense2 SDK
gives us simultaneous color + aligned depth in a single pipeline, which the
plain Aravis path cannot provide.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs
from numpy.typing import NDArray

from lerobot.cameras.camera import Camera

from .config_framos import FramosCameraConfig

logger = logging.getLogger(__name__)


_FORMAT_LOOKUP: dict[str, int] = {
    "bgr8": rs.format.bgr8,
    "rgb8": rs.format.rgb8,
    "yuyv": rs.format.yuyv,
    "z16": rs.format.z16,
    "y8": rs.format.y8,
    "y16": rs.format.y16,
}

_STREAM_LOOKUP: dict[str, int] = {
    "color": rs.stream.color,
    "depth": rs.stream.depth,
    "infrared": rs.stream.infrared,
}

# D415 / D415e RGB + depth video modes only expose these frame rates (not e.g. 20).
_SUPPORTED_STREAM_FPS: tuple[int, ...] = (6, 15, 30, 60, 90)


def _snap_stream_fps(requested: int | None) -> int:
    if requested is None:
        return 30
    req = int(max(1, min(requested, 90)))
    if req in _SUPPORTED_STREAM_FPS:
        return req
    return min(_SUPPORTED_STREAM_FPS, key=lambda f: abs(f - req))


class FramosCamera(Camera):
    def __init__(self, config: FramosCameraConfig):
        super().__init__(config)
        self._config = config
        self._name = config.name
        self._ip = config.ip
        self._serial = config.serial_number

        self._pipeline: rs.pipeline | None = None
        self._profile: rs.pipeline_profile | None = None
        self._aligner: rs.align | None = None
        self._last_color: np.ndarray | None = None
        self._last_depth: np.ndarray | None = None
        # Full-resolution color frame (before policy-output resize), kept in sync with
        # _last_depth so get_full_point_cloud() can look up per-pixel RGB values.
        self._last_color_full: np.ndarray | None = None
        self._vertices: np.ndarray | None = None
        self._depth_scale: float = 0.001

        self._intrinsics = np.asarray(config.intrinsic_matrix, dtype=np.float64)
        self._r_world_from_cam = np.asarray(config.r_cam_in_world, dtype=np.float64)
        self._t_world_from_cam = np.asarray(config.t_cam_in_world, dtype=np.float64)
        self._rng = np.random.default_rng()

        self._output_width = int(config.width) if config.width is not None else int(config.color_width)
        self._output_height = int(config.height) if config.height is not None else int(config.color_height)

        # Blob/outlier filter params (see _filter_lone_points). Still settable on
        # the instance; the config fields are what make the cost A/B-able.
        self._blob_filter_enabled: bool = bool(getattr(config, "blob_filter", True))
        self._blob_filter_min_neighbors: int = int(getattr(config, "blob_filter_min_neighbors", 20))
        self._blob_filter_radius_m: float = float(getattr(config, "blob_filter_radius_m", 0.01))
        # Table band: world z within _table_margin of the table top _table_z.
        self._table_z = float(config.table_surface_m)
        self._table_margin = float(config.table_margin_m)
        self._drop_below_table_enabled = bool(config.below_table_filter)
        self._table_keep = float(config.table_band_keep_fraction)

    @property
    def is_connected(self) -> bool:
        return self._pipeline is not None and self._profile is not None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        ctx = rs.context()
        out: list[dict[str, Any]] = []
        for dev in ctx.devices:
            entry = {
                "name": dev.get_info(rs.camera_info.name),
                "serial_number": dev.get_info(rs.camera_info.serial_number),
            }
            try:
                entry["ip"] = dev.get_info(rs.camera_info.ip_address)
            except Exception:
                pass
            try:
                entry["firmware_version"] = dev.get_info(rs.camera_info.firmware_version)
            except Exception:
                pass
            out.append(entry)
        return out

    def connect(self, warmup: bool = False) -> None:
        self.disconnect()

        cfg = rs.config()
        # Prefer pinning the device by serial number when supplied; otherwise
        # let the pipeline grab whichever D400e the context returns.
        if self._serial:
            cfg.enable_device(self._serial)

        policy_fps = self._config.fps
        if self._config.streaming_fps is not None:
            stream_fps = _snap_stream_fps(self._config.streaming_fps)
        else:
            stream_fps = _snap_stream_fps(
                int(policy_fps) if policy_fps is not None else None
            )
        if policy_fps is not None and stream_fps != int(policy_fps):
            logger.warning(
                "FRAMOS %s: pipeline FPS %d is not supported by the device; using %d",
                self._name,
                int(policy_fps),
                stream_fps,
            )

        if self._config.enable_depth:
            cfg.enable_stream(
                rs.stream.depth,
                int(self._config.depth_width),
                int(self._config.depth_height),
                _FORMAT_LOOKUP.get(self._config.depth_format.lower(), rs.format.z16),
                stream_fps,
            )
        if self._config.enable_color:
            cfg.enable_stream(
                rs.stream.color,
                int(self._config.color_width),
                int(self._config.color_height),
                _FORMAT_LOOKUP.get(self._config.color_format.lower(), rs.format.bgr8),
                stream_fps,
            )

        pipeline = rs.pipeline()
        try:
            profile = pipeline.start(cfg)
        except Exception as exc:
            try:
                pipeline.stop()
            except Exception:
                pass
            raise RuntimeError(
                f"FRAMOS {self._name}: pipeline.start failed: {exc}. "
                "Check stream resolution/format/FPS against rs-enumerate-devices / "
                "sensor.get_stream_profiles(); LeRobot `fps` is often 20 but RealSense "
                "requires 6/15/30/60/90 — set `streaming_fps` on FramosCameraConfig if needed."
            ) from exc

        self._pipeline = pipeline
        self._profile = profile

        if self._config.enable_color and self._config.enable_depth:
            align_target = _STREAM_LOOKUP.get(self._config.align_to.lower(), rs.stream.color)
            self._aligner = rs.align(align_target)
        else:
            self._aligner = None

        device = profile.get_device()
        try:
            self._depth_scale = float(device.first_depth_sensor().get_depth_scale())
        except Exception:
            self._depth_scale = 0.001
        self._apply_options(device)

        # if warmup:
        #     # FRAMOS D415e color sensor needs a few frames before AE settles.
        #     for _ in range(10):
        #         try:
        #             self._pipeline.wait_for_frames(timeout_ms=500)
        #         except Exception:
        #             pass
        #     self._last_color = self.read()

        logger.info(
            "Connected FRAMOS camera %s (sn=%s ip=%s)",
            self._name,
            self._serial,
            self._ip,
        )

    def read(self) -> NDArray[Any]:
        if self._config.enable_color:
            return self._fetch_color(timeout_ms=1000.0, allow_stale=False)
        return self.read_depth()

    def async_read(self, timeout_ms: float = 500) -> NDArray[Any]:
        if self._config.enable_color:
            return self._fetch_color(timeout_ms=timeout_ms, allow_stale=True)
        return self.read_depth(timeout_ms=timeout_ms)

    def read_depth(self, timeout_ms: float = 1000.0) -> NDArray[Any]:
        if self._pipeline is None:
            return self._blank_depth()
        try:
            frames = self._pipeline.wait_for_frames(timeout_ms=int(timeout_ms))
        except Exception as exc:
            if self._last_depth is not None:
                return self._last_depth.copy()
            raise TimeoutError(f"FRAMOS {self._name}: depth read timed out") from exc

        if self._aligner is not None:
            frames = self._aligner.process(frames)

        depth = frames.get_depth_frame()
        if not depth:
            if self._last_depth is not None:
                return self._last_depth.copy()
            return self._blank_depth()
        # Copy, never the frame's own buffer: get_data() is a zero-copy view and
        # librealsense recycles that memory once the frame is released, so a
        # cached view tears under get_cropped_point_cloud, which reads it later.
        self._last_depth = np.array(depth.get_data(), copy=True)
        return self._last_depth.copy()

    def disconnect(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                logger.debug(
                    "Failed to stop FRAMOS pipeline for %s", self._name, exc_info=True
                )
        self._pipeline = None
        self._profile = None
        self._aligner = None

    def _drop_below_table(self, points: np.ndarray) -> np.ndarray:
        """Drop world points more than the margin under the table top; no-op when off."""
        if not self._drop_below_table_enabled:
            return points
        return points[points[:, 2] >= self._table_z - self._table_margin]

    def _thin_table_band(self, points: np.ndarray) -> np.ndarray:
        """Keep `_table_keep` of the points within the margin of the table top; 1.0 = no-op."""
        if self._table_keep >= 1.0:
            return points
        band = np.abs(points[:, 2] - self._table_z) <= self._table_margin
        return points[~band | (self._rng.random(points.shape[0]) < self._table_keep)]

    def _filter_lone_points(self, points: np.ndarray) -> np.ndarray:
        """Remove isolated points ("blob detection" for point clouds).

        A point survives only if at least `_blob_filter_min_neighbors` other
        points fall in the 3x3x3 block of `_blob_filter_radius_m` voxels
        centred on its own voxel (a spatial density filter). Points that don't
        clear that bar are treated as sensor noise / stray returns and dropped
        before subsampling, so `num_points` is spent on points that belong to
        real surface blobs rather than isolated noise.

        Bucket counting is O(N) and stays in numpy, unlike the KD-tree radius
        query it replaces; the 3-voxel block circumscribes the ball of radius
        `_blob_filter_radius_m`, so the count is an upper bound on the true
        in-radius neighbour count and dense surfaces survive at any range.

        No-ops (returns `points` unchanged) if filtering is disabled or if
        there are too few points for a meaningful neighborhood test.
        """
        if not self._blob_filter_enabled or points.shape[0] < self._blob_filter_min_neighbors + 1:
            return points

        side = float(self._blob_filter_radius_m)
        if side <= 0.0:
            return points

        # Voxel index per point, shifted by 1 so the +/-1 shifts below stay in range.
        q = np.floor(points / side).astype(np.int64)
        q -= q.min(axis=0) - 1
        span = q.max(axis=0) + 2
        key = (q[:, 0] * span[1] + q[:, 1]) * span[2] + q[:, 2]

        uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        totals = np.zeros(uniq.size, dtype=np.int64)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    shifted = uniq + (dx * span[1] + dy) * span[2] + dz
                    pos = np.searchsorted(uniq, shifted)
                    np.clip(pos, 0, uniq.size - 1, out=pos)
                    totals += np.where(uniq[pos] == shifted, cnt[pos], 0)

        # totals counts the point itself, so require min_neighbors + 1.
        return points[totals[inv] > self._blob_filter_min_neighbors]

    def get_cropped_point_cloud(
        self,
        center: np.ndarray | None = None,
        radius_m: float | None = None,
        num_points: int = 2048,
        stride: int = 2,
    ) -> np.ndarray:
        """Project depth to world space, optionally crop to a world-axis-aligned
        BOX of half-extent `radius_m` around `center` (matching the sim collect
        crop; see rollouts/residual/STUDENT_INPUT_PARITY.md F8), filter out isolated/lone points
        (points without enough nearby neighbors — a spatial density filter
        analogous to blob detection, see `_filter_lone_points`), then randomly
        subsample to `num_points`. Cropping/filtering/downsampling all happen
        here, before the array crosses the thread-pool boundary.

        Hot path in the control loop (~2-4 ms at 720p, stride 2, filter off;
        add a few ms when the blob filter is enabled since it builds a KD-tree
        over the cropped points):
        - The pixel grid is strided before deprojection; a 720p frame still leaves
          ~10x more crop candidates than num_points, so the sample distribution is
          unaffected while the crop test shrinks by stride^2.
        - Crop math runs in float32; depth is uint16 * scale so no isfinite pass
          is needed (the product is always finite).
        - Two-stage crop: a camera-frame prefilter with the circumscribed ball
          (radius sqrt(3)*radius_m — rotation-invariant, so valid before the R/t
          transform), then the exact world-frame L-inf box test on the survivors.
          Only ball survivors get the matmul.
        - Lone-point filtering runs on the (small) cropped/surviving set, not the
          full frame, and happens before subsampling so `num_points` isn't wasted
          on noise that would otherwise get filtered later.
        """
        depth_image = self._last_depth
        if depth_image is None:
            return np.zeros((num_points, 3), dtype=np.float32)

        stride = max(1, int(stride))
        depth_m = np.asarray(depth_image)[::stride, ::stride].astype(np.float32) * self._depth_scale
        yy, xx = np.nonzero(depth_m > 0.0)
        if yy.size == 0:
            return np.zeros((num_points, 3), dtype=np.float32)
        z = depth_m[yy, xx]
        fx = float(self._intrinsics[0, 0])
        fy = float(self._intrinsics[1, 1])
        cx = float(self._intrinsics[0, 2])
        cy = float(self._intrinsics[1, 2])

        # Deproject to camera frame (strided indices map back to full-res pixels).
        x_cam = (xx.astype(np.float32) * stride - cx) * z / fx
        y_cam = (yy.astype(np.float32) * stride - cy) * z / fy

        if center is not None and radius_m is not None:
            center_w = np.asarray(center, dtype=np.float64)
            # center_cam = R^T @ (center_world - t)
            center_cam = (self._r_world_from_cam.T @ (center_w - self._t_world_from_cam)).astype(np.float32)
            # Circumscribed-ball prefilter (camera frame), then exact box test (world).
            d2 = (x_cam - center_cam[0]) ** 2 + (y_cam - center_cam[1]) ** 2 + (z - center_cam[2]) ** 2
            keep = np.flatnonzero(d2 <= 3.0 * np.float32(radius_m) ** 2)
            if keep.size == 0:
                return np.zeros((num_points, 3), dtype=np.float32)
            cam_points = np.stack((x_cam[keep], y_cam[keep], z[keep]), axis=1).astype(np.float64, copy=False)
            world_points = (self._r_world_from_cam @ cam_points.T).T + self._t_world_from_cam
            world_points = world_points[np.max(np.abs(world_points - center_w), axis=1) <= radius_m]
            world_points = self._drop_below_table(world_points)
            world_points = self._filter_lone_points(world_points)
            world_points = self._thin_table_band(world_points)
            if world_points.shape[0] == 0:
                return np.zeros((num_points, 3), dtype=np.float32)
            sel = self._rng.choice(world_points.shape[0], size=num_points,
                                   replace=world_points.shape[0] < num_points)
            return world_points[sel].astype(np.float32)

        cam_points = np.stack((x_cam, y_cam, z), axis=1).astype(np.float64, copy=False)
        world_points = (self._r_world_from_cam @ cam_points.T).T + self._t_world_from_cam
        world_points = self._drop_below_table(world_points)
        world_points = self._filter_lone_points(world_points)
        world_points = self._thin_table_band(world_points)
        if world_points.shape[0] == 0:
            return np.zeros((num_points, 3), dtype=np.float32)
        sel = self._rng.choice(world_points.shape[0], size=num_points,
                               replace=world_points.shape[0] < num_points)
        return world_points[sel].astype(np.float32)

    def get_full_point_cloud(self) -> np.ndarray:
        """Return ALL valid depth pixels projected to world space.

        Uses the depth frame cached by the most recent async_read / _fetch_color call.
        No subsampling is applied — the returned cloud may contain tens of thousands
        of points depending on camera resolution and scene coverage.

        Returns:
            float32 (N, 3) array in world-frame metres; shape (0, 3) if no depth
            data is available.
        """
        depth_image = self._last_depth
        if depth_image is None:
            return np.zeros((0, 3), dtype=np.float32)

        depth_m = np.asarray(depth_image, dtype=np.float32) * self._depth_scale
        valid = np.isfinite(depth_m) & (depth_m > 0.0)
        if not np.any(valid):
            return np.zeros((0, 3), dtype=np.float32)

        yy, xx = np.nonzero(valid)
        z = depth_m[yy, xx]
        fx = float(self._intrinsics[0, 0])
        fy = float(self._intrinsics[1, 1])
        cx = float(self._intrinsics[0, 2])
        cy = float(self._intrinsics[1, 2])

        x = (xx.astype(np.float32) - cx) * z / fx
        y = (yy.astype(np.float32) - cy) * z / fy
        cam_points = np.stack((x, y, z), axis=1).astype(np.float64, copy=False)
        world_points = (self._r_world_from_cam @ cam_points.T).T + self._t_world_from_cam
        xyz = world_points.astype(np.float32)

        # Attach per-point RGB when the full-res color frame is available and
        # its pixel grid matches the depth image (guaranteed when the aligner is
        # set to align depth→color, which is the default).
        # color_img = self._last_color_full
        # if (
        #     color_img is not None
        #     and color_img.ndim == 3
        #     and color_img.shape[:2] == depth_image.shape[:2]
        # ):
        #     rgb = color_img[yy, xx].astype(np.float32) / 255.0  # (N, 3) in [0, 1]
        #     return np.concatenate([xyz, rgb], axis=1)            # (N, 6)
        return xyz

    def get_depth(self) -> list[tuple[float, float, float]]:
        depth_image = self._last_depth
        if depth_image is None:
            return []

        depth_m = np.asarray(depth_image, dtype=np.float32) * self._depth_scale
        valid = np.isfinite(depth_m) & (depth_m > 0.0)
        if not np.any(valid):
            return []

        yy, xx = np.nonzero(valid)
        if yy.size >= 2048:
            idx = np.linspace(0, yy.size - 1, 2048, dtype=np.int64)
            yy = yy[idx]
            xx = xx[idx]
        else:
            reps = (2048 + yy.size - 1) // yy.size
            yy = np.tile(yy, reps)[:2048]
            xx = np.tile(xx, reps)[:2048]

        z = depth_m[yy, xx]
        fx = float(self._intrinsics[0, 0])
        fy = float(self._intrinsics[1, 1])
        cx = float(self._intrinsics[0, 2])
        cy = float(self._intrinsics[1, 2])

        x = (xx.astype(np.float32) - cx) * z / fx
        y = (yy.astype(np.float32) - cy) * z / fy
        cam_points = np.stack((x, y, z), axis=1).astype(np.float64, copy=False)
        world_points = (self._r_world_from_cam @ cam_points.T).T + self._t_world_from_cam
        return [(float(p[0]), float(p[1]), float(p[2])) for p in world_points]

    def _fetch_color(self, timeout_ms: float, allow_stale: bool) -> np.ndarray:
        if self._pipeline is None:
            return self._blank_color()

        deadline = time.monotonic() + max(timeout_ms / 1000.0, 0.0)
        while True:
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=int(timeout_ms))
            except Exception:
                if allow_stale and self._last_color is not None:
                    return self._last_color.copy()
                if time.monotonic() >= deadline:
                    if self._last_color is not None:
                        return self._last_color.copy()
                    raise TimeoutError(
                        f"FRAMOS {self._name}: color read timed out"
                    )
                continue

            if self._aligner is not None:
                frames = self._aligner.process(frames)

            color = frames.get_color_frame()
            depth = frames.get_depth_frame()
            if not color and not depth and not self._config.enable_color:
                # Color stream is disabled - return the last known color or blank.
                if self._last_color is not None:
                    return self._last_color.copy()
                return self._blank_color()

            if depth and self._config.enable_depth:
                # Copy: see read_depth -- the frame's buffer is recycled.
                self._last_depth = np.array(depth.get_data(), copy=True)

            if not color:
                if allow_stale and self._last_color is not None:
                    return self._last_color.copy()
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"FRAMOS {self._name}: color frame missing in frameset"
                    )
                continue

            arr = np.asanyarray(color.get_data())
            # Cache full-resolution frame (format-converted, not yet resized) so
            # get_full_point_cloud() can look up per-pixel RGB at depth resolution.
            full_arr = np.ascontiguousarray(arr)
            if full_arr.ndim == 3 and full_arr.shape[2] == 3 and self._config.color_format.lower() == "bgr8":
                full_arr = cv2.cvtColor(full_arr, cv2.COLOR_BGR2RGB)
            self._last_color_full = full_arr

            # Center-crop the color frame to the requested output aspect ratio
            # before resizing. This avoids skewing when downsampling from a
            # different source aspect ratio.
            if arr.ndim == 3:
                h, w = arr.shape[:2]
                desired_w = int(self._output_width)
                desired_h = int(self._output_height)
                if desired_h > 0 and desired_w > 0:
                    desired_ratio = float(desired_w) / float(desired_h)
                    current_ratio = float(w) / float(h)
                    if abs(current_ratio - desired_ratio) > 1e-6:
                        if current_ratio > desired_ratio:
                            # source is wider than desired -> crop width
                            crop_w = int(round(h * desired_ratio))
                            crop_x = (w - crop_w) // 2
                            arr = arr[:, crop_x : crop_x + crop_w]
                        else:
                            # source is taller than desired -> crop height
                            crop_h = int(round(w / desired_ratio))
                            crop_y = (h - crop_h) // 2
                            arr = arr[crop_y : crop_y + crop_h, :]

            if arr.ndim == 3 and (
                arr.shape[0] != self._output_height or arr.shape[1] != self._output_width
            ):
                arr = cv2.resize(
                    arr,
                    (self._output_width, self._output_height),
                    interpolation=cv2.INTER_AREA,
                )
            arr = np.ascontiguousarray(arr)
            # Match lerobot_camera_arv (Bayer→RGB): tensors are RGB channel order for LeRobot/stack.
            if arr.ndim == 3 and arr.shape[2] == 3 and self._config.color_format.lower() == "bgr8":
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            self._last_color = arr
            return arr.copy()

    def _apply_options(self, device: rs.device) -> None:
        if not self._config.options:
            return
        for sensor in device.sensors:
            for raw_key, value in self._config.options.items():
                opt_name = raw_key.lower()
                opt = getattr(rs.option, opt_name, None)
                if opt is None or not sensor.supports(opt):
                    continue
                try:
                    sensor.set_option(opt, float(value))
                    logger.info(
                        "FRAMOS %s: set %s=%s on %s",
                        self._name,
                        opt_name,
                        value,
                        sensor.get_info(rs.camera_info.name),
                    )
                except Exception:
                    logger.debug(
                        "FRAMOS %s: failed setting %s=%s",
                        self._name,
                        opt_name,
                        value,
                        exc_info=True,
                    )

    def _blank_color(self) -> np.ndarray:
        if self._last_color is not None:
            return self._last_color.copy()
        return np.zeros((self._output_height, self._output_width, 3), dtype=np.uint8)

    def _blank_depth(self) -> np.ndarray:
        if self._last_depth is not None:
            return self._last_depth.copy()
        return np.zeros(
            (int(self._config.depth_height), int(self._config.depth_width)),
            dtype=np.uint16,
        )

    def blank_frame(self) -> np.ndarray:
        return self._blank_color()