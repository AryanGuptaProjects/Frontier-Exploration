"""Frontier detection and clustering on 2D SLAM occupancy matrices."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class FrontierCluster:
    """Represents a cluster of frontier free-space (0) cells bordering unknown (-1)."""

    cells: np.ndarray  # shape (N, 2) of (row, col) indices
    centroid_xy: Tuple[float, float]  # safe world (x, y) goal in map frame
    distance_to_robot: float

    @property
    def size(self) -> int:
        return int(self.cells.shape[0])


@dataclass(frozen=True)
class FrontierResult:
    """Output of frontier detection on an occupancy matrix."""

    has_unknown: bool
    target: Optional[FrontierCluster]
    clusters: List[FrontierCluster]


def cell_to_world(
    row: float,
    col: float,
    resolution: float,
    origin_xy: Tuple[float, float],
    origin_yaw: float = 0.0,
) -> Tuple[float, float]:
    """Convert fractional (row, col) grid coordinates to world (x, y) in map frame."""
    local_x = (col + 0.5) * resolution
    local_y = (row + 0.5) * resolution
    if origin_yaw == 0.0:
        return (origin_xy[0] + local_x, origin_xy[1] + local_y)
    cos_y = math.cos(origin_yaw)
    sin_y = math.sin(origin_yaw)
    wx = origin_xy[0] + local_x * cos_y - local_y * sin_y
    wy = origin_xy[1] + local_x * sin_y + local_y * cos_y
    return (wx, wy)


def _dilate_mask(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Binary dilation of a 2D boolean mask with a circular structuring element."""
    if radius_cells <= 0 or not np.any(mask):
        return mask.copy()

    height, width = mask.shape
    dilated = np.zeros_like(mask, dtype=bool)
    r2 = radius_cells * radius_cells

    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            if dr * dr + dc * dc > r2:
                continue

            src_r_start = max(0, -dr)
            src_r_end = height - max(0, dr)
            dst_r_start = max(0, dr)
            dst_r_end = height - max(0, -dr)

            src_c_start = max(0, -dc)
            src_c_end = width - max(0, dc)
            dst_c_start = max(0, dc)
            dst_c_end = width - max(0, -dc)

            if src_r_start < src_r_end and src_c_start < src_c_end:
                dilated[dst_r_start:dst_r_end, dst_c_start:dst_c_end] |= mask[
                    src_r_start:src_r_end, src_c_start:src_c_end
                ]
    return dilated


def _extract_8_connected_clusters(frontier_mask: np.ndarray) -> List[np.ndarray]:
    """Group True cells in frontier_mask into 8-connected components."""
    coords = np.argwhere(frontier_mask)
    if coords.size == 0:
        return []

    height, width = frontier_mask.shape
    visited = np.zeros_like(frontier_mask, dtype=bool)
    neighbors = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )
    clusters: List[np.ndarray] = []

    for start_r, start_c in coords:
        sr = int(start_r)
        sc = int(start_c)
        if visited[sr, sc]:
            continue

        visited[sr, sc] = True
        queue = deque([(sr, sc)])
        component: List[Tuple[int, int]] = []

        while queue:
            r, c = queue.popleft()
            component.append((r, c))
            for dr, dc in neighbors:
                nr = r + dr
                nc = c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    if frontier_mask[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        queue.append((nr, nc))

        clusters.append(np.asarray(component, dtype=np.int32))

    return clusters


def _pick_safe_centroid_cell(
    cluster_cells: np.ndarray,
    safe_free_mask: np.ndarray,
    free_mask: np.ndarray,
    search_radius_cells: int,
    allow_unsafe_fallback: bool,
) -> Optional[Tuple[float, float]]:
    """Return a safe free (row, col) near the cluster's geometric centroid."""
    mean_r = float(np.mean(cluster_cells[:, 0]))
    mean_c = float(np.mean(cluster_cells[:, 1]))
    height, width = safe_free_mask.shape

    rounded_r = int(round(mean_r))
    rounded_c = int(round(mean_c))
    if 0 <= rounded_r < height and 0 <= rounded_c < width and safe_free_mask[rounded_r, rounded_c]:
        return (mean_r, mean_c)

    # Prefer a safe free cell belonging to the cluster itself.
    safe_flags = safe_free_mask[cluster_cells[:, 0], cluster_cells[:, 1]]
    if np.any(safe_flags):
        safe_cells = cluster_cells[safe_flags]
        d2 = (safe_cells[:, 0] - mean_r) ** 2 + (safe_cells[:, 1] - mean_c) ** 2
        best = safe_cells[int(np.argmin(d2))]
        return (float(best[0]), float(best[1]))

    # Otherwise search a small neighborhood around the centroid for a safe free cell.
    r_min = max(0, rounded_r - search_radius_cells)
    r_max = min(height, rounded_r + search_radius_cells + 1)
    c_min = max(0, rounded_c - search_radius_cells)
    c_max = min(width, rounded_c + search_radius_cells + 1)

    local_safe = np.argwhere(safe_free_mask[r_min:r_max, c_min:c_max])
    if local_safe.size > 0:
        local_safe[:, 0] += r_min
        local_safe[:, 1] += c_min
        d2 = (local_safe[:, 0] - mean_r) ** 2 + (local_safe[:, 1] - mean_c) ** 2
        best = local_safe[int(np.argmin(d2))]
        return (float(best[0]), float(best[1]))

    if allow_unsafe_fallback:
        free_flags = free_mask[cluster_cells[:, 0], cluster_cells[:, 1]]
        if np.any(free_flags):
            free_cells = cluster_cells[free_flags]
            d2 = (free_cells[:, 0] - mean_r) ** 2 + (free_cells[:, 1] - mean_c) ** 2
            best = free_cells[int(np.argmin(d2))]
            return (float(best[0]), float(best[1]))

    return None


def _is_blacklisted(
    xy: Tuple[float, float],
    blacklist: Sequence[Tuple[float, float]],
    blacklist_radius_m: float,
) -> bool:
    if not blacklist or blacklist_radius_m <= 0.0:
        return False
    r2 = blacklist_radius_m * blacklist_radius_m
    x, y = xy
    for bx, by in blacklist:
        if (x - bx) ** 2 + (y - by) ** 2 <= r2:
            return True
    return False


def find_nearest_frontier_cluster(
    grid: np.ndarray,
    resolution: float,
    origin_xy: Tuple[float, float],
    robot_xy: Tuple[float, float],
    origin_yaw: float = 0.0,
    min_cluster_size: int = 5,
    safety_radius_m: float = 0.25,
    occupied_threshold: int = 50,
    blacklist: Optional[Iterable[Tuple[float, float]]] = None,
    blacklist_radius_m: float = 0.5,
) -> FrontierResult:
    """
    Find unknown (-1) regions in the occupancy matrix, cluster adjacent free (0)
    cells, and select the nearest cluster's safe centroid to robot_xy.
    """
    if grid.ndim != 2 or grid.size == 0 or resolution <= 0.0:
        return FrontierResult(has_unknown=False, target=None, clusters=[])

    unknown = grid == -1
    if not np.any(unknown):
        return FrontierResult(has_unknown=False, target=None, clusters=[])

    free_mask = grid == 0
    if not np.any(free_mask):
        return FrontierResult(has_unknown=True, target=None, clusters=[])

    # Identify 0 cells that have at least one 4-connected -1 neighbor.
    unknown_adj = np.zeros_like(unknown, dtype=bool)
    unknown_adj[1:, :] |= unknown[:-1, :]
    unknown_adj[:-1, :] |= unknown[1:, :]
    unknown_adj[:, 1:] |= unknown[:, :-1]
    unknown_adj[:, :-1] |= unknown[:, 1:]
    frontier_mask = free_mask & unknown_adj

    if not np.any(frontier_mask):
        return FrontierResult(has_unknown=True, target=None, clusters=[])

    safety_cells = int(math.ceil(safety_radius_m / resolution)) if safety_radius_m > 0.0 else 0
    occupied_mask = grid > occupied_threshold
    unsafe_mask = _dilate_mask(occupied_mask, safety_cells)
    safe_free_mask = free_mask & (~unsafe_mask)

    raw_clusters = _extract_8_connected_clusters(frontier_mask)
    blacklist_seq = tuple(blacklist) if blacklist is not None else ()
    search_radius = max(safety_cells + 4, 6)
    allow_unsafe = safety_cells == 0

    valid_clusters: List[FrontierCluster] = []
    for cells in raw_clusters:
        if cells.shape[0] < min_cluster_size:
            continue

        safe_rc = _pick_safe_centroid_cell(
            cluster_cells=cells,
            safe_free_mask=safe_free_mask,
            free_mask=free_mask,
            search_radius_cells=search_radius,
            allow_unsafe_fallback=allow_unsafe,
        )
        if safe_rc is None:
            continue

        centroid_xy = cell_to_world(
            row=safe_rc[0],
            col=safe_rc[1],
            resolution=resolution,
            origin_xy=origin_xy,
            origin_yaw=origin_yaw,
        )
        if _is_blacklisted(centroid_xy, blacklist_seq, blacklist_radius_m):
            continue

        dist = math.hypot(centroid_xy[0] - robot_xy[0], centroid_xy[1] - robot_xy[1])
        valid_clusters.append(
            FrontierCluster(
                cells=cells,
                centroid_xy=centroid_xy,
                distance_to_robot=dist,
            )
        )

    if not valid_clusters:
        return FrontierResult(has_unknown=True, target=None, clusters=[])

    valid_clusters.sort(key=lambda c: (-c.size, c.distance_to_robot))
    return FrontierResult(
        has_unknown=True,
        target=valid_clusters[0],
        clusters=valid_clusters,
    )


def find_initial_free_space_goal(
    grid: np.ndarray,
    resolution: float,
    origin_xy: Tuple[float, float],
    robot_xy: Tuple[float, float],
    origin_yaw: float = 0.0,
    safety_radius_m: float = 0.25,
    occupied_threshold: int = 50,
) -> Optional[Tuple[float, float]]:
    """
    Find a safe free-space (0) goal in the largest connected safe free cluster
    for the initial move so SLAM can update the map before frontier scanning.
    """
    if grid.ndim != 2 or grid.size == 0 or resolution <= 0.0:
        return None

    free_mask = grid == 0
    if not np.any(free_mask):
        return None

    safety_cells = int(math.ceil(safety_radius_m / resolution)) if safety_radius_m > 0.0 else 0
    occupied_mask = grid > occupied_threshold
    unsafe_mask = _dilate_mask(occupied_mask, safety_cells)
    safe_free_mask = free_mask & (~unsafe_mask)

    if not np.any(safe_free_mask):
        return None

    clusters = _extract_8_connected_clusters(safe_free_mask)
    if not clusters:
        return None

    largest = max(clusters, key=lambda c: c.shape[0])
    search_radius = max(safety_cells + 4, 6)
    safe_rc = _pick_safe_centroid_cell(
        cluster_cells=largest,
        safe_free_mask=safe_free_mask,
        free_mask=free_mask,
        search_radius_cells=search_radius,
        allow_unsafe_fallback=(safety_cells == 0),
    )
    if safe_rc is None:
        return None

    return cell_to_world(
        row=safe_rc[0],
        col=safe_rc[1],
        resolution=resolution,
        origin_xy=origin_xy,
        origin_yaw=origin_yaw,
    )
