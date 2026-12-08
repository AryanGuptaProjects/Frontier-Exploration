import math
import time
import unittest

import numpy as np

from explorer.frontier_detector import cell_to_world, find_nearest_frontier_cluster


class TestFrontierDetector(unittest.TestCase):
    def test_no_unknown_cells_returns_none(self):
        grid = np.zeros((20, 20), dtype=np.int8)
        res = find_nearest_frontier_cluster(
            grid=grid,
            resolution=0.05,
            origin_xy=(0.0, 0.0),
            robot_xy=(0.5, 0.5),
        )
        self.assertFalse(res.has_unknown)
        self.assertIsNone(res.target)
        self.assertEqual(res.clusters, [])

    def test_selects_largest_cluster_first_and_ties_by_distance(self):
        # 30x30 grid: mostly free (0), with two separate unknown (-1) patches
        grid = np.zeros((30, 30), dtype=np.int8)
        # Near smaller unknown block: rows 2..5, cols 10..15
        grid[2:6, 10:16] = -1
        # Far larger unknown block: rows 20..27, cols 20..27
        grid[20:28, 20:28] = -1

        res = find_nearest_frontier_cluster(
            grid=grid,
            resolution=0.1,
            origin_xy=(0.0, 0.0),
            robot_xy=(0.5, 0.5),
            min_cluster_size=4,
            safety_radius_m=0.0,
        )
        self.assertTrue(res.has_unknown)
        self.assertIsNotNone(res.target)
        self.assertEqual(len(res.clusters), 2)

        # Target should be the larger far cluster, not the smaller near cluster (~1.3, ~0.4)
        gx, gy = res.target.centroid_xy
        self.assertEqual(res.target.size, max(c.size for c in res.clusters))
        self.assertGreater(gx, 1.8)
        self.assertGreater(gy, 1.8)

    def test_respects_origin_offset_and_rotation(self):
        wx, wy = cell_to_world(
            row=0.0,
            col=1.0,
            resolution=0.5,
            origin_xy=(10.0, 20.0),
            origin_yaw=math.pi / 2.0,
        )
        # local_x = 1.5 * 0.5 = 0.75, local_y = 0.5 * 0.5 = 0.25
        # rotated by +90 deg -> (-0.25, +0.75) + (10, 20)
        self.assertAlmostEqual(wx, 9.75, places=6)
        self.assertAlmostEqual(wy, 20.75, places=6)

    def test_snaps_centroid_to_safe_free_cell_away_from_obstacles(self):
        # 20x20 grid with unknown top half, free bottom half, and a wall near part of frontier
        grid = np.zeros((20, 20), dtype=np.int8)
        grid[0:8, :] = -1
        # Place obstacles right along cols 5..14 on row 8 (adjacent to frontier)
        grid[8, 5:15] = 100
        # Open doorway at cols 2..4? No, keep frontier continuous across cols 0..19 on row 8,
        # blocked in the middle by wall at row 8 cols 5..14 so geometric centroid (row=8, col=9.5)
        # lands inside the wall (100)!
        res = find_nearest_frontier_cluster(
            grid=grid,
            resolution=0.1,
            origin_xy=(0.0, 0.0),
            robot_xy=(1.0, 1.5),
            min_cluster_size=3,
            safety_radius_m=0.15,  # 2 cells clearance
        )
        self.assertTrue(res.has_unknown)
        self.assertIsNotNone(res.target)

        # Verify selected world coordinate maps back to a free (0) cell and not near obstacle 100
        gx, gy = res.target.centroid_xy
        col = int(round(gx / 0.1 - 0.5))
        row = int(round(gy / 0.1 - 0.5))
        self.assertEqual(grid[row, col], 0)
        # Must be at least 2 cells away from any 100 cell
        obs_r, obs_c = np.where(grid == 100)
        min_obs_dist = np.min(np.hypot(obs_r - row, obs_c - col))
        self.assertGreater(min_obs_dist, 1.5)

    def test_filters_small_noise_clusters(self):
        grid = np.zeros((20, 20), dtype=np.int8)
        grid[2, 2] = -1  # 4 frontier cells around a single -1 pixel
        grid[15:19, 15:19] = -1  # large unknown region (> 5 frontier cells)

        res = find_nearest_frontier_cluster(
            grid=grid,
            resolution=0.1,
            origin_xy=(0.0, 0.0),
            robot_xy=(0.2, 0.2),
            min_cluster_size=5,
            safety_radius_m=0.0,
        )
        self.assertIsNotNone(res.target)
        self.assertEqual(len(res.clusters), 1)
        self.assertGreater(res.target.centroid_xy[0], 1.0)
        self.assertGreater(res.target.centroid_xy[1], 1.0)

    def test_blacklist_skips_unreachable_cluster(self):
        grid = np.zeros((30, 30), dtype=np.int8)
        grid[2:6, 2:6] = -1
        grid[22:26, 22:26] = -1

        first = find_nearest_frontier_cluster(
            grid=grid,
            resolution=0.1,
            origin_xy=(0.0, 0.0),
            robot_xy=(0.1, 0.1),
            min_cluster_size=4,
            safety_radius_m=0.0,
        )
        self.assertIsNotNone(first.target)
        first_xy = first.target.centroid_xy

        second = find_nearest_frontier_cluster(
            grid=grid,
            resolution=0.1,
            origin_xy=(0.0, 0.0),
            robot_xy=(0.1, 0.1),
            min_cluster_size=4,
            safety_radius_m=0.0,
            blacklist=[first_xy],
            blacklist_radius_m=0.5,
        )
        self.assertIsNotNone(second.target)
        self.assertNotEqual(second.target.centroid_xy, first_xy)
        self.assertGreater(second.target.centroid_xy[0], 1.5)

    def test_large_grid_performance(self):
        grid = np.full((500, 500), -1, dtype=np.int8)
        grid[150:350, 150:350] = 0
        grid[200:250, 200] = 100

        t0 = time.perf_counter()
        res = find_nearest_frontier_cluster(
            grid=grid,
            resolution=0.05,
            origin_xy=(-12.5, -12.5),
            robot_xy=(0.0, 0.0),
            min_cluster_size=5,
            safety_radius_m=0.25,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(res.target)
        self.assertLess(elapsed_ms, 500.0)


if __name__ == '__main__':
    unittest.main()
