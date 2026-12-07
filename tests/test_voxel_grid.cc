#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <vamp/collision/environment.hh>
#include <vamp/collision/validity.hh>
#include <vamp/collision/voxel_grid.hh>

namespace
{
    using vamp::FloatVector;
    using vamp::collision::Environment;
    using vamp::collision::Point;
    using vamp::collision::VoxelGrid;

    auto brute_force_voxel_boxes(
        const std::vector<std::array<std::size_t, 3>> &occupied_cells,
        const Point &origin,
        const std::array<float, 3> &spacing,
        const Point &c,
        float r) -> bool
    {
        if (r < 0.F)
        {
            return false;
        }
        const float rsq = r * r;
        for (const auto &cell : occupied_cells)
        {
            float dsq = 0.F;
            for (std::size_t k = 0; k < 3; ++k)
            {
                const float lo = origin[k] + static_cast<float>(cell[k]) * spacing[k];
                const float hi = lo + spacing[k];
                const float clamped = c[k] < lo ? lo : (c[k] > hi ? hi : c[k]);
                const float d = c[k] - clamped;
                dsq += d * d;
            }
            if (dsq <= rsq)
            {
                return true;
            }
        }
        return false;
    }
}  // namespace

TEST_CASE(
    "VoxelGrid matches exact sphere-vs-voxel-AABB brute force across multi-word Z and coarse mipmap",
    "[collision][voxel_grid]")
{
    // Dimensions with nz = 140 (> 2 * 64 bits -> 3 uint64_t words per Z column!) and non-cubic spacing.
    const std::size_t nx = 24, ny = 20, nz = 140;
    const Point origin{-1.0F, -0.8F, -0.5F};
    const std::array<float, 3> spacing{0.08F, 0.09F, 0.03F};

    std::mt19937 rng(1337);
    std::vector<std::uint8_t> occ(nx * ny * nz, 0);
    std::vector<std::array<std::size_t, 3>> occupied_cells;

    // Populate ~300 sparse random voxels spanning all Z words (0..139).
    std::uniform_int_distribution<std::size_t> dx(0, nx - 1), dy(0, ny - 1), dz(0, nz - 1);
    for (int i = 0; i < 300; ++i)
    {
        const std::size_t ix = dx(rng), iy = dy(rng), iz = dz(rng);
        if (occ[(ix * ny + iy) * nz + iz] == 0)
        {
            occ[(ix * ny + iy) * nz + iz] = 1;
            occupied_cells.push_back({ix, iy, iz});
        }
    }

    const VoxelGrid vg(origin, spacing, {nx, ny, nz}, occ.data(), /*out_of_bounds_collides=*/false, 0.F);
    REQUIRE(vg.num_occupied() == occupied_cells.size());
    REQUIRE(vg.memory_used() > 0);
    for (const auto &cell : occupied_cells)
    {
        REQUIRE(vg.is_occupied(cell[0], cell[1], cell[2]));
    }

    // Fuzz scalar queries with radii from tiny (fine path) to large (coarse 4x4x4 mipmap path).
    std::uniform_real_distribution<float> px(-1.3F, 1.3F);
    std::uniform_real_distribution<float> py(-1.1F, 1.3F);
    std::uniform_real_distribution<float> pz(-0.8F, 4.0F);
    std::uniform_real_distribution<float> pr(0.01F, 0.55F);

    std::size_t hits = 0, misses = 0;
    for (int i = 0; i < 5000; ++i)
    {
        const Point c{px(rng), py(rng), pz(rng)};
        const float r = pr(rng);
        const bool expected = brute_force_voxel_boxes(occupied_cells, origin, spacing, c, r);
        const bool actual = vg.collides(c, r);
        if (actual != expected)
        {
            const float eps = 1e-4F * std::max(1.F, r);
            const bool lo =
                brute_force_voxel_boxes(occupied_cells, origin, spacing, c, std::max(0.F, r - eps));
            const bool hi = brute_force_voxel_boxes(occupied_cells, origin, spacing, c, r + eps);
            REQUIRE((actual == lo or actual == hi));
        }
        if (expected)
        {
            ++hits;
        }
        else
        {
            ++misses;
        }
    }
    REQUIRE(hits > 0);
    REQUIRE(misses > 0);

    // Fuzz SIMD batches.
    using FVec = FloatVector<>;
    constexpr std::size_t W = FVec::num_scalars;
    alignas(32) std::array<float, W> xs{}, ys{}, zs{}, rs{};
    for (int b = 0; b < 1000; ++b)
    {
        bool expected_any = false, lo_any = false, hi_any = false;
        for (std::size_t lane = 0; lane < W; ++lane)
        {
            xs[lane] = px(rng);
            ys[lane] = py(rng);
            zs[lane] = pz(rng);
            rs[lane] = pr(rng);
            const Point c{xs[lane], ys[lane], zs[lane]};
            const float eps = 1e-4F * std::max(1.F, rs[lane]);
            expected_any =
                expected_any or brute_force_voxel_boxes(occupied_cells, origin, spacing, c, rs[lane]);
            lo_any = lo_any or brute_force_voxel_boxes(
                                   occupied_cells, origin, spacing, c, std::max(0.F, rs[lane] - eps));
            hi_any = hi_any or brute_force_voxel_boxes(occupied_cells, origin, spacing, c, rs[lane] + eps);
        }
        const std::array<FVec, 3> centers = {FVec(xs.data()), FVec(ys.data()), FVec(zs.data())};
        const bool actual = vg.collides_simd(centers, FVec(rs.data()));
        if (actual != expected_any)
        {
            REQUIRE((actual == lo_any or actual == hi_any));
        }
    }
}

TEST_CASE("VoxelGrid out_of_bounds_collides and pointcloud construction", "[collision][voxel_grid]")
{
    // Empty occupancy grid covering [0, 1]^3 with out_of_bounds_collides = true.
    std::vector<std::uint8_t> empty_occ(10 * 10 * 10, 0);
    const VoxelGrid vg_oob(Point{0.F, 0.F, 0.F}, {0.1F, 0.1F, 0.1F}, {10, 10, 10}, empty_occ.data(), true);
    REQUIRE_FALSE(vg_oob.collides({0.5F, 0.5F, 0.5F}, 0.2F));
    REQUIRE(vg_oob.collides({0.1F, 0.5F, 0.5F}, 0.2F));  // sticks out below x=0
    REQUIRE(vg_oob.collides({1.5F, 0.5F, 0.5F}, 0.1F));  // completely outside

    // Point cloud voxelization + Environment integration.
    const std::vector<Point> pts = {{0.F, 0.F, 0.F}, {0.5F, 0.5F, 0.5F}, {1.0F, 0.F, 0.F}};
    auto vg_pc = VoxelGrid::from_pointcloud(pts, 0.05F);
    vg_pc.name = "vox_map";
    REQUIRE(vg_pc.num_occupied() == 3);
    REQUIRE(vg_pc.collides({0.5F, 0.5F, 0.5F}, 0.01F));
    REQUIRE_FALSE(vg_pc.collides({0.5F, 0.5F, 0.8F}, 0.1F));

    using FVec = FloatVector<>;
    Environment<float> env;
    env.voxel_grids.push_back(vg_pc);
    Environment<FVec> env_v(env);
    REQUIRE(
        vamp::sphere_environment_in_collision(
            env_v, FVec::fill(0.5F), FVec::fill(0.5F), FVec::fill(0.5F), FVec::fill(0.05F)));
    REQUIRE_FALSE(
        vamp::sphere_environment_in_collision(
            env_v, FVec::fill(0.5F), FVec::fill(0.5F), FVec::fill(0.9F), FVec::fill(0.05F)));

    auto hits = vamp::sphere_environment_get_collisions(
        env_v, FVec::fill(0.5F), FVec::fill(0.5F), FVec::fill(0.5F), FVec::fill(0.05F));
    REQUIRE(hits.size() == 1);
    REQUIRE(hits[0] == "vox_map");
}
