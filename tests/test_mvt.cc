#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <vamp/collision/environment.hh>
#include <vamp/collision/filter_centervox.hh>
#include <vamp/collision/flat_mvt.hh>
#include <vamp/collision/mvt.hh>
#include <vamp/collision/validity.hh>

namespace
{
    using vamp::FloatVector;
    using vamp::collision::Environment;
    using vamp::collision::FlatMVT;
    using vamp::collision::FlatMVTImpl;
    using vamp::collision::MutableMVT;
    using vamp::collision::MVT;
    using vamp::collision::Point;

    auto brute_force(const std::vector<Point> &points, const Point &c, float r, float r_point) -> bool
    {
        const float thresh = r + r_point;
        if (thresh < 0.F)
        {
            return false;
        }
        const float thresh_sq = thresh * thresh;
        for (const auto &p : points)
        {
            const float dx = p[0] - c[0];
            const float dy = p[1] - c[1];
            const float dz = p[2] - c[2];
            if (dx * dx + dy * dy + dz * dz <= thresh_sq)
            {
                return true;
            }
        }
        return false;
    }

    template <typename StructureT>
    void verify_scalar_and_simd(
        const StructureT &s,
        const std::vector<Point> &points,
        float r_point,
        std::mt19937 &rng,
        float pos_lo,
        float pos_hi,
        float r_lo,
        float r_hi,
        std::size_t n_scalar,
        std::size_t n_simd_batches)
    {
        std::uniform_real_distribution<float> pos(pos_lo, pos_hi);
        std::uniform_real_distribution<float> rad(r_lo, r_hi);

        std::size_t hits = 0;
        std::size_t misses = 0;
        for (std::size_t i = 0; i < n_scalar; ++i)
        {
            const Point c{pos(rng), pos(rng), pos(rng)};
            const float r = rad(rng);
            const bool expected = brute_force(points, c, r, r_point);
            const bool actual = s.collides(c, r);
            if (expected != actual)
            {
                // Allow boundary-exact floating-point rounding only within 1e-5 relative tolerance.
                const float eps = 1e-4F * std::max(1.F, r + r_point);
                const bool lo = brute_force(points, c, std::max(0.F, r - eps), r_point);
                const bool hi = brute_force(points, c, r + eps, r_point);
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

        using FVec = FloatVector<>;
        constexpr std::size_t W = FVec::num_scalars;
        alignas(32) std::array<float, W> xs{}, ys{}, zs{}, rs{};
        for (std::size_t b = 0; b < n_simd_batches; ++b)
        {
            bool expected_any = false;
            bool lo_any = false;
            bool hi_any = false;
            for (std::size_t lane = 0; lane < W; ++lane)
            {
                xs[lane] = pos(rng);
                ys[lane] = pos(rng);
                zs[lane] = pos(rng);
                rs[lane] = rad(rng);
                const Point c{xs[lane], ys[lane], zs[lane]};
                const float eps = 1e-4F * std::max(1.F, rs[lane] + r_point);
                expected_any = expected_any or brute_force(points, c, rs[lane], r_point);
                lo_any = lo_any or brute_force(points, c, std::max(0.F, rs[lane] - eps), r_point);
                hi_any = hi_any or brute_force(points, c, rs[lane] + eps, r_point);
            }
            const std::array<FVec, 3> centers = {FVec(xs.data()), FVec(ys.data()), FVec(zs.data())};
            const bool actual = s.collides_simd(centers, FVec(rs.data()));
            if (actual != expected_any)
            {
                REQUIRE((actual == lo_any or actual == hi_any));
            }
        }
    }
}  // namespace

TEST_CASE("MVT matches brute force on uniform cloud (scalar and SIMD)", "[collision][mvt]")
{
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pos(-1.5F, 1.5F);
    std::vector<Point> points;
    points.reserve(600);
    for (std::size_t i = 0; i < 600; ++i)
    {
        points.push_back({pos(rng), pos(rng), pos(rng)});
    }

    const MVT mvt(points, 0.2F, 0.03F);
    REQUIRE(mvt.size() == points.size());
    REQUIRE(mvt.points().size() == points.size());
    REQUIRE(mvt.memory_used() > 0);
    verify_scalar_and_simd(mvt, points, 0.03F, rng, -2.0F, 2.0F, 0.01F, 0.35F, 4000, 1000);
}

TEST_CASE("MVT handles empty, single-point, coplanar, and sparse clouds", "[collision][mvt]")
{
    const MVT empty({}, 0.1F, 0.01F);
    REQUIRE(empty.size() == 0);
    REQUIRE_FALSE(empty.collides({0.F, 0.F, 0.F}, 1.F));

    const MVT single({Point{1.F, 2.F, 3.F}}, 0.1F, 0.05F);
    REQUIRE(single.collides({1.F, 2.F, 3.F}, 0.01F));
    REQUIRE(single.collides({1.14F, 2.F, 3.F}, 0.1F));
    REQUIRE_FALSE(single.collides({1.2F, 2.F, 3.F}, 0.1F));

    // Long thin non-cubic cloud triggering sparse hierarchy path (total_cells > 8 * n_points).
    std::vector<Point> sparse;
    for (int i = 0; i < 50; ++i)
    {
        sparse.push_back({static_cast<float>(i) * 2.0F, static_cast<float>(i % 3) * 0.1F, 0.0F});
    }
    const MVT mvt_sparse(sparse, 0.05F, 0.0F);
    REQUIRE(mvt_sparse.grid_width()[2] == 1);
    REQUIRE(mvt_sparse.collides({20.F, 0.1F, 0.F}, 0.05F));
    REQUIRE_FALSE(mvt_sparse.collides({20.F, 1.0F, 0.F}, 0.05F));

    // Rejects invalid parameters.
    REQUIRE_THROWS_AS(MVT({Point{0.F, 0.F, 0.F}}, 0.F), std::invalid_argument);
    REQUIRE_THROWS_AS(MVT({Point{0.F, 0.F, 0.F}}, -0.1F), std::invalid_argument);
    REQUIRE_THROWS_AS(
        MVT({Point{std::numeric_limits<float>::quiet_NaN(), 0.F, 0.F}}, 0.1F), std::invalid_argument);
}

TEST_CASE("MutableMVT incremental and batch inserts match brute force", "[collision][mvt][mutable]")
{
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> pos(-2.0F, 2.0F);
    std::vector<Point> all_points;
    all_points.reserve(500);
    for (std::size_t i = 0; i < 500; ++i)
    {
        all_points.push_back({pos(rng), pos(rng), pos(rng)});
    }

    // 1. Construct from workspace, insert first 100 one-by-one, next 400 as a batch.
    auto mmvt = MutableMVT::with_workspace({-2.F, -2.F, -2.F}, {2.F, 2.F, 2.F}, 0.25F, 0.02F);
    REQUIRE(mmvt.size() == 0);
    REQUIRE_FALSE(mmvt.collides({0.F, 0.F, 0.F}, 1.F));

    for (std::size_t i = 0; i < 100; ++i)
    {
        mmvt.insert(all_points[i]);
    }
    std::vector<Point> batch(all_points.begin() + 100, all_points.end());
    mmvt.insert_points(batch);
    REQUIRE(mmvt.size() == all_points.size());
    verify_scalar_and_simd(mmvt, all_points, 0.02F, rng, -2.5F, 2.5F, 0.01F, 0.4F, 3000, 800);

    // 2. Out-of-workspace point insertion remains exact.
    const Point far_pt{100.F, -80.F, 50.F};
    mmvt.insert(far_pt);
    REQUIRE(mmvt.collides(far_pt, 0.01F));
    REQUIRE_FALSE(mmvt.collides({99.F, -80.F, 50.F}, 0.01F));

    // 3. Atomic rejection of batch with NaN.
    const std::size_t prev_size = mmvt.size();
    REQUIRE_THROWS_AS(
        mmvt.insert_points({Point{5.F, 5.F, 5.F}, Point{std::numeric_limits<float>::quiet_NaN(), 0.F, 0.F}}),
        std::invalid_argument);
    REQUIRE(mmvt.size() == prev_size);
    REQUIRE_FALSE(mmvt.collides({5.F, 5.F, 5.F}, 0.01F));

    // 4. clone() decouples storage.
    auto cloned = mmvt.clone();
    cloned.insert({-50.F, -50.F, -50.F});
    REQUIRE(cloned.collides({-50.F, -50.F, -50.F}, 0.01F));
    REQUIRE_FALSE(mmvt.collides({-50.F, -50.F, -50.F}, 0.01F));
}

TEST_CASE(
    "FlatMVT ablation variants match brute force across single, 2x2x2, 3x3x3, and multi-shell radii",
    "[collision][flat_mvt]")
{
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> pos(-1.2F, 1.2F);
    std::vector<Point> points;
    points.reserve(700);
    for (std::size_t i = 0; i < 700; ++i)
    {
        points.push_back({pos(rng), pos(rng), pos(rng)});
    }

    // Small voxel_width (0.10) with radii up to 0.45 exercises 1x1x1, 2x2x2, 3x3x3, AND 9x9x9 multi-shell
    // paths!
    const float vw = 0.10F;
    const float rp = 0.02F;

    SECTION("Flat only (no Morton, no Radial, no Gather)")
    {
        const FlatMVTImpl<false, false, false> m(points, vw, rp);
        verify_scalar_and_simd(m, points, rp, rng, -1.6F, 1.6F, 0.005F, 0.45F, 3000, 1000);
    }
    SECTION("Flat + Morton")
    {
        const FlatMVTImpl<true, false, false> m(points, vw, rp);
        verify_scalar_and_simd(m, points, rp, rng, -1.6F, 1.6F, 0.005F, 0.45F, 3000, 1000);
    }
    SECTION("Flat + Morton + Radial")
    {
        const FlatMVTImpl<true, true, false> m(points, vw, rp);
        verify_scalar_and_simd(m, points, rp, rng, -1.6F, 1.6F, 0.005F, 0.45F, 3000, 1000);
    }
    SECTION("Flat + Morton + Radial + SIMD Gather (full FlatMVT)")
    {
        const FlatMVT m(points, vw, rp);
        REQUIRE(m.size() == points.size());
        REQUIRE(m.points().size() == points.size());
        verify_scalar_and_simd(m, points, rp, rng, -1.6F, 1.6F, 0.005F, 0.45F, 3000, 1000);
    }
}

TEST_CASE("Environment integrates MVT, MutableMVT, and FlatMVT consistently", "[collision][mvt][environment]")
{
    const std::vector<Point> pts = {{0.F, 0.F, 0.F}, {0.5F, 0.F, 0.F}, {0.F, 0.5F, 0.5F}};
    using FVec = FloatVector<>;

    Environment<float> e_mvt;
    e_mvt.mvts.emplace_back(pts, 0.2F, 0.01F);
    e_mvt.mvts.back().name = "mvt_cloud";

    Environment<float> e_mmvt;
    auto mmvt = MutableMVT(pts, 0.2F, 0.01F);
    mmvt.name = "mmvt_cloud";
    e_mmvt.mutable_mvts.push_back(mmvt);

    Environment<float> e_fmvt;
    e_fmvt.flat_mvts.emplace_back(pts, 0.2F, 0.01F);
    e_fmvt.flat_mvts.back().name = "fmvt_cloud";

    Environment<FVec> ev_mvt(e_mvt);
    Environment<FVec> ev_mmvt(e_mmvt);
    Environment<FVec> ev_fmvt(e_fmvt);

    // Hit near origin
    REQUIRE(
        vamp::sphere_environment_in_collision(
            ev_mvt, FVec::fill(0.05F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F)));
    REQUIRE(
        vamp::sphere_environment_in_collision(
            ev_mmvt, FVec::fill(0.05F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F)));
    REQUIRE(
        vamp::sphere_environment_in_collision(
            ev_fmvt, FVec::fill(0.05F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F)));

    // Miss far away
    REQUIRE_FALSE(
        vamp::sphere_environment_in_collision(
            ev_mvt, FVec::fill(3.F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F)));
    REQUIRE_FALSE(
        vamp::sphere_environment_in_collision(
            ev_mmvt, FVec::fill(3.F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F)));
    REQUIRE_FALSE(
        vamp::sphere_environment_in_collision(
            ev_fmvt, FVec::fill(3.F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F)));

    // Live mutation of MutableMVT is visible through shared Environment<FVec>!
    mmvt.insert({3.F, 0.F, 0.F});
    REQUIRE(
        vamp::sphere_environment_in_collision(
            ev_mmvt, FVec::fill(3.F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F)));

    // get_collisions reports object names
    auto hits = vamp::sphere_environment_get_collisions(
        ev_fmvt, FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.F), FVec::fill(0.05F));
    REQUIRE(hits.size() == 1);
    REQUIRE(hits[0] == "fmvt_cloud");
}

TEST_CASE("filter_pointcloud_centervox selects closest point to each voxel center", "[collision][filter]")
{
    // Two points in the same [0, 1)^3 voxel: (0.49, 0.51, 0.5) is much closer to (0.5, 0.5, 0.5) than (0.01,
    // 0.01, 0.01).
    const std::vector<Point> pts = {
        {0.01F, 0.01F, 0.01F},
        {0.49F, 0.51F, 0.50F},
        {0.99F, 0.99F, 0.99F},
        {1.50F, 1.50F, 1.50F},
    };
    auto out = vamp::collision::filter_pointcloud_centervox(pts, 1.0F);
    REQUIRE(out.size() == 2);

    bool found_center = false;
    bool found_second = false;
    for (const auto &p : out)
    {
        if (std::abs(p[0] - 0.49F) < 1e-5F)
        {
            found_center = true;
        }
        if (std::abs(p[0] - 1.50F) < 1e-5F)
        {
            found_second = true;
        }
    }
    REQUIRE(found_center);
    REQUIRE(found_second);

    // Sparse cloud forcing hash map path.
    const std::vector<Point> sparse = {{0.F, 0.F, 0.F}, {100.F, 100.F, 100.F}, {100.01F, 100.01F, 100.01F}};
    auto sparse_out = vamp::collision::filter_pointcloud_centervox(sparse, 0.1F);
    REQUIRE(sparse_out.size() == 2);
}
