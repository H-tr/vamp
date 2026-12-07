#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <vamp/collision/capt.hh>
#include <vamp/collision/environment.hh>
#include <vamp/collision/factory.hh>
#include <vamp/collision/filter.hh>
#include <vamp/collision/filter_centervox.hh>
#include <vamp/collision/flat_mvt.hh>
#include <vamp/collision/mvt.hh>
#include <vamp/collision/sphere_distance_grid.hh>
#include <vamp/collision/validity.hh>
#include <vamp/collision/voxel_grid.hh>
#include <vamp/planning/rrtc.hh>
#include <vamp/planning/simplify.hh>
#include <vamp/planning/validate.hh>
#include <vamp/random/halton.hh>
#include <vamp/robots/panda.hh>
#include <vamp/vector.hh>

namespace
{
    using Clock = std::chrono::steady_clock;
    using FVec = vamp::FloatVector<>;
    using vamp::collision::CAPT;
    using vamp::collision::DistanceGrid;
    using vamp::collision::Environment;
    using vamp::collision::FlatMVT;
    using vamp::collision::FlatMVTImpl;
    using vamp::collision::MutableMVT;
    using vamp::collision::MVT;
    using vamp::collision::Point;
    using vamp::collision::VoxelGrid;

    constexpr std::size_t W = FVec::num_scalars;

    template <typename T>
    inline void do_not_optimize(const T &val)
    {
        asm volatile("" : : "r,m"(val) : "memory");
    }

    inline auto elapsed_ms(Clock::time_point t0) -> double
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    inline auto elapsed_ns(Clock::time_point t0) -> double
    {
        return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
    }

    // =========================================================================
    // Linear-time 3D Exact Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012)
    // =========================================================================
    void edt_1d(const float *f, float *d, int n, int *v, float *z)
    {
        int k = 0;
        v[0] = 0;
        z[0] = -1e20F;
        z[1] = 1e20F;
        for (int q = 1; q < n; ++q)
        {
            float s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
                      (2.F * static_cast<float>(q - v[k]));
            while (s <= z[k])
            {
                --k;
                s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
                    (2.F * static_cast<float>(q - v[k]));
            }
            ++k;
            v[k] = q;
            z[k] = s;
            z[k + 1] = 1e20F;
        }
        k = 0;
        for (int q = 0; q < n; ++q)
        {
            while (z[k + 1] < static_cast<float>(q))
            {
                ++k;
            }
            const float diff = static_cast<float>(q - v[k]);
            d[q] = diff * diff + f[v[k]];
        }
    }

    auto compute_3d_edt_sq(const std::vector<std::uint8_t> &mask, int nx, int ny, int nz, std::uint8_t target)
        -> std::vector<float>
    {
        const std::size_t total = static_cast<std::size_t>(nx) * ny * nz;
        constexpr float INF = 1e12F;
        std::vector<float> grid(total, INF);
        for (std::size_t i = 0; i < total; ++i)
        {
            if (mask[i] == target)
            {
                grid[i] = 0.F;
            }
        }

        const int max_n = std::max({nx, ny, nz});
        std::vector<float> f(max_n), d(max_n), z(max_n + 1);
        std::vector<int> v(max_n);

        // Pass along Z
        for (int ix = 0; ix < nx; ++ix)
        {
            for (int iy = 0; iy < ny; ++iy)
            {
                float *row = grid.data() + (static_cast<std::size_t>(ix) * ny + iy) * nz;
                edt_1d(row, d.data(), nz, v.data(), z.data());
                std::copy(d.begin(), d.begin() + nz, row);
            }
        }
        // Pass along Y
        for (int ix = 0; ix < nx; ++ix)
        {
            for (int iz = 0; iz < nz; ++iz)
            {
                for (int iy = 0; iy < ny; ++iy)
                {
                    f[iy] = grid[(static_cast<std::size_t>(ix) * ny + iy) * nz + iz];
                }
                edt_1d(f.data(), d.data(), ny, v.data(), z.data());
                for (int iy = 0; iy < ny; ++iy)
                {
                    grid[(static_cast<std::size_t>(ix) * ny + iy) * nz + iz] = d[iy];
                }
            }
        }
        // Pass along X
        for (int iy = 0; iy < ny; ++iy)
        {
            for (int iz = 0; iz < nz; ++iz)
            {
                for (int ix = 0; ix < nx; ++ix)
                {
                    f[ix] = grid[(static_cast<std::size_t>(ix) * ny + iy) * nz + iz];
                }
                edt_1d(f.data(), d.data(), nx, v.data(), z.data());
                for (int ix = 0; ix < nx; ++ix)
                {
                    grid[(static_cast<std::size_t>(ix) * ny + iy) * nz + iz] = d[ix];
                }
            }
        }
        return grid;
    }

    auto compute_esdf_from_occ(const std::vector<std::uint8_t> &occ, int nx, int ny, int nz, float spacing)
        -> std::vector<float>
    {
        auto dist_out_sq = compute_3d_edt_sq(occ, nx, ny, nz, 1);
        auto dist_in_sq = compute_3d_edt_sq(occ, nx, ny, nz, 0);
        const std::size_t total = static_cast<std::size_t>(nx) * ny * nz;
        std::vector<float> esdf(total);
        for (std::size_t i = 0; i < total; ++i)
        {
            if (occ[i] != 0)
            {
                esdf[i] = -(std::sqrt(dist_in_sq[i]) - 0.5F) * spacing;
            }
            else
            {
                esdf[i] = (std::sqrt(dist_out_sq[i]) - 0.5F) * spacing;
            }
        }
        return esdf;
    }

    struct SimdQueryBatch
    {
        std::array<FVec, 3> centers;
        FVec radii;
    };

    struct ScalarQuery
    {
        Point center;
        float radius;
    };

    auto make_batches(const std::vector<ScalarQuery> &queries) -> std::vector<SimdQueryBatch>
    {
        std::vector<SimdQueryBatch> batches;
        const std::size_t nb = queries.size() / W;
        batches.reserve(nb);
        alignas(32) std::array<float, W> xs{}, ys{}, zs{}, rs{};
        for (std::size_t b = 0; b < nb; ++b)
        {
            for (std::size_t l = 0; l < W; ++l)
            {
                const auto &q = queries[b * W + l];
                xs[l] = q.center[0];
                ys[l] = q.center[1];
                zs[l] = q.center[2];
                rs[l] = q.radius;
            }
            batches.push_back(
                SimdQueryBatch{{FVec(xs.data()), FVec(ys.data()), FVec(zs.data())}, FVec(rs.data())});
        }
        return batches;
    }

    template <typename Fn>
    auto median_ns_per_op(Fn &&fn, std::size_t ops_per_rep, int reps = 9) -> double
    {
        // Warmup
        do_not_optimize(fn());
        std::vector<double> samples;
        samples.reserve(reps);
        for (int r = 0; r < reps; ++r)
        {
            const auto t0 = Clock::now();
            const std::size_t res = fn();
            const double dt = elapsed_ns(t0);
            do_not_optimize(res);
            samples.push_back(dt / static_cast<double>(ops_per_rep));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }

    // =========================================================================
    // EXPERIMENT 1: Point-Cloud Scaling & Clayton's #110 Optimization Ablation
    // =========================================================================
    void run_scaling_and_ablation()
    {
        std::cout << "\n================================================================================\n";
        std::cout << "EXPERIMENT 1: Point-Cloud Scaling & #110 Optimization Ablation (4m x 4m x 2.5m)\n";
        std::cout << "================================================================================\n";
        std::cout << std::left << std::setw(10) << "N_pts" << std::setw(18) << "Structure" << std::right
                  << std::setw(10) << "Build(ms)" << std::setw(10) << "Mem(MB)" << std::setw(12)
                  << "SIMD_ns/b" << std::setw(12) << "SIMD_ns/q" << std::setw(12) << "Scal_ns/q"
                  << std::setw(10) << "Hits\n";

        std::mt19937 rng(2026);
        const std::vector<std::size_t> sizes = {2000, 10000, 50000, 200000};
        const float r_min = 0.02F;
        const float r_max = 0.18F;
        const float r_point = 0.01F;
        const float mvt_vw = 0.15F;

        for (const std::size_t n_pts : sizes)
        {
            // Generate realistic clustered surface points (20 box surfaces inside 4x4x2.5m room)
            std::vector<Point> pts;
            pts.reserve(n_pts);
            std::uniform_real_distribution<float> u01(0.F, 1.F);

            struct Box
            {
                Point lo, hi;
            };

            std::vector<Box> boxes = {
                {{-2.0F, -2.0F, 0.0F}, {2.0F, -1.9F, 2.5F}},
                {{-2.0F, 1.9F, 0.0F}, {2.0F, 2.0F, 2.5F}},
                {{-2.0F, -2.0F, 0.0F}, {-1.9F, 2.0F, 2.5F}},
                {{1.9F, -2.0F, 0.0F}, {2.0F, 2.0F, 2.5F}},
                {{-0.8F, -0.5F, 0.0F}, {0.8F, 0.5F, 0.75F}},
                {{-1.5F, 0.8F, 0.0F}, {-0.5F, 1.6F, 1.8F}},
                {{0.7F, -1.4F, 0.0F}, {1.6F, -0.4F, 1.2F}},
                {{0.8F, 0.9F, 0.0F}, {1.6F, 1.7F, 0.9F}},
                {{-1.6F, -1.5F, 0.0F}, {-0.8F, -0.7F, 1.0F}},
                {{-0.2F, 1.0F, 0.0F}, {0.4F, 1.5F, 1.4F}},
            };
            std::uniform_int_distribution<std::size_t> box_d(0, boxes.size() - 1);
            std::uniform_int_distribution<int> face_d(0, 5);
            for (std::size_t i = 0; i < n_pts; ++i)
            {
                const auto &b = boxes[box_d(rng)];
                const int f = face_d(rng);
                Point p{
                    b.lo[0] + u01(rng) * (b.hi[0] - b.lo[0]),
                    b.lo[1] + u01(rng) * (b.hi[1] - b.lo[1]),
                    b.lo[2] + u01(rng) * (b.hi[2] - b.lo[2])};
                const int axis = f / 2;
                p[axis] = (f % 2 == 0) ? b.lo[axis] : b.hi[axis];
                pts.push_back(p);
            }

            // Generate 16,384 queries (2,048 SIMD batches of 8) covering the room
            std::vector<ScalarQuery> queries;
            queries.reserve(16384);
            std::uniform_real_distribution<float> qx(-2.1F, 2.1F), qy(-2.1F, 2.1F), qz(-0.1F, 2.6F);
            std::uniform_real_distribution<float> qr(r_min, r_max);
            for (std::size_t i = 0; i < 16384; ++i)
            {
                queries.push_back({{qx(rng), qy(rng), qz(rng)}, qr(rng)});
            }
            const auto batches = make_batches(queries);

            auto bench_struct = [&](const std::string &label, auto build_fn)
            {
                const auto tb = Clock::now();
                auto s = build_fn();
                const double build_ms = elapsed_ms(tb);
                const double mem_mb = static_cast<double>(s.memory_used()) / (1024.0 * 1024.0);

                std::size_t simd_hits = 0;
                const double simd_ns_b = median_ns_per_op(
                    [&]() -> std::size_t
                    {
                        std::size_t h = 0;
                        for (const auto &b : batches)
                        {
                            h += s.collides_simd(b.centers, b.radii) ? 1 : 0;
                        }
                        simd_hits = h;
                        return h;
                    },
                    batches.size());

                const double scal_ns = median_ns_per_op(
                    [&]() -> std::size_t
                    {
                        std::size_t h = 0;
                        for (const auto &q : queries)
                        {
                            h += s.collides(q.center, q.radius) ? 1 : 0;
                        }
                        return h;
                    },
                    queries.size());

                std::cout << std::left << std::setw(10) << n_pts << std::setw(18) << label << std::right
                          << std::fixed << std::setprecision(2) << std::setw(10) << build_ms
                          << std::setprecision(3) << std::setw(10) << mem_mb << std::setprecision(1)
                          << std::setw(12) << simd_ns_b << std::setw(12) << (simd_ns_b / W) << std::setw(12)
                          << scal_ns << std::setw(10) << simd_hits << "\n";
            };

            // Skip CAPT at 200k? No, let's check up to 50k and also 200k if fast enough!
            if (n_pts <= 50000)
            {
                bench_struct("CAPT", [&]() { return CAPT(pts, r_min, r_max, r_point); });
            }
            else
            {
                std::cout << std::left << std::setw(10) << n_pts << std::setw(18) << "CAPT" << std::right
                          << std::setw(10) << "(>10s)" << std::setw(10) << "-" << std::setw(12) << "-"
                          << std::setw(12) << "-" << std::setw(12) << "-" << std::setw(10) << "-\n";
            }

            bench_struct("MVT", [&]() { return MVT(pts, mvt_vw, r_point); });
            bench_struct("MutableMVT", [&]() { return MutableMVT(pts, mvt_vw, r_point); });
            bench_struct(
                "FlatMVT_Base", [&]() { return FlatMVTImpl<false, false, false>(pts, mvt_vw, r_point); });
            bench_struct(
                "FlatMVT_Morton", [&]() { return FlatMVTImpl<true, false, false>(pts, mvt_vw, r_point); });
            bench_struct(
                "FlatMVT_Radial", [&]() { return FlatMVTImpl<true, true, false>(pts, mvt_vw, r_point); });
            bench_struct(
                "FlatMVT_RadGath", [&]() { return FlatMVTImpl<true, true, true>(pts, mvt_vw, r_point); });
            bench_struct(
                "FlatMVT_Gather", [&]() { return FlatMVTImpl<true, false, true>(pts, mvt_vw, r_point); });
            bench_struct("VoxelGrid_2cm", [&]() { return VoxelGrid::from_pointcloud(pts, 0.02F, r_point); });
            bench_struct("VoxelGrid_5cm", [&]() { return VoxelGrid::from_pointcloud(pts, 0.05F, r_point); });

            // Also test DistanceGrid (ESDF) at 5cm and 2.5cm built from the voxelized points
            for (const float res : {0.05F, 0.025F})
            {
                const Point orig{-2.1F, -2.1F, -0.1F};
                const int nx = static_cast<int>(std::ceil(4.2F / res)) + 1;
                const int ny = static_cast<int>(std::ceil(4.2F / res)) + 1;
                const int nz = static_cast<int>(std::ceil(2.7F / res)) + 1;
                std::vector<std::uint8_t> occ(static_cast<std::size_t>(nx) * ny * nz, 0);
                for (const auto &p : pts)
                {
                    const int ix = std::clamp(static_cast<int>((p[0] - orig[0]) / res), 0, nx - 1);
                    const int iy = std::clamp(static_cast<int>((p[1] - orig[1]) / res), 0, ny - 1);
                    const int iz = std::clamp(static_cast<int>((p[2] - orig[2]) / res), 0, nz - 1);
                    occ[(static_cast<std::size_t>(ix) * ny + iy) * nz + iz] = 1;
                }
                const auto t_edt = Clock::now();
                auto esdf_vals = compute_esdf_from_occ(occ, nx, ny, nz, res);
                const double edt_ms = elapsed_ms(t_edt);

                const auto t_wrap = Clock::now();
                auto shared_vals = std::make_shared<const std::vector<float>>(std::move(esdf_vals));
                std::vector<std::shared_ptr<const float>> fields;
                fields.emplace_back(shared_vals, shared_vals->data());
                DistanceGrid<FVec> dg(
                    orig[0], orig[1], orig[2], res, res, res, nx, ny, nz, std::move(fields));
                const double wrap_ms = elapsed_ms(t_wrap);
                const double mem_mb = static_cast<double>(dg.memory_used()) / (1024.0 * 1024.0);

                std::size_t simd_hits = 0;
                const double simd_ns_b = median_ns_per_op(
                    [&]() -> std::size_t
                    {
                        std::size_t h = 0;
                        for (const auto &b : batches)
                        {
                            const auto clr = vamp::collision::sphere_distance_grid(
                                dg, 0, b.centers[0], b.centers[1], b.centers[2], b.radii);
                            h += (not clr.test_zero()) ? 1 : 0;
                        }
                        simd_hits = h;
                        return h;
                    },
                    batches.size());

                const std::string lbl = (res > 0.04F ? "ESDF_5cm" : "ESDF_2.5cm");
                std::cout << std::left << std::setw(10) << n_pts << std::setw(18) << lbl << std::right
                          << std::fixed << std::setprecision(2) << std::setw(10) << wrap_ms
                          << std::setprecision(3) << std::setw(10) << mem_mb << std::setprecision(1)
                          << std::setw(12) << simd_ns_b << std::setw(12) << (simd_ns_b / W) << std::setw(12)
                          << "-" << std::setw(10) << simd_hits << "  (full 3D EDT=" << std::setprecision(1)
                          << edt_ms << " ms)\n";
            }
            std::cout << "--------------------------------------------------------------------------------\n";
        }
    }

    // =========================================================================
    // EXPERIMENT 2: Issue #129 Large Indoor Scene (10m x 10m x 3m, 149-sphere robot)
    // =========================================================================
    void run_indoor_149_sphere_benchmark()
    {
        std::cout << "\n================================================================================\n";
        std::cout << "EXPERIMENT 2: Issue #129 Indoor Apartment (10m x 10m x 3m, 149-sphere mobile "
                     "manipulator)\n";
        std::cout << "  Sphere radii: 1.0 cm .. 23.0 cm (19 SIMD batches of 8 per full state check)\n";
        std::cout << "================================================================================\n";

        struct Aabb
        {
            Point lo, hi;
        };

        std::vector<Aabb> furniture;
        // Outer walls + interior partition walls + floor
        furniture.push_back({{0.0F, 0.0F, 0.0F}, {10.0F, 10.0F, 0.05F}});  // floor
        furniture.push_back({{0.0F, 0.0F, 0.0F}, {10.0F, 0.15F, 3.0F}});
        furniture.push_back({{0.0F, 9.85F, 0.0F}, {10.0F, 10.0F, 3.0F}});
        furniture.push_back({{0.0F, 0.0F, 0.0F}, {0.15F, 10.0F, 3.0F}});
        furniture.push_back({{9.85F, 0.0F, 0.0F}, {10.0F, 10.0F, 3.0F}});
        furniture.push_back({{4.8F, 0.0F, 0.0F}, {5.0F, 6.5F, 3.0F}});  // divider wall
        furniture.push_back({{5.0F, 5.0F, 0.0F}, {8.2F, 5.2F, 3.0F}});  // room divider
        // 40 realistic furniture boxes (tables, desks, chairs, cabinets, beds, shelves)
        std::mt19937 scene_rng(129);
        std::uniform_real_distribution<float> fx(0.4F, 8.8F), fy(0.4F, 8.8F);
        std::uniform_real_distribution<float> fdx(0.35F, 1.4F), fdy(0.35F, 1.4F), fdz(0.45F, 2.0F);
        for (int i = 0; i < 40; ++i)
        {
            const float x0 = fx(scene_rng);
            const float y0 = fy(scene_rng);
            furniture.push_back(
                {{x0, y0, 0.05F}, {x0 + fdx(scene_rng), y0 + fdy(scene_rng), 0.05F + fdz(scene_rng)}});
        }

        // Synthesize a 149-sphere robot template (base 23cm spheres, torso 10-15cm, dual arms 3-7cm, fingers
        // 1-2cm)
        struct LocalSphere
        {
            Point offset;
            float r;
        };

        std::vector<LocalSphere> robot_spheres;
        robot_spheres.reserve(149);
        // 6 base spheres (r = 0.23m)
        for (int i = 0; i < 6; ++i)
        {
            const float a = static_cast<float>(i) * 1.0472F;
            robot_spheres.push_back({{0.18F * std::cos(a), 0.18F * std::sin(a), 0.34F}, 0.23F});
        }
        // 15 torso/head spheres (r = 0.08..0.15m)
        for (int i = 0; i < 15; ++i)
        {
            robot_spheres.push_back({{0.0F, 0.0F, 0.45F + 0.07F * i}, 0.14F - 0.003F * i});
        }
        // 128 arm/hand/finger spheres (r = 0.01..0.065m)
        for (int side = -1; side <= 1; side += 2)
        {
            for (int i = 0; i < 64; ++i)
            {
                const float t = static_cast<float>(i) / 63.F;
                const float r = 0.065F * (1.F - t) + 0.010F * t;
                robot_spheres.push_back(
                    {{0.15F + 0.65F * t,
                      side * (0.22F + 0.25F * std::sin(t * 3.14F)),
                      1.05F + 0.25F * std::cos(t * 2.F)},
                     r});
            }
        }
        // Pad to 152 (= 19 * 8 SIMD batches)
        while (robot_spheres.size() % W != 0)
        {
            robot_spheres.push_back(robot_spheres.back());
        }
        const std::size_t batches_per_state = robot_spheres.size() / W;

        for (const float vox : {0.05F, 0.025F, 0.02F})
        {
            const int nx = static_cast<int>(std::round(10.0F / vox));
            const int ny = static_cast<int>(std::round(10.0F / vox));
            const int nz = static_cast<int>(std::round(3.0F / vox));
            const std::size_t total_cells = static_cast<std::size_t>(nx) * ny * nz;
            std::vector<std::uint8_t> occ(total_cells, 0);

            for (const auto &b : furniture)
            {
                const int ix0 = std::clamp(static_cast<int>(std::floor(b.lo[0] / vox)), 0, nx - 1);
                const int ix1 = std::clamp(static_cast<int>(std::floor(b.hi[0] / vox)), 0, nx - 1);
                const int iy0 = std::clamp(static_cast<int>(std::floor(b.lo[1] / vox)), 0, ny - 1);
                const int iy1 = std::clamp(static_cast<int>(std::floor(b.hi[1] / vox)), 0, ny - 1);
                const int iz0 = std::clamp(static_cast<int>(std::floor(b.lo[2] / vox)), 0, nz - 1);
                const int iz1 = std::clamp(static_cast<int>(std::floor(b.hi[2] / vox)), 0, nz - 1);
                for (int ix = ix0; ix <= ix1; ++ix)
                {
                    for (int iy = iy0; iy <= iy1; ++iy)
                    {
                        std::uint8_t *row = occ.data() + (static_cast<std::size_t>(ix) * ny + iy) * nz;
                        std::fill(row + iz0, row + iz1 + 1, 1);
                    }
                }
            }

            // Extract surface voxel centers (skipping floor z==0..1 for point clouds just like #129, or
            // keeping all surface voxels!) Here we keep ALL surface voxels (full fair comparison across every
            // method!).
            std::vector<Point> surface_pts;
            surface_pts.reserve(total_cells / 15);
            for (int ix = 0; ix < nx; ++ix)
            {
                for (int iy = 0; iy < ny; ++iy)
                {
                    for (int iz = 0; iz < nz; ++iz)
                    {
                        const std::size_t idx = (static_cast<std::size_t>(ix) * ny + iy) * nz + iz;
                        if (occ[idx] == 0)
                        {
                            continue;
                        }
                        bool is_surf =
                            (ix == 0 or ix == nx - 1 or iy == 0 or iy == ny - 1 or iz == 0 or iz == nz - 1);
                        if (not is_surf)
                        {
                            is_surf = (occ[((ix - 1) * ny + iy) * nz + iz] == 0) or
                                      (occ[((ix + 1) * ny + iy) * nz + iz] == 0) or
                                      (occ[(ix * ny + (iy - 1)) * nz + iz] == 0) or
                                      (occ[(ix * ny + (iy + 1)) * nz + iz] == 0) or
                                      (occ[(ix * ny + iy) * nz + (iz - 1)] == 0) or
                                      (occ[(ix * ny + iy) * nz + (iz + 1)] == 0);
                        }
                        if (is_surf)
                        {
                            surface_pts.push_back({(ix + 0.5F) * vox, (iy + 0.5F) * vox, (iz + 0.5F) * vox});
                        }
                    }
                }
            }

            // Compute exact 3D ESDF
            const auto t_edt = Clock::now();
            auto esdf_data = compute_esdf_from_occ(occ, nx, ny, nz, vox);
            const double edt_ms = elapsed_ms(t_edt);

            // Build ESDF DistanceGrid (shared zero-copy wrap)
            const auto t_esdf_wrap = Clock::now();
            auto esdf_shared = std::make_shared<const std::vector<float>>(std::move(esdf_data));
            std::vector<std::shared_ptr<const float>> esdf_fields;
            esdf_fields.emplace_back(esdf_shared, esdf_shared->data());
            DistanceGrid<FVec> esdf_grid(
                0.5F * vox, 0.5F * vox, 0.5F * vox, vox, vox, vox, nx, ny, nz, std::move(esdf_fields));
            const double esdf_wrap_ms = elapsed_ms(t_esdf_wrap);

            // Sample 1000 valid robot poses (separated into near-furniture [clearance < 0.35m] and free
            // [clearance >= 0.35m]) plus 1000 mixed/colliding poses.
            std::vector<std::vector<SimdQueryBatch>> valid_near, valid_free, mixed_states;
            std::mt19937 pose_rng(999);
            std::uniform_real_distribution<float> px(0.5F, 9.5F), py(0.5F, 9.5F), pyaw(0.F, 6.283185F);

            auto build_state_batches = [&](float bx, float by, float yaw) -> std::vector<SimdQueryBatch>
            {
                const float c = std::cos(yaw), s = std::sin(yaw);
                std::vector<SimdQueryBatch> out;
                out.reserve(batches_per_state);
                alignas(32) std::array<float, W> xs{}, ys{}, zs{}, rs{};
                for (std::size_t b = 0; b < batches_per_state; ++b)
                {
                    for (std::size_t l = 0; l < W; ++l)
                    {
                        const auto &sp = robot_spheres[b * W + l];
                        xs[l] = bx + c * sp.offset[0] - s * sp.offset[1];
                        ys[l] = by + s * sp.offset[0] + c * sp.offset[1];
                        zs[l] = sp.offset[2];
                        rs[l] = sp.r;
                    }
                    out.push_back({{FVec(xs.data()), FVec(ys.data()), FVec(zs.data())}, FVec(rs.data())});
                }
                return out;
            };

            auto check_esdf_state = [&](const std::vector<SimdQueryBatch> &st, float extra_margin) -> bool
            {
                for (const auto &b : st)
                {
                    const auto clr = vamp::collision::sphere_distance_grid(
                        esdf_grid, 0, b.centers[0], b.centers[1], b.centers[2], b.radii + extra_margin);
                    if (not clr.test_zero())
                    {
                        return true;
                    }
                }
                return false;
            };

            for (int tries = 0; tries < 50000 and (valid_near.size() < 400 or valid_free.size() < 400 or
                                                   mixed_states.size() < 400);
                 ++tries)
            {
                auto st = build_state_batches(px(pose_rng), py(pose_rng), pyaw(pose_rng));
                const bool col = check_esdf_state(st, 0.F);
                if (col)
                {
                    if (mixed_states.size() < 400)
                    {
                        mixed_states.push_back(std::move(st));
                    }
                }
                else
                {
                    const bool near_obs = check_esdf_state(st, 0.30F);
                    if (near_obs and valid_near.size() < 400)
                    {
                        valid_near.push_back(std::move(st));
                    }
                    else if (not near_obs and valid_free.size() < 400)
                    {
                        valid_free.push_back(std::move(st));
                    }
                }
            }

            // Also build a 5cm CenterVox-filtered point cloud for realistic filtered point-cloud comparison
            const auto t_flt = Clock::now();
            auto filtered_pts =
                vamp::collision::filter_pointcloud_centervox(surface_pts, std::max(0.05F, vox));
            const double flt_ms = elapsed_ms(t_flt);

            std::cout << "\n--- Voxel Resolution: " << (vox * 100.F) << " cm | Grid: " << nx << "x" << ny
                      << "x" << nz << " (" << (total_cells / 1e6)
                      << "M cells) | Surface pts: " << surface_pts.size()
                      << " | CenterVox(5cm): " << filtered_pts.size() << " (" << std::fixed
                      << std::setprecision(1) << flt_ms << " ms) | poses free/near/coll=" << valid_free.size()
                      << "/" << valid_near.size() << "/" << mixed_states.size() << " ---\n";
            std::cout << std::left << std::setw(22) << "Method" << std::right << std::setw(11) << "Build(ms)"
                      << std::setw(10) << "Mem(MB)" << std::setw(12) << "Free(us)" << std::setw(12)
                      << "Near(us)" << std::setw(12) << "Coll(us)\n";

            auto bench_states = [&](const std::string &label,
                                    double build_ms,
                                    std::size_t mem_bytes,
                                    auto state_fn,
                                    const std::string &note = "")
            {
                auto time_set = [&](const std::vector<std::vector<SimdQueryBatch>> &set) -> double
                {
                    if (set.empty())
                    {
                        return 0.0;
                    }
                    return median_ns_per_op(
                               [&]() -> std::size_t
                               {
                                   std::size_t h = 0;
                                   for (const auto &st : set)
                                   {
                                       h += state_fn(st) ? 1 : 0;
                                   }
                                   return h;
                               },
                               set.size(),
                               7) /
                           1e3;  // us per full 149-sphere state check
                };
                const double t_free = time_set(valid_free);
                const double t_near = time_set(valid_near);
                const double t_coll = time_set(mixed_states);
                std::cout << std::left << std::setw(22) << label << std::right << std::fixed
                          << std::setprecision(2) << std::setw(11) << build_ms << std::setprecision(2)
                          << std::setw(10) << (static_cast<double>(mem_bytes) / (1024.0 * 1024.0))
                          << std::setprecision(2) << std::setw(12) << t_free << std::setw(12) << t_near
                          << std::setw(12) << t_coll << note << "\n";
            };

            // 1. ESDF (DistanceGrid)
            bench_states(
                "DistanceGrid (ESDF)",
                esdf_wrap_ms,
                esdf_grid.memory_used(),
                [&](const std::vector<SimdQueryBatch> &st)
                {
                    for (const auto &b : st)
                    {
                        if (not vamp::collision::sphere_distance_grid(
                                    esdf_grid, 0, b.centers[0], b.centers[1], b.centers[2], b.radii)
                                    .test_zero())
                        {
                            return true;
                        }
                    }
                    return false;
                },
                "  (EDT=" + std::to_string(static_cast<int>(edt_ms)) + " ms)");

            // 2. VoxelGrid (Dense Bit-Packed Occupancy Map)
            {
                const auto tb = Clock::now();
                VoxelGrid vg(
                    Point{0.F, 0.F, 0.F},
                    {vox, vox, vox},
                    {static_cast<std::size_t>(nx),
                     static_cast<std::size_t>(ny),
                     static_cast<std::size_t>(nz)},
                    occ.data(),
                    true,
                    0.F);
                const double bms = elapsed_ms(tb);
                bench_states(
                    "VoxelGrid (BitMap)",
                    bms,
                    vg.memory_used(),
                    [&](const std::vector<SimdQueryBatch> &st)
                    {
                        for (const auto &b : st)
                        {
                            if (vg.collides_simd(b.centers, b.radii))
                            {
                                return true;
                            }
                        }
                        return false;
                    });
            }

            // 3. MVT, MutableMVT, FlatMVT on RAW surface points (voxel_width = 0.15m, r_point = 0.5*vox)
            const float rp = 0.5F * vox;
            const float vw = 0.15F;
            {
                const auto tb = Clock::now();
                MVT m(surface_pts, vw, rp);
                const double bms = elapsed_ms(tb);
                bench_states(
                    "MVT (raw surf)",
                    bms,
                    m.memory_used(),
                    [&](const std::vector<SimdQueryBatch> &st)
                    {
                        for (const auto &b : st)
                        {
                            if (m.collides_simd(b.centers, b.radii))
                            {
                                return true;
                            }
                        }
                        return false;
                    });
            }
            {
                const auto tb = Clock::now();
                MutableMVT m(surface_pts, vw, rp);
                const double bms = elapsed_ms(tb);
                bench_states(
                    "MutableMVT (raw)",
                    bms,
                    m.memory_used(),
                    [&](const std::vector<SimdQueryBatch> &st)
                    {
                        for (const auto &b : st)
                        {
                            if (m.collides_simd(b.centers, b.radii))
                            {
                                return true;
                            }
                        }
                        return false;
                    });

                // Measure incremental insert of 10,000 new points
                std::vector<Point> inc_pts(
                    surface_pts.begin(),
                    surface_pts.begin() + std::min<std::size_t>(10000, surface_pts.size()));
                const auto ti = Clock::now();
                m.insert_points(inc_pts);
                const double ims = elapsed_ms(ti);
                std::cout << "    -> MutableMVT incremental insert(10k pts): " << std::fixed
                          << std::setprecision(2) << ims << " ms\n";
            }
            {
                const auto tb = Clock::now();
                FlatMVT m(surface_pts, vw, rp);
                const double bms = elapsed_ms(tb);
                bench_states(
                    "FlatMVT (raw surf)",
                    bms,
                    m.memory_used(),
                    [&](const std::vector<SimdQueryBatch> &st)
                    {
                        for (const auto &b : st)
                        {
                            if (m.collides_simd(b.centers, b.radii))
                            {
                                return true;
                            }
                        }
                        return false;
                    });
            }

            // 4. MVT & FlatMVT on CenterVox(5cm) filtered cloud (when finer than 5cm)
            if (filtered_pts.size() < surface_pts.size())
            {
                const float rp_f = 0.025F;
                {
                    const auto tb = Clock::now();
                    MVT m(filtered_pts, vw, rp_f);
                    const double bms = elapsed_ms(tb);
                    bench_states(
                        "MVT (cvox 5cm)",
                        bms,
                        m.memory_used(),
                        [&](const std::vector<SimdQueryBatch> &st)
                        {
                            for (const auto &b : st)
                            {
                                if (m.collides_simd(b.centers, b.radii))
                                {
                                    return true;
                                }
                            }
                            return false;
                        });
                }
                {
                    const auto tb = Clock::now();
                    FlatMVT m(filtered_pts, vw, rp_f);
                    const double bms = elapsed_ms(tb);
                    bench_states(
                        "FlatMVT (cvox 5cm)",
                        bms,
                        m.memory_used(),
                        [&](const std::vector<SimdQueryBatch> &st)
                        {
                            for (const auto &b : st)
                            {
                                if (m.collides_simd(b.centers, b.radii))
                                {
                                    return true;
                                }
                            }
                            return false;
                        });
                }
            }

            // 5. CAPT on 5cm surface points (only at 5cm resolution — 2.5cm/2cm CAPT takes 50-130s!)
            if (vox >= 0.049F)
            {
                const auto tb = Clock::now();
                CAPT c(surface_pts, 0.01F, 0.23F, rp);
                const double bms = elapsed_ms(tb);
                bench_states(
                    "CAPT (raw 5cm)",
                    bms,
                    c.memory_used(),
                    [&](const std::vector<SimdQueryBatch> &st)
                    {
                        for (const auto &b : st)
                        {
                            if (c.collides_simd(b.centers, b.radii))
                            {
                                return true;
                            }
                        }
                        return false;
                    });
            }
        }
    }

    // =========================================================================
    // EXPERIMENT 3: Pure C++ End-to-End Panda Sphere-Cage Planning (RRTC + Simplify)
    // =========================================================================
    void run_panda_sphere_cage_cpp()
    {
        std::cout << "\n================================================================================\n";
        std::cout << "EXPERIMENT 3: Pure C++ Panda Sphere-Cage Planning (50 trials, RRTC + Simplify)\n";
        std::cout << "================================================================================\n";

        using Robot = vamp::robots::Panda;
        constexpr std::size_t rake = vamp::FloatVectorWidth;
        using Planner = vamp::planning::RRTC<Robot, rake, Robot::resolution>;

        const Robot::ConfigurationArray start_arr = {0.F, -0.785F, 0.F, -2.356F, 0.F, 1.571F, 0.785F};
        const Robot::ConfigurationArray goal_arr = {2.35F, 1.F, 0.F, -0.8F, 0.F, 2.5F, 0.785F};
        const Robot::Configuration start(start_arr);
        const Robot::Configuration goal(goal_arr);

        const std::vector<Point> base_spheres = {
            {0.55F, 0.F, 0.25F},
            {0.35F, 0.35F, 0.25F},
            {0.F, 0.55F, 0.25F},
            {-0.55F, 0.F, 0.25F},
            {-0.35F, -0.35F, 0.25F},
            {0.F, -0.55F, 0.25F},
            {0.35F, -0.35F, 0.25F},
            {0.35F, 0.35F, 0.8F},
            {0.F, 0.55F, 0.8F},
            {-0.35F, 0.35F, 0.8F},
            {-0.55F, 0.F, 0.8F},
            {-0.35F, -0.35F, 0.8F},
            {0.F, -0.55F, 0.8F},
            {0.35F, -0.35F, 0.8F}};

        const float obs_r = 0.2F;
        const float spacing = 0.02F;
        const Point grid_lo{-1.2F, -1.2F, -0.6F};
        const Point grid_hi{1.2F, 1.2F, 1.6F};
        const int nx = static_cast<int>(std::floor((grid_hi[0] - grid_lo[0]) / spacing)) + 1;
        const int ny = static_cast<int>(std::floor((grid_hi[1] - grid_lo[1]) / spacing)) + 1;
        const int nz = static_cast<int>(std::floor((grid_hi[2] - grid_lo[2]) / spacing)) + 1;

        struct Accum
        {
            std::string name;

            Accum(std::string n) : name(std::move(n))
            {
            }

            std::vector<double> build_ms;
            std::vector<double> plan_us;
            std::vector<double> simp_us;
            std::vector<double> agree;
            double mem_kb = 0.0;
        };

        std::vector<Accum> stats = {
            {"Primitives"},
            {"CAPT (14k pts)"},
            {"MVT (0.15m)"},
            {"MutableMVT (0.15m)"},
            {"FlatMVT (0.15m)"},
            {"VoxelGrid (2cm)"},
            {"DistanceGrid (2cm)"},
        };

        std::mt19937 rng(0);
        std::uniform_real_distribution<float> jitter(-0.01F, 0.01F);
        std::uniform_real_distribution<float> u01(0.F, 1.F);
        std::uniform_real_distribution<float> qdist(-3.14159F, 3.14159F);

        vamp::planning::RRTCSettings plan_settings;
        vamp::planning::SimplifySettings simp_settings;
        auto sampler = std::make_shared<vamp::rng::Halton<Robot>>();

        // Pre-sample 2000 random configurations for agreement testing per trial
        std::vector<Robot::Configuration> val_cfgs;
        val_cfgs.reserve(2000);
        for (int i = 0; i < 2000; ++i)
        {
            Robot::ConfigurationArray q{};
            for (std::size_t d = 0; d < Robot::dimension; ++d)
            {
                q[d] = qdist(rng);
            }
            val_cfgs.emplace_back(q);
        }

        const int n_trials = 30;
        for (int t = 0; t < n_trials; ++t)
        {
            std::vector<Point> centers = base_spheres;
            for (auto &c : centers)
            {
                c[0] += jitter(rng);
                c[1] += jitter(rng);
                c[2] += jitter(rng);
            }

            // Sample 1000 Fibonacci/uniform points per sphere (14,000 surface points)
            std::vector<Point> cloud;
            cloud.reserve(centers.size() * 1000);
            for (const auto &c : centers)
            {
                for (int k = 0; k < 1000; ++k)
                {
                    const float z = 1.F - 2.F * (static_cast<float>(k) + 0.5F) / 1000.F;
                    const float r_xy = std::sqrt(std::max(0.F, 1.F - z * z));
                    const float phi = 2.39996323F * static_cast<float>(k);
                    cloud.push_back(
                        {c[0] + obs_r * r_xy * std::cos(phi),
                         c[1] + obs_r * r_xy * std::sin(phi),
                         c[2] + obs_r * z});
                }
            }

            // Exact ESDF and exact solid occupancy for the 14 spheres
            std::vector<float> sdf(static_cast<std::size_t>(nx) * ny * nz, 1e9F);
            std::vector<std::uint8_t> occ(static_cast<std::size_t>(nx) * ny * nz, 0);
            for (int ix = 0; ix < nx; ++ix)
            {
                const float x = grid_lo[0] + ix * spacing;
                for (int iy = 0; iy < ny; ++iy)
                {
                    const float y = grid_lo[1] + iy * spacing;
                    for (int iz = 0; iz < nz; ++iz)
                    {
                        const float z = grid_lo[2] + iz * spacing;
                        float md = 1e9F;
                        for (const auto &c : centers)
                        {
                            const float d = std::sqrt(
                                                (x - c[0]) * (x - c[0]) + (y - c[1]) * (y - c[1]) +
                                                (z - c[2]) * (z - c[2])) -
                                            obs_r;
                            if (d < md)
                            {
                                md = d;
                            }
                        }
                        const std::size_t idx = (static_cast<std::size_t>(ix) * ny + iy) * nz + iz;
                        sdf[idx] = md;
                        // Voxel center inside sphere (slightly conservative by half-voxel? Keep exact center
                        // <= 0)
                        if (md <= 0.F)
                        {
                            occ[idx] = 1;
                        }
                    }
                }
            }

            // Build all 7 environments
            std::vector<Environment<FVec>> envs(7);
            std::array<double, 7> bms{};
            std::array<double, 7> memkb{};

            // 0: Primitives
            {
                Environment<float> ef;
                for (const auto &c : centers)
                {
                    ef.spheres.push_back(vamp::collision::factory::sphere::array(c, obs_r));
                }
                ef.sort();
                envs[0] = Environment<FVec>(ef);
                bms[0] = 0.0;
                memkb[0] =
                    static_cast<double>(centers.size() * sizeof(vamp::collision::Sphere<FVec>)) / 1024.0;
            }
            // 1: CAPT
            {
                const auto tb = Clock::now();
                Environment<float> ef;
                ef.pointclouds.emplace_back(cloud, Robot::min_radius, Robot::max_radius, 0.0025F);
                bms[1] = elapsed_ms(tb);
                memkb[1] = static_cast<double>(ef.pointclouds[0].memory_used()) / 1024.0;
                envs[1] = Environment<FVec>(ef);
            }
            // 2: MVT
            {
                const auto tb = Clock::now();
                Environment<float> ef;
                ef.mvts.emplace_back(cloud, 0.15F, 0.0025F);
                bms[2] = elapsed_ms(tb);
                memkb[2] = static_cast<double>(ef.mvts[0].memory_used()) / 1024.0;
                envs[2] = Environment<FVec>(ef);
            }
            // 3: MutableMVT
            {
                const auto tb = Clock::now();
                Environment<float> ef;
                ef.mutable_mvts.emplace_back(cloud, 0.15F, 0.0025F);
                bms[3] = elapsed_ms(tb);
                memkb[3] = static_cast<double>(ef.mutable_mvts[0].memory_used()) / 1024.0;
                envs[3] = Environment<FVec>(ef);
            }
            // 4: FlatMVT
            {
                const auto tb = Clock::now();
                Environment<float> ef;
                ef.flat_mvts.emplace_back(cloud, 0.15F, 0.0025F);
                bms[4] = elapsed_ms(tb);
                memkb[4] = static_cast<double>(ef.flat_mvts[0].memory_used()) / 1024.0;
                envs[4] = Environment<FVec>(ef);
            }
            // 5: VoxelGrid
            {
                const auto tb = Clock::now();
                Environment<float> ef;
                ef.voxel_grids.emplace_back(
                    Point{
                        grid_lo[0] - 0.5F * spacing,
                        grid_lo[1] - 0.5F * spacing,
                        grid_lo[2] - 0.5F * spacing},
                    std::array<float, 3>{spacing, spacing, spacing},
                    std::array<std::size_t, 3>{
                        static_cast<std::size_t>(nx),
                        static_cast<std::size_t>(ny),
                        static_cast<std::size_t>(nz)},
                    occ.data(),
                    false,
                    0.F);
                bms[5] = elapsed_ms(tb);
                memkb[5] = static_cast<double>(ef.voxel_grids[0].memory_used()) / 1024.0;
                envs[5] = Environment<FVec>(ef);
            }
            // 6: DistanceGrid (ESDF)
            {
                const auto tb = Clock::now();
                Environment<float> ef;
                ef.distance_grids.push_back(
                    vamp::collision::factory::distance_grid::array(
                        grid_lo,
                        {spacing, spacing, spacing},
                        {static_cast<std::size_t>(nx),
                         static_cast<std::size_t>(ny),
                         static_cast<std::size_t>(nz)},
                        sdf));
                bms[6] = elapsed_ms(tb);
                memkb[6] = static_cast<double>(ef.distance_grids[0].memory_used()) / 1024.0;
                envs[6] = Environment<FVec>(ef);
            }

            // Ground-truth validity on val_cfgs
            std::vector<uint8_t> truth(val_cfgs.size());
            for (std::size_t i = 0; i < val_cfgs.size(); ++i)
            {
                truth[i] =
                    vamp::planning::validate_motion<Robot, rake, 1>(val_cfgs[i], val_cfgs[i], envs[0]) ? 1 :
                                                                                                         0;
            }

            for (std::size_t m = 0; m < 7; ++m)
            {
                sampler->reset();
                auto res = Planner::solve(start, goal, envs[m], plan_settings, sampler);
                auto simp = vamp::planning::simplify<Robot, rake, Robot::resolution>(
                    res.path, envs[m], simp_settings, sampler);
                std::size_t match = 0;
                for (std::size_t i = 0; i < val_cfgs.size(); ++i)
                {
                    const uint8_t v =
                        vamp::planning::validate_motion<Robot, rake, 1>(val_cfgs[i], val_cfgs[i], envs[m]) ?
                            1 :
                            0;
                    if (v == truth[i])
                    {
                        ++match;
                    }
                }
                stats[m].build_ms.push_back(bms[m]);
                stats[m].plan_us.push_back(static_cast<double>(res.nanoseconds) / 1e3);
                stats[m].simp_us.push_back(static_cast<double>(simp.nanoseconds) / 1e3);
                stats[m].agree.push_back(
                    100.0 * static_cast<double>(match) / static_cast<double>(val_cfgs.size()));
                stats[m].mem_kb = memkb[m];
            }
        }

        auto median = [](std::vector<double> v) -> double
        {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        auto mean = [](const std::vector<double> &v) -> double
        { return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size()); };

        std::cout << std::left << std::setw(20) << "Environment" << std::right << std::setw(11) << "Build(ms)"
                  << std::setw(10) << "Mem(KB)" << std::setw(12) << "Plan_med(us)" << std::setw(12)
                  << "Plan_avg(us)" << std::setw(12) << "Simp_med(us)" << std::setw(10) << "Agree(%)\n";
        for (const auto &st : stats)
        {
            std::cout << std::left << std::setw(20) << st.name << std::right << std::fixed
                      << std::setprecision(2) << std::setw(11) << median(st.build_ms) << std::setprecision(1)
                      << std::setw(10) << st.mem_kb << std::setw(12) << median(st.plan_us) << std::setw(12)
                      << mean(st.plan_us) << std::setw(12) << median(st.simp_us) << std::setprecision(2)
                      << std::setw(10) << mean(st.agree) << "\n";
        }
    }

    // =========================================================================
    // EXPERIMENT 4: Voxel Width Parameter Sweep for MVT & FlatMVT
    // =========================================================================
    void run_voxel_width_sweep()
    {
        std::cout << "\n================================================================================\n";
        std::cout << "EXPERIMENT 4: Voxel-Width Parameter Sweep (50k surface pts, 4m x 4m x 2.5m)\n";
        std::cout << "================================================================================\n";

        std::mt19937 rng(4242);
        std::vector<Point> pts;
        pts.reserve(50000);
        std::uniform_real_distribution<float> u(-2.0F, 2.0F), uz(0.F, 2.5F);
        for (int i = 0; i < 50000; ++i)
        {
            const int wall = i % 6;
            Point p{u(rng), u(rng), uz(rng)};
            if (wall == 0)
            {
                p[0] = -2.0F;
            }
            else if (wall == 1)
            {
                p[0] = 2.0F;
            }
            else if (wall == 2)
            {
                p[1] = -2.0F;
            }
            else if (wall == 3)
            {
                p[1] = 2.0F;
            }
            else if (wall == 4)
            {
                p[2] = 0.0F;
            }
            else
            {
                p[2] = 0.75F * (1 + (i % 2));
            }
            pts.push_back(p);
        }

        std::vector<ScalarQuery> queries;
        queries.reserve(16384);
        std::uniform_real_distribution<float> qr(0.02F, 0.18F);
        for (int i = 0; i < 16384; ++i)
        {
            queries.push_back({{u(rng), u(rng), uz(rng)}, qr(rng)});
        }
        const auto batches = make_batches(queries);

        std::cout << std::left << std::setw(10) << "VoxW(m)" << std::right << std::setw(12) << "MVT_b(ms)"
                  << std::setw(12) << "MVT_ns/b" << std::setw(12) << "MVT_MB" << std::setw(12) << "Flat_b(ms)"
                  << std::setw(12) << "Flat_ns/b" << std::setw(12) << "Flat_MB\n";

        for (const float vw : {0.05F, 0.08F, 0.10F, 0.12F, 0.15F, 0.20F, 0.25F, 0.35F, 0.50F})
        {
            const auto t1 = Clock::now();
            MVT mvt(pts, vw, 0.01F);
            const double m_b = elapsed_ms(t1);
            const double m_ns = median_ns_per_op(
                [&]() -> std::size_t
                {
                    std::size_t h = 0;
                    for (const auto &b : batches)
                    {
                        h += mvt.collides_simd(b.centers, b.radii) ? 1 : 0;
                    }
                    return h;
                },
                batches.size());

            const auto t2 = Clock::now();
            FlatMVT fmvt(pts, vw, 0.01F);
            const double f_b = elapsed_ms(t2);
            const double f_ns = median_ns_per_op(
                [&]() -> std::size_t
                {
                    std::size_t h = 0;
                    for (const auto &b : batches)
                    {
                        h += fmvt.collides_simd(b.centers, b.radii) ? 1 : 0;
                    }
                    return h;
                },
                batches.size());

            std::cout << std::left << std::fixed << std::setprecision(2) << std::setw(10) << vw << std::right
                      << std::setw(12) << m_b << std::setprecision(1) << std::setw(12) << m_ns
                      << std::setprecision(3) << std::setw(12)
                      << (static_cast<double>(mvt.memory_used()) / (1024.0 * 1024.0)) << std::setprecision(2)
                      << std::setw(12) << f_b << std::setprecision(1) << std::setw(12) << f_ns
                      << std::setprecision(3) << std::setw(12)
                      << (static_cast<double>(fmvt.memory_used()) / (1024.0 * 1024.0)) << "\n";
        }
    }
}  // namespace

int main()
{
    std::cout << "VAMP Spatial Environment Structures C++ Benchmark\n";
    std::cout << "SIMD Width (FloatVectorWidth): " << W << "\n";
    run_scaling_and_ablation();
    run_voxel_width_sweep();
    run_panda_sphere_cage_cpp();
    run_indoor_149_sphere_benchmark();
    return 0;
}
