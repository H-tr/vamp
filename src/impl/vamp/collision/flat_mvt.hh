#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <vamp/collision/mvt.hh>

namespace vamp::collision
{
    namespace flat_mvt_detail
    {
        inline constexpr std::size_t MAX_FLAT_CELLS = 64U * 1024U * 1024U;

        // Spread the lower 21 bits of x so each bit sits at positions 0, 3, 6, ..., 60.
        inline constexpr auto split_by_3_64(std::uint32_t v) noexcept -> std::uint64_t
        {
            std::uint64_t x = v & 0x1fffffULL;
            x = (x | (x << 32)) & 0x001f00000000ffffULL;
            x = (x | (x << 16)) & 0x001f0000ff0000ffULL;
            x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
            x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
            x = (x | (x << 2)) & 0x1249249249249249ULL;
            return x;
        }

        inline constexpr auto morton3d_64(std::uint32_t x, std::uint32_t y, std::uint32_t z) noexcept
            -> std::uint64_t
        {
            return (split_by_3_64(x) << 2) | (split_by_3_64(y) << 1) | split_by_3_64(z);
        }

        // The 26 neighbors in a 3x3x3 cube sorted by squared Euclidean offset (1, then 2, then 3).
        inline constexpr std::array<std::array<int, 3>, 26> RADIAL_26_OFFSETS = {{
            // 6 face neighbors (dist^2 = 1)
            {1, 0, 0},
            {-1, 0, 0},
            {0, 1, 0},
            {0, -1, 0},
            {0, 0, 1},
            {0, 0, -1},
            // 12 edge neighbors (dist^2 = 2)
            {1, 1, 0},
            {1, -1, 0},
            {-1, 1, 0},
            {-1, -1, 0},
            {1, 0, 1},
            {1, 0, -1},
            {-1, 0, 1},
            {-1, 0, -1},
            {0, 1, 1},
            {0, 1, -1},
            {0, -1, 1},
            {0, -1, -1},
            // 8 corner neighbors (dist^2 = 3)
            {1, 1, 1},
            {1, 1, -1},
            {1, -1, 1},
            {1, -1, -1},
            {-1, 1, 1},
            {-1, 1, -1},
            {-1, -1, 1},
            {-1, -1, -1},
        }};
    }  // namespace flat_mvt_detail

    /**
     * Flattened / Optimized Multilevel Voxel Table implementing the performance enhancements
     * proposed in KavrakiLab/vamp#110:
     *
     *  - Flat 1-level index arithmetic: direct grid[x * stride_x + y * stride_y + z] lookup
     *    eliminating the 3-level pointer/offset indirection chain.
     *  - UseMorton: orders occupied voxels and their SoA point pool by 3D Morton (Z-order) code
     *    for spatial cache locality across neighboring voxels.
     *  - UseRadial: searches voxels radially outward from the sphere's center cell (center ->
     *    faces -> edges -> corners -> outer shells) for faster early-exit on hits.
     *  - UseGather: in collides_simd(), computes center indices for all SIMD lanes in parallel and
     *    uses hardware IntVector::gather to load all center voxel slots simultaneously, pruning
     *    single-cell empty lanes without entering any scalar loop.
     */
    template <bool UseMorton = true, bool UseRadial = true, bool UseGather = true>
    struct FlatMVTImpl
    {
        using FVectorT = FloatVector<>;
        using IVectorT = IntVector<>;

        struct Voxel
        {
            mvt_detail::Aabb3 aabb;
            std::uint32_t offset;
            std::uint32_t count;
        };

        struct Storage
        {
            std::array<std::uint32_t, 3> grid_width{0, 0, 0};
            std::array<float, 3> scale{0.F, 0.F, 0.F};
            std::int32_t stride_x = 0;
            std::int32_t stride_y = 0;
            float r_point = 0.F;
            float voxel_width = 0.F;
            mvt_detail::Aabb3 global_aabb = mvt_detail::Aabb3::empty();
            std::vector<std::uint32_t> grid;
            std::vector<Voxel> voxels;
            std::vector<float> points;
            std::size_t num_points = 0;
        };

        std::shared_ptr<const Storage> data;
        std::string name;

        FlatMVTImpl() = default;

        FlatMVTImpl(const std::vector<Point> &points, float voxel_width, float r_point = 0.F)
        {
            if (not mvt_detail::finite_bits(voxel_width) or voxel_width <= 0.F)
            {
                throw std::invalid_argument("FlatMVT voxel_width must be finite and positive");
            }
            if (not mvt_detail::finite_bits(r_point))
            {
                throw std::invalid_argument("FlatMVT r_point must be finite");
            }
            for (const auto &p : points)
            {
                if (not mvt_detail::all_finite(p))
                {
                    throw std::invalid_argument("FlatMVT points must all be finite");
                }
            }

            auto s = std::make_shared<Storage>();
            s->r_point = r_point;
            s->voxel_width = voxel_width;
            s->num_points = points.size();

            const auto bbox_opt = mvt_detail::Aabb3::bounding_box(points);
            if (not bbox_opt)
            {
                data = std::move(s);
                return;
            }
            s->global_aabb = *bbox_opt;

            std::array<std::size_t, 3> gw{};
            mvt_detail::size_grid(s->global_aabb, voxel_width, gw, s->grid_width, s->scale);

            const auto n_cells_opt = mvt_detail::checked_total_cells(gw);
            if (not n_cells_opt or *n_cells_opt > flat_mvt_detail::MAX_FLAT_CELLS or
                *n_cells_opt > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
            {
                throw std::invalid_argument(
                    "FlatMVT dense grid exceeds MAX_FLAT_CELLS; use sparse MVT or larger voxel_width");
            }

            const std::size_t n_cells = *n_cells_opt;
            const std::size_t stride_y = gw[2];
            const std::size_t stride_x = gw[1] * gw[2];
            s->stride_y = static_cast<std::int32_t>(stride_y);
            s->stride_x = static_cast<std::int32_t>(stride_x);

            // Phase 1: single flat array assignment.
            struct VoxelBuild
            {
                mvt_detail::Aabb3 aabb;
                std::size_t count;
                std::size_t cursor;
                std::uint32_t vx;
                std::uint32_t vy;
                std::uint32_t vz;
                std::size_t flat_idx;
            };

            s->grid.assign(n_cells, mvt_detail::SENTINEL);
            std::vector<std::uint32_t> point_voxel;
            point_voxel.reserve(points.size());
            std::vector<VoxelBuild> builds;
            builds.reserve(mvt_detail::max_voxels(gw, points.size()));

            for (const auto &p : points)
            {
                const auto coords = mvt_detail::point_to_grid_coords(p, s->global_aabb.lo, s->scale, gw);
                const std::size_t flat = coords[0] * stride_x + coords[1] * stride_y + coords[2];
                std::uint32_t &slot = s->grid[flat];
                if (slot == mvt_detail::SENTINEL)
                {
                    if (builds.size() >= static_cast<std::size_t>(mvt_detail::SENTINEL))
                    {
                        throw std::overflow_error("FlatMVT voxel count exceeds uint32_t");
                    }
                    slot = static_cast<std::uint32_t>(builds.size());
                    builds.push_back(
                        VoxelBuild{
                            mvt_detail::Aabb3::empty(),
                            0,
                            0,
                            static_cast<std::uint32_t>(coords[0]),
                            static_cast<std::uint32_t>(coords[1]),
                            static_cast<std::uint32_t>(coords[2]),
                            flat});
                }
                auto &b = builds[slot];
                ++b.count;
                b.aabb.insert(p);
                point_voxel.push_back(slot);
            }

            // Optional Morton-order reordering of voxels & point pool for cache locality.
            std::vector<std::uint32_t> old_to_new(builds.size());
            std::vector<VoxelBuild> ordered_builds;
            if constexpr (UseMorton)
            {
                std::vector<std::pair<std::uint64_t, std::uint32_t>> keys;
                keys.reserve(builds.size());
                for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(builds.size()); ++i)
                {
                    keys.emplace_back(
                        flat_mvt_detail::morton3d_64(builds[i].vx, builds[i].vy, builds[i].vz), i);
                }
                std::sort(
                    keys.begin(), keys.end(), [](const auto &a, const auto &b) { return a.first < b.first; });

                ordered_builds.reserve(builds.size());
                for (std::uint32_t new_i = 0; new_i < static_cast<std::uint32_t>(keys.size()); ++new_i)
                {
                    const std::uint32_t old_i = keys[new_i].second;
                    old_to_new[old_i] = new_i;
                    ordered_builds.push_back(builds[old_i]);
                    s->grid[builds[old_i].flat_idx] = new_i;
                }
            }
            else
            {
                std::iota(old_to_new.begin(), old_to_new.end(), 0U);
                ordered_builds = std::move(builds);
            }

            // Phase 2: flatten points into one contiguous SoA pool in ordered_builds order.
            std::size_t total_floats = 0;
            for (auto &b : ordered_builds)
            {
                b.cursor = total_floats;
                total_floats += b.count * 3;
            }
            if (total_floats >= static_cast<std::size_t>(mvt_detail::SENTINEL))
            {
                throw std::overflow_error("FlatMVT point coordinate pool exceeds uint32_t offset space");
            }
            s->points.resize(total_floats);

            for (std::size_t i = 0; i < points.size(); ++i)
            {
                const std::uint32_t v_idx = UseMorton ? old_to_new[point_voxel[i]] : point_voxel[i];
                auto &b = ordered_builds[v_idx];
                const std::size_t c = b.cursor;
                const std::size_t n = b.count;
                s->points[c] = points[i][0];
                s->points[c + n] = points[i][1];
                s->points[c + 2 * n] = points[i][2];
                ++b.cursor;
            }

            s->voxels.reserve(ordered_builds.size());
            for (const auto &b : ordered_builds)
            {
                const std::size_t offset = b.cursor - b.count;
                s->voxels.push_back(
                    Voxel{b.aabb, static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(b.count)});
            }

            data = std::move(s);
        }

        [[nodiscard]] inline auto collides(const Point &center, float radius) const noexcept -> bool
        {
            if (not data or data->voxels.empty())
            {
                return false;
            }
            const auto &s = *data;
            const float r = radius + s.r_point;
            if (r < 0.F)
            {
                return false;
            }
            const float rsq = r * r;
            if (s.global_aabb.closest_distsq_to(center) > rsq)
            {
                return false;
            }
            return search_block_scalar(s, center, r, rsq);
        }

        template <typename FVecT = FVectorT>
        [[nodiscard]] inline auto
        collides_simd(const std::array<FVecT, 3> &centers, FVecT radii) const noexcept -> bool
        {
            if (not data or data->voxels.empty())
            {
                return false;
            }
            const auto &s = *data;
            const FVecT r = radii + FVecT::fill(s.r_point);
            const FVecT rsq = r * r;

            FVecT safe_rsq;
            unsigned int active = mvt_detail::global_aabb_cull(s.global_aabb, centers, r, rsq, safe_rsq);
            if (active == 0)
            {
                return false;
            }

            if constexpr (UseGather and FVecT::num_vectors == 1)
            {
                using IVecT = IntVector<FVecT::num_scalars_per_row, FVecT::num_rows>;

                // Single active lane fast path
                if ((active & (active - 1)) == 0)
                {
                    const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(active));
                    const Point c{
                        centers[0].element(lane), centers[1].element(lane), centers[2].element(lane)};
                    const float rl = r.element(lane);
                    return search_block_scalar(s, c, rl, rl * rl);
                }

                const float gx_max = static_cast<float>(s.grid_width[0] - 1);
                const float gy_max = static_cast<float>(s.grid_width[1] - 1);
                const float gz_max = static_cast<float>(s.grid_width[2] - 1);

                const FVecT vx_c = (centers[0] - FVecT::fill(s.global_aabb.lo[0])) * FVecT::fill(s.scale[0]);
                const FVecT vy_c = (centers[1] - FVecT::fill(s.global_aabb.lo[1])) * FVecT::fill(s.scale[1]);
                const FVecT vz_c = (centers[2] - FVecT::fill(s.global_aabb.lo[2])) * FVecT::fill(s.scale[2]);

                const FVecT rx = r * FVecT::fill(s.scale[0]) + FVecT::fill(mvt_detail::GRID_EPS);
                const FVecT ry = r * FVecT::fill(s.scale[1]) + FVecT::fill(mvt_detail::GRID_EPS);
                const FVecT rz = r * FVecT::fill(s.scale[2]) + FVecT::fill(mvt_detail::GRID_EPS);

                const IVecT bmin_x = (vx_c - rx).clamp(0.F, gx_max).floor().template to<IVecT>();
                const IVecT bmax_x = (vx_c + rx).clamp(0.F, gx_max).floor().template to<IVecT>();
                const IVecT bmin_y = (vy_c - ry).clamp(0.F, gy_max).floor().template to<IVecT>();
                const IVecT bmax_y = (vy_c + ry).clamp(0.F, gy_max).floor().template to<IVecT>();
                const IVecT bmin_z = (vz_c - rz).clamp(0.F, gz_max).floor().template to<IVecT>();
                const IVecT bmax_z = (vz_c + rz).clamp(0.F, gz_max).floor().template to<IVecT>();

                const auto bx0 = bmin_x.to_array();
                const auto bx1 = bmax_x.to_array();
                const auto by0 = bmin_y.to_array();
                const auto by1 = bmax_y.to_array();
                const auto bz0 = bmin_z.to_array();
                const auto bz1 = bmax_z.to_array();

                // Coherent batch fast path (VAMP raked motion validation): traverse the union
                // flat-grid block ONCE and check every occupied voxel against ALL SIMD spheres!
                if constexpr (not UseRadial)
                {
                    unsigned int m = active;
                    const unsigned int first = static_cast<unsigned int>(__builtin_ctz(m));
                    m &= m - 1;
                    int ux0 = bx0[first], ux1 = bx1[first];
                    int uy0 = by0[first], uy1 = by1[first];
                    int uz0 = bz0[first], uz1 = bz1[first];
                    while (m != 0)
                    {
                        const unsigned int l = static_cast<unsigned int>(__builtin_ctz(m));
                        m &= m - 1;
                        ux0 = std::min(ux0, bx0[l]);
                        ux1 = std::max(ux1, bx1[l]);
                        uy0 = std::min(uy0, by0[l]);
                        uy1 = std::max(uy1, by1[l]);
                        uz0 = std::min(uz0, bz0[l]);
                        uz1 = std::max(uz1, bz1[l]);
                    }
                    const std::size_t union_vol = static_cast<std::size_t>(ux1 - ux0 + 1) *
                                                  static_cast<std::size_t>(uy1 - uy0 + 1) *
                                                  static_cast<std::size_t>(uz1 - uz0 + 1);
                    if (union_vol <= 27)
                    {
                        const std::uint32_t *grid = s.grid.data();
                        const Voxel *voxels = s.voxels.data();
                        const float *pts = s.points.data();
                        const std::size_t sx = static_cast<std::size_t>(s.stride_x);
                        const std::size_t sy = static_cast<std::size_t>(s.stride_y);
                        for (int vx = ux0; vx <= ux1; ++vx)
                        {
                            const std::size_t x_off = static_cast<std::size_t>(vx) * sx;
                            for (int vy = uy0; vy <= uy1; ++vy)
                            {
                                const std::size_t xy_off = x_off + static_cast<std::size_t>(vy) * sy;
                                for (int vz = uz0; vz <= uz1; ++vz)
                                {
                                    const std::uint32_t vidx = grid[xy_off + static_cast<std::size_t>(vz)];
                                    if (vidx == mvt_detail::SENTINEL)
                                    {
                                        continue;
                                    }
                                    const Voxel &voxel = voxels[vidx];
                                    const std::size_t base = voxel.offset;
                                    const std::size_t count = voxel.count;
                                    if (mvt_detail::check_voxel_batch_simd(
                                            voxel.aabb,
                                            pts + base,
                                            pts + base + count,
                                            pts + base + 2 * count,
                                            count,
                                            centers,
                                            safe_rsq))
                                    {
                                        return true;
                                    }
                                }
                            }
                        }
                        return false;
                    }
                }

                // Scattered batch fast path: hardware SIMD gather of all center cells in parallel!
                const IVecT cx_v = (bmin_x + bmax_x) >> 1U;
                const IVecT cy_v = (bmin_y + bmax_y) >> 1U;
                const IVecT cz_v = (bmin_z + bmax_z) >> 1U;

                const IVecT center_flat = cx_v * s.stride_x + cy_v * s.stride_y + cz_v;
                const auto *grid_i32 = reinterpret_cast<const std::int32_t *>(s.grid.data());
                const IVecT center_vidx = IVecT::gather(grid_i32, center_flat);

                const unsigned int center_empty =
                    (center_vidx == static_cast<std::int32_t>(mvt_detail::SENTINEL)).bitmask();
                const unsigned int single_cell =
                    ((bmin_x == bmax_x) & (bmin_y == bmax_y) & (bmin_z == bmax_z)).bitmask();

                active &= ~(single_cell & center_empty);
                if (active == 0)
                {
                    return false;
                }

                const auto cx_arr = centers[0].to_array();
                const auto cy_arr = centers[1].to_array();
                const auto cz_arr = centers[2].to_array();
                const auto rsq_arr = rsq.to_array();

                unsigned int hit_center = active & ~center_empty;
                if (hit_center != 0)
                {
                    const auto vidx_arr = center_vidx.to_array();
                    while (hit_center != 0)
                    {
                        const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(hit_center));
                        hit_center &= hit_center - 1;
                        const Point c{cx_arr[lane], cy_arr[lane], cz_arr[lane]};
                        if (check_voxel(s, static_cast<std::uint32_t>(vidx_arr[lane]), c, rsq_arr[lane]))
                        {
                            return true;
                        }
                    }
                }

                active &= ~single_cell;
                if (active == 0)
                {
                    return false;
                }

                const auto cxi = cx_v.to_array();
                const auto cyi = cy_v.to_array();
                const auto czi = cz_v.to_array();

                while (active != 0)
                {
                    const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(active));
                    active &= active - 1;
                    const Point c{cx_arr[lane], cy_arr[lane], cz_arr[lane]};
                    if (search_neighbors(
                            s,
                            c,
                            rsq_arr[lane],
                            bx0[lane],
                            bx1[lane],
                            by0[lane],
                            by1[lane],
                            bz0[lane],
                            bz1[lane],
                            cxi[lane],
                            cyi[lane],
                            czi[lane],
                            /*center_already_checked=*/true))
                    {
                        return true;
                    }
                }
                return false;
            }
            else
            {
                const auto cx = centers[0].to_array();
                const auto cy = centers[1].to_array();
                const auto cz = centers[2].to_array();
                const auto r_arr = r.to_array();
                const auto rsq_arr = rsq.to_array();

                while (active != 0)
                {
                    const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(active));
                    active &= active - 1;
                    const Point c{cx[lane], cy[lane], cz[lane]};
                    if (search_block_scalar(s, c, r_arr[lane], rsq_arr[lane]))
                    {
                        return true;
                    }
                }
                return false;
            }
        }

        [[nodiscard]] inline auto size() const noexcept -> std::size_t
        {
            return data ? data->num_points : 0;
        }

        [[nodiscard]] inline auto num_voxels() const noexcept -> std::size_t
        {
            return data ? data->voxels.size() : 0;
        }

        [[nodiscard]] inline auto voxel_width() const noexcept -> float
        {
            return data ? data->voxel_width : 0.F;
        }

        [[nodiscard]] inline auto r_point() const noexcept -> float
        {
            return data ? data->r_point : 0.F;
        }

        [[nodiscard]] inline auto grid_width() const noexcept -> std::array<std::uint32_t, 3>
        {
            return data ? data->grid_width : std::array<std::uint32_t, 3>{0, 0, 0};
        }

        [[nodiscard]] inline auto memory_used() const noexcept -> std::size_t
        {
            if (not data)
            {
                return sizeof(*this);
            }
            return sizeof(*this) + sizeof(Storage) + data->grid.size() * sizeof(std::uint32_t) +
                   data->voxels.size() * sizeof(Voxel) + data->points.size() * sizeof(float);
        }

        [[nodiscard]] inline auto points() const -> std::vector<Point>
        {
            std::vector<Point> out;
            if (not data)
            {
                return out;
            }
            out.reserve(data->num_points);
            for (const auto &v : data->voxels)
            {
                const std::size_t base = v.offset;
                const std::size_t n = v.count;
                for (std::size_t i = 0; i < n; ++i)
                {
                    out.push_back(
                        Point{
                            data->points[base + i],
                            data->points[base + n + i],
                            data->points[base + 2 * n + i]});
                }
            }
            return out;
        }

    private:
        [[nodiscard]] inline static auto
        check_voxel(const Storage &s, std::uint32_t vidx, const Point &center, float rsq) noexcept -> bool
        {
            const Voxel &voxel = s.voxels[vidx];
            if (voxel.aabb.closest_distsq_to(center) <= rsq)
            {
                const float *pts = s.points.data();
                const std::size_t base = voxel.offset;
                const std::size_t count = voxel.count;
                return mvt_detail::scan_soa_simd(
                    pts + base, pts + base + count, pts + base + 2 * count, count, center, rsq);
            }
            return false;
        }

        [[nodiscard]] inline static auto
        check_cell(const Storage &s, int vx, int vy, int vz, const Point &center, float rsq) noexcept -> bool
        {
            const std::uint32_t vidx =
                s.grid
                    [static_cast<std::size_t>(vx) * static_cast<std::size_t>(s.stride_x) +
                     static_cast<std::size_t>(vy) * static_cast<std::size_t>(s.stride_y) +
                     static_cast<std::size_t>(vz)];
            if (vidx == mvt_detail::SENTINEL)
            {
                return false;
            }
            return check_voxel(s, vidx, center, rsq);
        }

        [[nodiscard]] inline static auto search_neighbors(
            const Storage &s,
            const Point &center,
            float rsq,
            int bx_min,
            int bx_max,
            int by_min,
            int by_max,
            int bz_min,
            int bz_max,
            int cx,
            int cy,
            int cz,
            bool center_already_checked) noexcept -> bool
        {
            if constexpr (not UseRadial)
            {
                const std::uint32_t *grid = s.grid.data();
                const std::size_t sx = static_cast<std::size_t>(s.stride_x);
                const std::size_t sy = static_cast<std::size_t>(s.stride_y);
                for (int vx = bx_min; vx <= bx_max; ++vx)
                {
                    const std::size_t x_off = static_cast<std::size_t>(vx) * sx;
                    for (int vy = by_min; vy <= by_max; ++vy)
                    {
                        const std::size_t xy_off = x_off + static_cast<std::size_t>(vy) * sy;
                        for (int vz = bz_min; vz <= bz_max; ++vz)
                        {
                            (void)cx;
                            (void)cy;
                            (void)cz;
                            (void)center_already_checked;
                            const std::uint32_t vidx = grid[xy_off + static_cast<std::size_t>(vz)];
                            if (vidx != mvt_detail::SENTINEL and check_voxel(s, vidx, center, rsq))
                            {
                                return true;
                            }
                        }
                    }
                }
                return false;
            }
            else
            {
                if (not center_already_checked)
                {
                    if (check_cell(s, cx, cy, cz, center, rsq))
                    {
                        return true;
                    }
                }

                const int dx_span = bx_max - bx_min;
                const int dy_span = by_max - by_min;
                const int dz_span = bz_max - bz_min;
                if ((dx_span | dy_span | dz_span) == 0)
                {
                    return false;
                }

                // Fast path for 2x2x2 blocks (sphere spans <= 2 voxels per axis).
                if (dx_span <= 1 and dy_span <= 1 and dz_span <= 1)
                {
                    const bool hx = dx_span != 0;
                    const bool hy = dy_span != 0;
                    const bool hz = dz_span != 0;
                    const int ox = (cx == bx_min) ? bx_max : bx_min;
                    const int oy = (cy == by_min) ? by_max : by_min;
                    const int oz = (cz == bz_min) ? bz_max : bz_min;

                    // dist^2 = 1 (faces)
                    if (hx and check_cell(s, ox, cy, cz, center, rsq))
                    {
                        return true;
                    }
                    if (hy and check_cell(s, cx, oy, cz, center, rsq))
                    {
                        return true;
                    }
                    if (hz and check_cell(s, cx, cy, oz, center, rsq))
                    {
                        return true;
                    }
                    // dist^2 = 2 (edges)
                    if (hx and hy and check_cell(s, ox, oy, cz, center, rsq))
                    {
                        return true;
                    }
                    if (hx and hz and check_cell(s, ox, cy, oz, center, rsq))
                    {
                        return true;
                    }
                    if (hy and hz and check_cell(s, cx, oy, oz, center, rsq))
                    {
                        return true;
                    }
                    // dist^2 = 3 (corner)
                    if (hx and hy and hz and check_cell(s, ox, oy, oz, center, rsq))
                    {
                        return true;
                    }
                    return false;
                }

                // Fast path for 3x3x3 blocks: check 26 neighbors in Euclidean radial order.
                if (dx_span <= 2 and dy_span <= 2 and dz_span <= 2 and (cx - bx_min) <= 1 and
                    (bx_max - cx) <= 1 and (cy - by_min) <= 1 and (by_max - cy) <= 1 and
                    (cz - bz_min) <= 1 and (bz_max - cz) <= 1)
                {
                    for (const auto &off : flat_mvt_detail::RADIAL_26_OFFSETS)
                    {
                        const int vx = cx + off[0];
                        if (vx < bx_min or vx > bx_max)
                        {
                            continue;
                        }
                        const int vy = cy + off[1];
                        if (vy < by_min or vy > by_max)
                        {
                            continue;
                        }
                        const int vz = cz + off[2];
                        if (vz < bz_min or vz > bz_max)
                        {
                            continue;
                        }
                        if (check_cell(s, vx, vy, vz, center, rsq))
                        {
                            return true;
                        }
                    }
                    return false;
                }

                // General radial expanding Chebyshev shells d = 1..max_d (exact partition, zero overlap).
                const int max_d = std::max(
                    {std::max(cx - bx_min, bx_max - cx),
                     std::max(cy - by_min, by_max - cy),
                     std::max(cz - bz_min, bz_max - cz)});

                for (int d = 1; d <= max_d; ++d)
                {
                    const int y_lo = std::max(by_min, cy - d);
                    const int y_hi = std::min(by_max, cy + d);
                    const int z_lo = std::max(bz_min, cz - d);
                    const int z_hi = std::min(bz_max, cz + d);

                    // X faces: vx = cx +/- d
                    for (int sgn = -1; sgn <= 1; sgn += 2)
                    {
                        const int vx = cx + sgn * d;
                        if (vx < bx_min or vx > bx_max)
                        {
                            continue;
                        }
                        for (int vy = y_lo; vy <= y_hi; ++vy)
                        {
                            for (int vz = z_lo; vz <= z_hi; ++vz)
                            {
                                if (check_cell(s, vx, vy, vz, center, rsq))
                                {
                                    return true;
                                }
                            }
                        }
                    }

                    // Y faces (interior X): vy = cy +/- d
                    const int xi_lo = std::max(bx_min, cx - (d - 1));
                    const int xi_hi = std::min(bx_max, cx + (d - 1));
                    for (int sgn = -1; sgn <= 1; sgn += 2)
                    {
                        const int vy = cy + sgn * d;
                        if (vy < by_min or vy > by_max)
                        {
                            continue;
                        }
                        for (int vx = xi_lo; vx <= xi_hi; ++vx)
                        {
                            for (int vz = z_lo; vz <= z_hi; ++vz)
                            {
                                if (check_cell(s, vx, vy, vz, center, rsq))
                                {
                                    return true;
                                }
                            }
                        }
                    }

                    // Z faces (interior X and Y): vz = cz +/- d
                    const int yi_lo = std::max(by_min, cy - (d - 1));
                    const int yi_hi = std::min(by_max, cy + (d - 1));
                    for (int sgn = -1; sgn <= 1; sgn += 2)
                    {
                        const int vz = cz + sgn * d;
                        if (vz < bz_min or vz > bz_max)
                        {
                            continue;
                        }
                        for (int vx = xi_lo; vx <= xi_hi; ++vx)
                        {
                            for (int vy = yi_lo; vy <= yi_hi; ++vy)
                            {
                                if (check_cell(s, vx, vy, vz, center, rsq))
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
                return false;
            }
        }

        [[nodiscard]] inline static auto
        search_block_scalar(const Storage &s, const Point &center, float r, float rsq) noexcept -> bool
        {
            const std::size_t gx_max = s.grid_width[0] - 1;
            const std::size_t gy_max = s.grid_width[1] - 1;
            const std::size_t gz_max = s.grid_width[2] - 1;

            const float vx_c = (center[0] - s.global_aabb.lo[0]) * s.scale[0];
            const float vy_c = (center[1] - s.global_aabb.lo[1]) * s.scale[1];
            const float vz_c = (center[2] - s.global_aabb.lo[2]) * s.scale[2];

            const float rx = r * s.scale[0] + mvt_detail::GRID_EPS;
            const float ry = r * s.scale[1] + mvt_detail::GRID_EPS;
            const float rz = r * s.scale[2] + mvt_detail::GRID_EPS;

            const int bx_min = static_cast<int>(mvt_detail::coord_to_grid(vx_c - rx, gx_max));
            const int bx_max = static_cast<int>(mvt_detail::coord_to_grid(vx_c + rx, gx_max));
            const int by_min = static_cast<int>(mvt_detail::coord_to_grid(vy_c - ry, gy_max));
            const int by_max = static_cast<int>(mvt_detail::coord_to_grid(vy_c + ry, gy_max));
            const int bz_min = static_cast<int>(mvt_detail::coord_to_grid(vz_c - rz, gz_max));
            const int bz_max = static_cast<int>(mvt_detail::coord_to_grid(vz_c + rz, gz_max));

            const int cx = static_cast<int>(mvt_detail::coord_to_grid(vx_c, gx_max));
            const int cy = static_cast<int>(mvt_detail::coord_to_grid(vy_c, gy_max));
            const int cz = static_cast<int>(mvt_detail::coord_to_grid(vz_c, gz_max));

            return search_neighbors(
                s, center, rsq, bx_min, bx_max, by_min, by_max, bz_min, bz_max, cx, cy, cz, false);
        }
    };

    using FlatMVT = FlatMVTImpl<true, false, true>;
}  // namespace vamp::collision
