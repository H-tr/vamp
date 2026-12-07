#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <vamp/collision/math.hh>
#include <vamp/vector.hh>

namespace vamp::collision
{
    namespace mvt_detail
    {
        inline constexpr std::uint32_t SENTINEL = std::numeric_limits<std::uint32_t>::max();
        inline constexpr std::size_t FLAT_ARRAY_CELLS_PER_POINT = 8;
        inline constexpr float GRID_EPS = 1e-5F;

        // Bit-level finiteness test that holds under -ffinite-math-only / -fno-honor-infinities.
        inline auto finite_bits(float value) noexcept -> bool
        {
            std::uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            return (bits & 0x7f800000U) != 0x7f800000U;
        }

        inline auto all_finite(const Point &p) noexcept -> bool
        {
            return finite_bits(p[0]) and finite_bits(p[1]) and finite_bits(p[2]);
        }

        struct Aabb3
        {
            Point lo;
            Point hi;

            static constexpr auto empty() noexcept -> Aabb3
            {
                constexpr float hi_v = std::numeric_limits<float>::max();
                return Aabb3{{hi_v, hi_v, hi_v}, {-hi_v, -hi_v, -hi_v}};
            }

            inline void insert(const Point &p) noexcept
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    lo[k] = p[k] < lo[k] ? p[k] : lo[k];
                    hi[k] = p[k] > hi[k] ? p[k] : hi[k];
                }
            }

            [[nodiscard]] inline auto closest_distsq_to(const Point &p) const noexcept -> float
            {
                float total = 0.F;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const float clamped = p[k] < lo[k] ? lo[k] : (p[k] > hi[k] ? hi[k] : p[k]);
                    const float d = p[k] - clamped;
                    total += d * d;
                }
                return total;
            }

            [[nodiscard]] inline static auto bounding_box(const std::vector<Point> &points) noexcept
                -> std::optional<Aabb3>
            {
                if (points.empty())
                {
                    return std::nullopt;
                }
                Aabb3 box{points[0], points[0]};
                for (std::size_t i = 1; i < points.size(); ++i)
                {
                    box.insert(points[i]);
                }
                return box;
            }
        };

        // Safe, branchless UB-free conversion of a continuous grid coordinate to a clamped cell index.
        inline auto coord_to_grid(float v, std::size_t max_idx) noexcept -> std::size_t
        {
            const float clamped = std::min(std::max(v, 0.F), static_cast<float>(max_idx));
            return static_cast<std::size_t>(clamped);
        }

        inline auto point_to_grid_coords(
            const Point &p,
            const Point &lo,
            const std::array<float, 3> &scale,
            const std::array<std::size_t, 3> &gw) noexcept -> std::array<std::size_t, 3>
        {
            return {
                coord_to_grid((p[0] - lo[0]) * scale[0], gw[0] - 1),
                coord_to_grid((p[1] - lo[1]) * scale[1], gw[1] - 1),
                coord_to_grid((p[2] - lo[2]) * scale[2], gw[2] - 1)};
        }

        inline void size_grid(
            const Aabb3 &aabb,
            float cell_wd,
            std::array<std::size_t, 3> &gw,
            std::array<std::uint32_t, 3> &gw_u32,
            std::array<float, 3> &scale)
        {
            for (std::size_t k = 0; k < 3; ++k)
            {
                float extent = aabb.hi[k] - aabb.lo[k];
                if (extent <= 0.F)
                {
                    extent = cell_wd;
                }
                const double ratio = static_cast<double>(extent) / static_cast<double>(cell_wd);
                if (ratio >= static_cast<double>(SENTINEL))
                {
                    throw std::invalid_argument("MVT grid width exceeds uint32_t capacity");
                }
                const std::size_t w = std::max<std::size_t>(1, static_cast<std::size_t>(ratio));
                gw[k] = w;
                gw_u32[k] = static_cast<std::uint32_t>(w);
                scale[k] = static_cast<float>(w) / extent;
            }
        }

        inline auto get_leaf(
            std::vector<std::uint32_t> &tables,
            const std::array<std::size_t, 3> &gw,
            const std::array<std::size_t, 3> &coords) -> std::size_t
        {
            std::size_t table_offset = 0;
            for (std::size_t level = 0; level < 2; ++level)
            {
                const std::size_t slot = table_offset + coords[level];
                if (tables[slot] == SENTINEL)
                {
                    const std::size_t new_offset = tables.size();
                    if (new_offset >= static_cast<std::size_t>(SENTINEL))
                    {
                        throw std::overflow_error("MVT table pool exceeds uint32_t index space");
                    }
                    tables.resize(new_offset + gw[level + 1], SENTINEL);
                    tables[slot] = static_cast<std::uint32_t>(new_offset);
                }
                table_offset = static_cast<std::size_t>(tables[slot]);
            }
            return table_offset + coords[2];
        }

        inline auto
        subtable_capacity_bound(const std::array<std::size_t, 3> &gw, std::size_t n_points) noexcept
            -> std::size_t
        {
            std::uint64_t total = 0;
            std::uint64_t reachable = gw[0];
            for (std::size_t level = 1; level < 3; ++level)
            {
                reachable = std::min<std::uint64_t>(reachable, n_points);
                if (reachable > 0 and gw[level] > (std::numeric_limits<std::uint64_t>::max() / reachable))
                {
                    return std::numeric_limits<std::size_t>::max();
                }
                reachable *= gw[level];
                total = (total > std::numeric_limits<std::uint64_t>::max() - reachable) ?
                            std::numeric_limits<std::uint64_t>::max() :
                            total + reachable;
            }
            return static_cast<std::size_t>(
                std::min<std::uint64_t>(total, static_cast<std::uint64_t>(SENTINEL)));
        }

        inline auto checked_total_cells(const std::array<std::size_t, 3> &gw) noexcept
            -> std::optional<std::size_t>
        {
            std::uint64_t n = 1;
            for (std::size_t k = 0; k < 3; ++k)
            {
                if (gw[k] > 0 and n > std::numeric_limits<std::uint64_t>::max() / gw[k])
                {
                    return std::nullopt;
                }
                n *= gw[k];
            }
            return static_cast<std::size_t>(n);
        }

        inline auto max_voxels(const std::array<std::size_t, 3> &gw, std::size_t n_points) noexcept
            -> std::size_t
        {
            const auto cells = checked_total_cells(gw);
            return cells ? std::min(*cells, n_points) : n_points;
        }

        template <typename AssignFn>
        inline void assign_points(
            std::vector<std::uint32_t> &tables,
            const std::vector<Point> &points,
            const Point &lo,
            const std::array<float, 3> &scale,
            const std::array<std::size_t, 3> &gw,
            AssignFn &&assign)
        {
            const auto total_cells_opt = checked_total_cells(gw);
            const bool empty_root =
                tables.size() == gw[0] and
                std::all_of(tables.begin(), tables.end(), [](std::uint32_t t) { return t == SENTINEL; });
            const bool use_flat =
                empty_root and total_cells_opt.has_value() and
                (*total_cells_opt <= FLAT_ARRAY_CELLS_PER_POINT * std::max<std::size_t>(1, points.size()));

            if (not use_flat)
            {
                const std::size_t reserve_extra = subtable_capacity_bound(gw, points.size());
                if (reserve_extra <= 64U * 1024U * 1024U)
                {
                    tables.reserve(tables.size() + reserve_extra);
                }
                for (const auto &p : points)
                {
                    const std::size_t leaf_slot =
                        get_leaf(tables, gw, point_to_grid_coords(p, lo, scale, gw));
                    assign(p, tables[leaf_slot]);
                }
                return;
            }

            // Small grid fast path: single flat lookup per point, then populate sparse hierarchy once
            // per occupied voxel in first-encounter order (matching mvtable::grid::assign_points).
            const std::size_t n_cells = *total_cells_opt;
            const std::size_t stride_y = gw[2];
            const std::size_t stride_x = gw[1] * gw[2];

            std::vector<std::uint32_t> cell_slots(n_cells, SENTINEL);
            std::vector<std::array<std::size_t, 3>> new_cells;
            new_cells.reserve(max_voxels(gw, points.size()));

            for (const auto &p : points)
            {
                const auto coords = point_to_grid_coords(p, lo, scale, gw);
                const std::size_t flat = coords[0] * stride_x + coords[1] * stride_y + coords[2];
                std::uint32_t &slot = cell_slots[flat];
                if (slot == SENTINEL)
                {
                    new_cells.push_back(coords);
                }
                assign(p, slot);
            }

            const std::size_t reserve_extra = subtable_capacity_bound(gw, new_cells.size());
            if (reserve_extra <= 64U * 1024U * 1024U)
            {
                tables.reserve(tables.size() + reserve_extra);
            }
            for (const auto &coords : new_cells)
            {
                const std::size_t leaf_slot = get_leaf(tables, gw, coords);
                const std::size_t flat = coords[0] * stride_x + coords[1] * stride_y + coords[2];
                tables[leaf_slot] = cell_slots[flat];
            }
        }

        // SIMD-accelerated SoA point scan within a single voxel.
        inline auto scan_soa_simd(
            const float *x_ptr,
            const float *y_ptr,
            const float *z_ptr,
            std::size_t count,
            const Point &center,
            float rsq) noexcept -> bool
        {
            using FVec = FloatVector<>;
            constexpr std::size_t W = FVec::num_scalars;

            std::size_t i = 0;
            if (count >= W)
            {
                const FVec cx = FVec::fill(center[0]);
                const FVec cy = FVec::fill(center[1]);
                const FVec cz = FVec::fill(center[2]);
                const FVec rsq_v = FVec::fill(rsq);
                for (; i + W <= count; i += W)
                {
                    const FVec dx = FVec(x_ptr + i, false) - cx;
                    const FVec dy = FVec(y_ptr + i, false) - cy;
                    const FVec dz = FVec(z_ptr + i, false) - cz;
                    const FVec dsq = dx * dx + dy * dy + dz * dz;
                    if (dsq.test_any_less_equal(rsq_v))
                    {
                        return true;
                    }
                }
            }

            const float cx = center[0];
            const float cy = center[1];
            const float cz = center[2];
            for (; i < count; ++i)
            {
                const float dx = x_ptr[i] - cx;
                const float dy = y_ptr[i] - cy;
                const float dz = z_ptr[i] - cz;
                if (dx * dx + dy * dy + dz * dz <= rsq)
                {
                    return true;
                }
            }
            return false;
        }

        // Vectorized global AABB cull returning bitmask of lanes that could intersect global_aabb,
        // and writing safe_rsq (-1.F for inactive lanes so all-lane SIMD checks never false-trigger).
        template <typename FVecT>
        inline auto global_aabb_cull(
            const Aabb3 &aabb,
            const std::array<FVecT, 3> &centers,
            const FVecT &r,
            const FVecT &rsq,
            FVecT &safe_rsq) noexcept -> unsigned int
        {
            const auto d0 = centers[0] - centers[0].clamp(FVecT::fill(aabb.lo[0]), FVecT::fill(aabb.hi[0]));
            const auto d1 = centers[1] - centers[1].clamp(FVecT::fill(aabb.lo[1]), FVecT::fill(aabb.hi[1]));
            const auto d2 = centers[2] - centers[2].clamp(FVecT::fill(aabb.lo[2]), FVecT::fill(aabb.hi[2]));
            const auto distsq = d0 * d0 + d1 * d1 + d2 * d2;
            const auto inbounds = (r >= 0.F) & (distsq <= rsq);
            safe_rsq = FVecT::fill(-1.F).blend(rsq, inbounds);
            return inbounds.bitmask();
        }

        template <typename FVecT>
        inline auto global_aabb_cull_mask(
            const Aabb3 &aabb,
            const std::array<FVecT, 3> &centers,
            const FVecT &r,
            const FVecT &rsq) noexcept -> unsigned int
        {
            FVecT unused;
            return global_aabb_cull(aabb, centers, r, rsq, unused);
        }

        // Test one occupied voxel against ALL SIMD lanes simultaneously (100% full SIMD utilization
        // even for voxels containing 1..7 points, with automatic fallback to point-parallel SIMD
        // when only a single lane touches a dense voxel).
        template <typename FVecT>
        inline auto check_voxel_batch_simd(
            const Aabb3 &aabb,
            const float *x_ptr,
            const float *y_ptr,
            const float *z_ptr,
            std::size_t count,
            const std::array<FVecT, 3> &centers,
            const FVecT &safe_rsq) noexcept -> bool
        {
            const auto d0 = centers[0] - centers[0].clamp(FVecT::fill(aabb.lo[0]), FVecT::fill(aabb.hi[0]));
            const auto d1 = centers[1] - centers[1].clamp(FVecT::fill(aabb.lo[1]), FVecT::fill(aabb.hi[1]));
            const auto d2 = centers[2] - centers[2].clamp(FVecT::fill(aabb.lo[2]), FVecT::fill(aabb.hi[2]));
            const auto hit_mask_v = (d0 * d0 + d1 * d1 + d2 * d2) <= safe_rsq;
            const unsigned int hit_mask = hit_mask_v.bitmask();
            if (hit_mask == 0)
            {
                return false;
            }

            // If only 1 lane touches a dense voxel, scanning 8 points at a time against that 1 lane
            // is faster than broadcasting each point across 8 lanes.
            if (count > 16 and (hit_mask & (hit_mask - 1)) == 0)
            {
                const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(hit_mask));
                const Point c{centers[0].element(lane), centers[1].element(lane), centers[2].element(lane)};
                const float rsq_lane = safe_rsq.element(lane);
                return scan_soa_simd(x_ptr, y_ptr, z_ptr, count, c, rsq_lane);
            }

            for (std::size_t i = 0; i < count; ++i)
            {
                const FVecT dx = centers[0] - x_ptr[i];
                const FVecT dy = centers[1] - y_ptr[i];
                const FVecT dz = centers[2] - z_ptr[i];
                if ((dx * dx + dy * dy + dz * dz).test_any_less_equal(safe_rsq))
                {
                    return true;
                }
            }
            return false;
        }

        // Compute the union voxel bounding box across active SIMD lanes.
        template <typename FVecT>
        inline void compute_batch_voxel_bounds(
            const std::array<FVecT, 3> &centers,
            const FVecT &r,
            const Point &lo,
            const std::array<float, 3> &scale,
            const std::array<std::uint32_t, 3> &grid_width,
            unsigned int active,
            std::array<int, FVecT::num_scalars_rounded> &bx0,
            std::array<int, FVecT::num_scalars_rounded> &bx1,
            std::array<int, FVecT::num_scalars_rounded> &by0,
            std::array<int, FVecT::num_scalars_rounded> &by1,
            std::array<int, FVecT::num_scalars_rounded> &bz0,
            std::array<int, FVecT::num_scalars_rounded> &bz1,
            int &ux_min,
            int &ux_max,
            int &uy_min,
            int &uy_max,
            int &uz_min,
            int &uz_max,
            std::size_t &n_active) noexcept
        {
            using IVecT = IntVector<FVecT::num_scalars_per_row, FVecT::num_rows>;
            const float gx_max = static_cast<float>(grid_width[0] - 1);
            const float gy_max = static_cast<float>(grid_width[1] - 1);
            const float gz_max = static_cast<float>(grid_width[2] - 1);

            const FVecT vx_c = (centers[0] - FVecT::fill(lo[0])) * FVecT::fill(scale[0]);
            const FVecT vy_c = (centers[1] - FVecT::fill(lo[1])) * FVecT::fill(scale[1]);
            const FVecT vz_c = (centers[2] - FVecT::fill(lo[2])) * FVecT::fill(scale[2]);

            const FVecT rx = r * FVecT::fill(scale[0]) + FVecT::fill(GRID_EPS);
            const FVecT ry = r * FVecT::fill(scale[1]) + FVecT::fill(GRID_EPS);
            const FVecT rz = r * FVecT::fill(scale[2]) + FVecT::fill(GRID_EPS);

            bx0 = (vx_c - rx).clamp(0.F, gx_max).floor().template to<IVecT>().to_array();
            bx1 = (vx_c + rx).clamp(0.F, gx_max).floor().template to<IVecT>().to_array();
            by0 = (vy_c - ry).clamp(0.F, gy_max).floor().template to<IVecT>().to_array();
            by1 = (vy_c + ry).clamp(0.F, gy_max).floor().template to<IVecT>().to_array();
            bz0 = (vz_c - rz).clamp(0.F, gz_max).floor().template to<IVecT>().to_array();
            bz1 = (vz_c + rz).clamp(0.F, gz_max).floor().template to<IVecT>().to_array();

            unsigned int m = active;
            const unsigned int first = static_cast<unsigned int>(__builtin_ctz(m));
            m &= m - 1;
            ux_min = bx0[first];
            ux_max = bx1[first];
            uy_min = by0[first];
            uy_max = by1[first];
            uz_min = bz0[first];
            uz_max = bz1[first];
            n_active = 1;
            while (m != 0)
            {
                const unsigned int l = static_cast<unsigned int>(__builtin_ctz(m));
                m &= m - 1;
                ux_min = std::min(ux_min, bx0[l]);
                ux_max = std::max(ux_max, bx1[l]);
                uy_min = std::min(uy_min, by0[l]);
                uy_max = std::max(uy_max, by1[l]);
                uz_min = std::min(uz_min, bz0[l]);
                uz_max = std::max(uz_max, bz1[l]);
                ++n_active;
            }
        }
    }  // namespace mvt_detail

    /**
     * Immutable Multilevel Voxel Table (MVT) for point cloud collision checking.
     *
     * C++ port of claytonwramsey/mvtable::Mvt (based on Chen & Yeh, ICRA 2026):
     * - Three-level sparse table pool (X -> Y -> Z -> voxel index) using uint32_t offsets.
     * - Flat voxel metadata array (tight per-voxel AABB + pool offset + point count).
     * - Flat contiguous struct-of-arrays (SoA) point coordinate pool.
     * - Shared immutable storage so Environment<float> -> Environment<FloatVector<rake>> is O(1).
     */
    struct MVT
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
            float r_point = 0.F;
            float voxel_width = 0.F;
            mvt_detail::Aabb3 global_aabb = mvt_detail::Aabb3::empty();
            std::vector<std::uint32_t> tables;
            std::vector<Voxel> voxels;
            std::vector<float> points;
            std::size_t num_points = 0;
        };

        std::shared_ptr<const Storage> data;
        std::string name;

        MVT() = default;

        MVT(const std::vector<Point> &points, float voxel_width, float r_point = 0.F)
        {
            if (not mvt_detail::finite_bits(voxel_width) or voxel_width <= 0.F)
            {
                throw std::invalid_argument("MVT voxel_width must be finite and positive");
            }
            if (not mvt_detail::finite_bits(r_point))
            {
                throw std::invalid_argument("MVT r_point must be finite");
            }
            for (const auto &p : points)
            {
                if (not mvt_detail::all_finite(p))
                {
                    throw std::invalid_argument("MVT points must all be finite");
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

            struct VoxelBuild
            {
                mvt_detail::Aabb3 aabb;
                std::size_t count;
                std::size_t cursor;
            };

            s->tables.assign(gw[0], mvt_detail::SENTINEL);
            std::vector<std::uint32_t> point_voxel;
            point_voxel.reserve(points.size());
            std::vector<VoxelBuild> builds;
            builds.reserve(mvt_detail::max_voxels(gw, points.size()));

            mvt_detail::assign_points(
                s->tables,
                points,
                s->global_aabb.lo,
                s->scale,
                gw,
                [&](const Point &p, std::uint32_t &slot)
                {
                    if (slot == mvt_detail::SENTINEL)
                    {
                        if (builds.size() >= static_cast<std::size_t>(mvt_detail::SENTINEL))
                        {
                            throw std::overflow_error("MVT voxel count exceeds uint32_t");
                        }
                        slot = static_cast<std::uint32_t>(builds.size());
                        builds.push_back(VoxelBuild{mvt_detail::Aabb3::empty(), 0, 0});
                    }
                    auto &b = builds[slot];
                    ++b.count;
                    b.aabb.insert(p);
                    point_voxel.push_back(slot);
                });

            std::size_t total_floats = 0;
            for (auto &b : builds)
            {
                b.cursor = total_floats;
                total_floats += b.count * 3;
            }
            if (total_floats >= static_cast<std::size_t>(mvt_detail::SENTINEL))
            {
                throw std::overflow_error("MVT point coordinate pool exceeds uint32_t offset space");
            }
            s->points.resize(total_floats);

            for (std::size_t i = 0; i < points.size(); ++i)
            {
                auto &b = builds[point_voxel[i]];
                const std::size_t c = b.cursor;
                const std::size_t n = b.count;
                s->points[c] = points[i][0];
                s->points[c + n] = points[i][1];
                s->points[c + 2 * n] = points[i][2];
                ++b.cursor;
            }

            s->voxels.reserve(builds.size());
            for (const auto &b : builds)
            {
                const std::size_t offset = b.cursor - b.count;
                s->voxels.push_back(
                    Voxel{b.aabb, static_cast<std::uint32_t>(offset), static_cast<std::uint32_t>(b.count)});
            }

            s->tables.shrink_to_fit();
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
            return search_block(s, center, r, rsq);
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

            if constexpr (FVecT::num_vectors == 1)
            {
                // Single active lane fast path: skip vectorized bound extraction overhead.
                if ((active & (active - 1)) == 0)
                {
                    const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(active));
                    const Point c{
                        centers[0].element(lane), centers[1].element(lane), centers[2].element(lane)};
                    const float rl = r.element(lane);
                    return search_block(s, c, rl, rl * rl);
                }

                std::array<int, FVecT::num_scalars_rounded> bx0{}, bx1{}, by0{}, by1{}, bz0{}, bz1{};
                int ux0, ux1, uy0, uy1, uz0, uz1;
                std::size_t n_active = 0;
                mvt_detail::compute_batch_voxel_bounds(
                    centers,
                    r,
                    s.global_aabb.lo,
                    s.scale,
                    s.grid_width,
                    active,
                    bx0,
                    bx1,
                    by0,
                    by1,
                    bz0,
                    bz1,
                    ux0,
                    ux1,
                    uy0,
                    uy1,
                    uz0,
                    uz1,
                    n_active);

                const std::size_t union_vol = static_cast<std::size_t>(ux1 - ux0 + 1) *
                                              static_cast<std::size_t>(uy1 - uy0 + 1) *
                                              static_cast<std::size_t>(uz1 - uz0 + 1);

                // Batch-coherent path (VAMP raked motion checks): traverse the union block ONCE and
                // test every occupied voxel against ALL SIMD spheres in parallel!
                if (union_vol <= 27)
                {
                    const std::uint32_t *tables = s.tables.data();
                    const Voxel *voxels = s.voxels.data();
                    const float *pts = s.points.data();
                    for (int vx = ux0; vx <= ux1; ++vx)
                    {
                        const std::uint32_t y_off = tables[vx];
                        if (y_off == mvt_detail::SENTINEL)
                        {
                            continue;
                        }
                        const std::uint32_t *y_tbl = tables + y_off;
                        for (int vy = uy0; vy <= uy1; ++vy)
                        {
                            const std::uint32_t z_off = y_tbl[vy];
                            if (z_off == mvt_detail::SENTINEL)
                            {
                                continue;
                            }
                            const std::uint32_t *z_tbl = tables + z_off;
                            for (int vz = uz0; vz <= uz1; ++vz)
                            {
                                const std::uint32_t vidx = z_tbl[vz];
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

                // Scattered batch fallback using already-computed vectorized bounds.
                const auto cx = centers[0].to_array();
                const auto cy = centers[1].to_array();
                const auto cz = centers[2].to_array();
                const auto rsq_arr = rsq.to_array();
                const std::uint32_t *tables = s.tables.data();
                const Voxel *voxels = s.voxels.data();
                const float *pts = s.points.data();

                while (active != 0)
                {
                    const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(active));
                    active &= active - 1;
                    const Point c{cx[lane], cy[lane], cz[lane]};
                    const float rsq_l = rsq_arr[lane];
                    for (int vx = bx0[lane]; vx <= bx1[lane]; ++vx)
                    {
                        const std::uint32_t y_off = tables[vx];
                        if (y_off == mvt_detail::SENTINEL)
                        {
                            continue;
                        }
                        const std::uint32_t *y_tbl = tables + y_off;
                        for (int vy = by0[lane]; vy <= by1[lane]; ++vy)
                        {
                            const std::uint32_t z_off = y_tbl[vy];
                            if (z_off == mvt_detail::SENTINEL)
                            {
                                continue;
                            }
                            const std::uint32_t *z_tbl = tables + z_off;
                            for (int vz = bz0[lane]; vz <= bz1[lane]; ++vz)
                            {
                                const std::uint32_t vidx = z_tbl[vz];
                                if (vidx == mvt_detail::SENTINEL)
                                {
                                    continue;
                                }
                                const Voxel &voxel = voxels[vidx];
                                if (voxel.aabb.closest_distsq_to(c) <= rsq_l)
                                {
                                    const std::size_t base = voxel.offset;
                                    const std::size_t count = voxel.count;
                                    if (mvt_detail::scan_soa_simd(
                                            pts + base,
                                            pts + base + count,
                                            pts + base + 2 * count,
                                            count,
                                            c,
                                            rsq_l))
                                    {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                return false;
            }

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
                if (search_block(s, c, r_arr[lane], rsq_arr[lane]))
                {
                    return true;
                }
            }
            return false;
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
            return sizeof(*this) + sizeof(Storage) + data->tables.size() * sizeof(std::uint32_t) +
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
        search_block(const Storage &s, const Point &center, float r, float rsq) noexcept -> bool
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

            const std::size_t bx_min = mvt_detail::coord_to_grid(vx_c - rx, gx_max);
            const std::size_t bx_max = mvt_detail::coord_to_grid(vx_c + rx, gx_max);
            const std::size_t by_min = mvt_detail::coord_to_grid(vy_c - ry, gy_max);
            const std::size_t by_max = mvt_detail::coord_to_grid(vy_c + ry, gy_max);
            const std::size_t bz_min = mvt_detail::coord_to_grid(vz_c - rz, gz_max);
            const std::size_t bz_max = mvt_detail::coord_to_grid(vz_c + rz, gz_max);

            const std::uint32_t *tables = s.tables.data();
            const Voxel *voxels = s.voxels.data();
            const float *pts = s.points.data();

            for (std::size_t vx = bx_min; vx <= bx_max; ++vx)
            {
                const std::uint32_t y_off = tables[vx];
                if (y_off == mvt_detail::SENTINEL)
                {
                    continue;
                }
                const std::uint32_t *y_tbl = tables + y_off;
                for (std::size_t vy = by_min; vy <= by_max; ++vy)
                {
                    const std::uint32_t z_off = y_tbl[vy];
                    if (z_off == mvt_detail::SENTINEL)
                    {
                        continue;
                    }
                    const std::uint32_t *z_tbl = tables + z_off;
                    for (std::size_t vz = bz_min; vz <= bz_max; ++vz)
                    {
                        const std::uint32_t vidx = z_tbl[vz];
                        if (vidx == mvt_detail::SENTINEL)
                        {
                            continue;
                        }
                        const Voxel &voxel = voxels[vidx];
                        if (voxel.aabb.closest_distsq_to(center) <= rsq)
                        {
                            const std::size_t base = voxel.offset;
                            const std::size_t count = voxel.count;
                            if (mvt_detail::scan_soa_simd(
                                    pts + base,
                                    pts + base + count,
                                    pts + base + 2 * count,
                                    count,
                                    center,
                                    rsq))
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        }
    };

    /**
     * Mutable Multilevel Voxel Table (MutableMVT) supporting incremental point insertion.
     *
     * C++ port of claytonwramsey/mvtable::MutableMvt:
     * - Same 3-level sparse table hierarchy as MVT, but growable.
     * - Each occupied voxel owns its own per-axis SoA std::vector<float> buffers.
     * - Fixed grid_lo / scale / grid_width established at construction; global_aabb grows on insert.
     * - Shared handle semantics (via shared_ptr<Storage>) so Environment<FloatVector<rake>> sees
     *   in-place inserts without copying; use clone() for an independent copy.
     */
    struct MutableMVT
    {
        using FVectorT = FloatVector<>;

        struct MutableVoxel
        {
            mvt_detail::Aabb3 aabb = mvt_detail::Aabb3::empty();
            std::array<std::vector<float>, 3> axes;

            [[nodiscard]] inline auto count() const noexcept -> std::size_t
            {
                return axes[0].size();
            }
        };

        struct Storage
        {
            std::array<std::uint32_t, 3> grid_width{0, 0, 0};
            std::array<float, 3> scale{0.F, 0.F, 0.F};
            Point grid_lo{0.F, 0.F, 0.F};
            float r_point = 0.F;
            float voxel_width = 0.F;
            mvt_detail::Aabb3 global_aabb = mvt_detail::Aabb3::empty();
            std::vector<std::uint32_t> tables;
            std::vector<MutableVoxel> voxels;
            std::size_t num_points = 0;
        };

        std::shared_ptr<Storage> data;
        std::string name;

        MutableMVT() = default;

        MutableMVT(const std::vector<Point> &points, float voxel_width, float r_point = 0.F)
        {
            if (points.empty())
            {
                throw std::invalid_argument(
                    "MutableMVT requires non-empty points; use with_workspace() for an empty grid");
            }
            if (not mvt_detail::finite_bits(voxel_width) or voxel_width <= 0.F)
            {
                throw std::invalid_argument("MutableMVT voxel_width must be finite and positive");
            }
            if (not mvt_detail::finite_bits(r_point))
            {
                throw std::invalid_argument("MutableMVT r_point must be finite");
            }
            for (const auto &p : points)
            {
                if (not mvt_detail::all_finite(p))
                {
                    throw std::invalid_argument("MutableMVT points must all be finite");
                }
            }

            const auto bbox = *mvt_detail::Aabb3::bounding_box(points);
            data = make_workspace_storage(bbox.lo, bbox.hi, voxel_width, r_point);
            insert_initialized_batch(*data, points);
        }

        [[nodiscard]] inline static auto
        with_workspace(const Point &lo, const Point &hi, float voxel_width, float r_point = 0.F) -> MutableMVT
        {
            if (not mvt_detail::all_finite(lo) or not mvt_detail::all_finite(hi))
            {
                throw std::invalid_argument("MutableMVT workspace bounds must be finite");
            }
            for (std::size_t k = 0; k < 3; ++k)
            {
                if (lo[k] > hi[k])
                {
                    throw std::invalid_argument("MutableMVT workspace requires lo <= hi");
                }
            }
            if (not mvt_detail::finite_bits(voxel_width) or voxel_width <= 0.F)
            {
                throw std::invalid_argument("MutableMVT voxel_width must be finite and positive");
            }
            if (not mvt_detail::finite_bits(r_point))
            {
                throw std::invalid_argument("MutableMVT r_point must be finite");
            }

            MutableMVT m;
            m.data = make_workspace_storage(lo, hi, voxel_width, r_point);
            return m;
        }

        [[nodiscard]] inline auto clone() const -> MutableMVT
        {
            MutableMVT copy;
            copy.name = name;
            if (data)
            {
                copy.data = std::make_shared<Storage>(*data);
            }
            return copy;
        }

        inline void insert(const Point &point)
        {
            if (not data or data->tables.empty())
            {
                throw std::logic_error("MutableMVT is uninitialized");
            }
            if (not mvt_detail::all_finite(point))
            {
                throw std::invalid_argument("MutableMVT point must be finite");
            }
            auto &s = *data;
            const std::array<std::size_t, 3> gw{s.grid_width[0], s.grid_width[1], s.grid_width[2]};
            const auto coords = mvt_detail::point_to_grid_coords(point, s.grid_lo, s.scale, gw);
            const std::size_t leaf_slot = mvt_detail::get_leaf(s.tables, gw, coords);

            std::size_t voxel_idx;
            if (s.tables[leaf_slot] == mvt_detail::SENTINEL)
            {
                if (s.voxels.size() >= static_cast<std::size_t>(mvt_detail::SENTINEL))
                {
                    throw std::overflow_error("MutableMVT voxel count exceeds uint32_t");
                }
                voxel_idx = s.voxels.size();
                s.voxels.emplace_back();
                s.tables[leaf_slot] = static_cast<std::uint32_t>(voxel_idx);
            }
            else
            {
                voxel_idx = s.tables[leaf_slot];
            }

            auto &voxel = s.voxels[voxel_idx];
            voxel.aabb.insert(point);
            voxel.axes[0].push_back(point[0]);
            voxel.axes[1].push_back(point[1]);
            voxel.axes[2].push_back(point[2]);
            s.global_aabb.insert(point);
            ++s.num_points;
        }

        inline void insert_points(const std::vector<Point> &points)
        {
            if (not data or data->tables.empty())
            {
                throw std::logic_error("MutableMVT is uninitialized");
            }
            for (const auto &p : points)
            {
                if (not mvt_detail::all_finite(p))
                {
                    throw std::invalid_argument("MutableMVT points must all be finite");
                }
            }
            if (not points.empty())
            {
                insert_initialized_batch(*data, points);
            }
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
            return search_block(s, center, r, rsq);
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

            if constexpr (FVecT::num_vectors == 1)
            {
                if ((active & (active - 1)) == 0)
                {
                    const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(active));
                    const Point c{
                        centers[0].element(lane), centers[1].element(lane), centers[2].element(lane)};
                    const float rl = r.element(lane);
                    return search_block(s, c, rl, rl * rl);
                }

                std::array<int, FVecT::num_scalars_rounded> bx0{}, bx1{}, by0{}, by1{}, bz0{}, bz1{};
                int ux0, ux1, uy0, uy1, uz0, uz1;
                std::size_t n_active = 0;
                mvt_detail::compute_batch_voxel_bounds(
                    centers,
                    r,
                    s.grid_lo,
                    s.scale,
                    s.grid_width,
                    active,
                    bx0,
                    bx1,
                    by0,
                    by1,
                    bz0,
                    bz1,
                    ux0,
                    ux1,
                    uy0,
                    uy1,
                    uz0,
                    uz1,
                    n_active);

                const std::size_t union_vol = static_cast<std::size_t>(ux1 - ux0 + 1) *
                                              static_cast<std::size_t>(uy1 - uy0 + 1) *
                                              static_cast<std::size_t>(uz1 - uz0 + 1);

                if (union_vol <= 27)
                {
                    const std::uint32_t *tbl = s.tables.data();
                    const MutableVoxel *vox = s.voxels.data();
                    for (int vx = ux0; vx <= ux1; ++vx)
                    {
                        const std::uint32_t y_off = tbl[vx];
                        if (y_off == mvt_detail::SENTINEL)
                        {
                            continue;
                        }
                        const std::uint32_t *y_tbl = tbl + y_off;
                        for (int vy = uy0; vy <= uy1; ++vy)
                        {
                            const std::uint32_t z_off = y_tbl[vy];
                            if (z_off == mvt_detail::SENTINEL)
                            {
                                continue;
                            }
                            const std::uint32_t *z_tbl = tbl + z_off;
                            for (int vz = uz0; vz <= uz1; ++vz)
                            {
                                const std::uint32_t vidx = z_tbl[vz];
                                if (vidx == mvt_detail::SENTINEL)
                                {
                                    continue;
                                }
                                const MutableVoxel &voxel = vox[vidx];
                                if (mvt_detail::check_voxel_batch_simd(
                                        voxel.aabb,
                                        voxel.axes[0].data(),
                                        voxel.axes[1].data(),
                                        voxel.axes[2].data(),
                                        voxel.count(),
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

                const auto cx = centers[0].to_array();
                const auto cy = centers[1].to_array();
                const auto cz = centers[2].to_array();
                const auto rsq_arr = rsq.to_array();
                const std::uint32_t *tbl = s.tables.data();
                const MutableVoxel *vox = s.voxels.data();

                while (active != 0)
                {
                    const unsigned int lane = static_cast<unsigned int>(__builtin_ctz(active));
                    active &= active - 1;
                    const Point c{cx[lane], cy[lane], cz[lane]};
                    const float rsq_l = rsq_arr[lane];
                    for (int vx = bx0[lane]; vx <= bx1[lane]; ++vx)
                    {
                        const std::uint32_t y_off = tbl[vx];
                        if (y_off == mvt_detail::SENTINEL)
                        {
                            continue;
                        }
                        const std::uint32_t *y_tbl = tbl + y_off;
                        for (int vy = by0[lane]; vy <= by1[lane]; ++vy)
                        {
                            const std::uint32_t z_off = y_tbl[vy];
                            if (z_off == mvt_detail::SENTINEL)
                            {
                                continue;
                            }
                            const std::uint32_t *z_tbl = tbl + z_off;
                            for (int vz = bz0[lane]; vz <= bz1[lane]; ++vz)
                            {
                                const std::uint32_t vidx = z_tbl[vz];
                                if (vidx == mvt_detail::SENTINEL)
                                {
                                    continue;
                                }
                                const MutableVoxel &voxel = vox[vidx];
                                if (voxel.aabb.closest_distsq_to(c) <= rsq_l)
                                {
                                    if (mvt_detail::scan_soa_simd(
                                            voxel.axes[0].data(),
                                            voxel.axes[1].data(),
                                            voxel.axes[2].data(),
                                            voxel.count(),
                                            c,
                                            rsq_l))
                                    {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                return false;
            }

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
                if (search_block(s, c, r_arr[lane], rsq_arr[lane]))
                {
                    return true;
                }
            }
            return false;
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
            std::size_t total = sizeof(*this) + sizeof(Storage) +
                                data->tables.capacity() * sizeof(std::uint32_t) +
                                data->voxels.capacity() * sizeof(MutableVoxel);
            for (const auto &v : data->voxels)
            {
                total += (v.axes[0].capacity() + v.axes[1].capacity() + v.axes[2].capacity()) * sizeof(float);
            }
            return total;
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
                const std::size_t n = v.count();
                for (std::size_t i = 0; i < n; ++i)
                {
                    out.push_back(Point{v.axes[0][i], v.axes[1][i], v.axes[2][i]});
                }
            }
            return out;
        }

    private:
        inline static auto
        make_workspace_storage(const Point &lo, const Point &hi, float voxel_width, float r_point)
            -> std::shared_ptr<Storage>
        {
            auto s = std::make_shared<Storage>();
            std::array<std::size_t, 3> gw{};
            mvt_detail::Aabb3 box{lo, hi};
            mvt_detail::size_grid(box, voxel_width, gw, s->grid_width, s->scale);
            s->grid_lo = lo;
            s->r_point = r_point;
            s->voxel_width = voxel_width;
            s->global_aabb = mvt_detail::Aabb3::empty();
            s->tables.assign(gw[0], mvt_detail::SENTINEL);
            return s;
        }

        inline static void insert_initialized_batch(Storage &s, const std::vector<Point> &points)
        {
            const std::array<std::size_t, 3> gw{s.grid_width[0], s.grid_width[1], s.grid_width[2]};
            std::vector<std::uint32_t> point_voxel;
            point_voxel.reserve(points.size());
            std::vector<std::size_t> additional(s.voxels.size(), 0);

            mvt_detail::assign_points(
                s.tables,
                points,
                s.grid_lo,
                s.scale,
                gw,
                [&](const Point &, std::uint32_t &slot)
                {
                    if (slot == mvt_detail::SENTINEL)
                    {
                        if (s.voxels.size() >= static_cast<std::size_t>(mvt_detail::SENTINEL))
                        {
                            throw std::overflow_error("MutableMVT voxel count exceeds uint32_t");
                        }
                        slot = static_cast<std::uint32_t>(s.voxels.size());
                        s.voxels.emplace_back();
                        additional.push_back(0);
                    }
                    ++additional[slot];
                    point_voxel.push_back(slot);
                });

            for (std::size_t i = 0; i < s.voxels.size(); ++i)
            {
                if (additional[i] > 0)
                {
                    const std::size_t target = s.voxels[i].count() + additional[i];
                    s.voxels[i].axes[0].reserve(target);
                    s.voxels[i].axes[1].reserve(target);
                    s.voxels[i].axes[2].reserve(target);
                }
            }

            for (std::size_t i = 0; i < points.size(); ++i)
            {
                const auto &p = points[i];
                auto &v = s.voxels[point_voxel[i]];
                v.aabb.insert(p);
                v.axes[0].push_back(p[0]);
                v.axes[1].push_back(p[1]);
                v.axes[2].push_back(p[2]);
                s.global_aabb.insert(p);
            }
            s.num_points += points.size();
        }

        [[nodiscard]] inline static auto
        search_block(const Storage &s, const Point &center, float r, float rsq) noexcept -> bool
        {
            const std::size_t gx_max = s.grid_width[0] - 1;
            const std::size_t gy_max = s.grid_width[1] - 1;
            const std::size_t gz_max = s.grid_width[2] - 1;

            const float vx_c = (center[0] - s.grid_lo[0]) * s.scale[0];
            const float vy_c = (center[1] - s.grid_lo[1]) * s.scale[1];
            const float vz_c = (center[2] - s.grid_lo[2]) * s.scale[2];

            const float rx = r * s.scale[0] + mvt_detail::GRID_EPS;
            const float ry = r * s.scale[1] + mvt_detail::GRID_EPS;
            const float rz = r * s.scale[2] + mvt_detail::GRID_EPS;

            const std::size_t bx_min = mvt_detail::coord_to_grid(vx_c - rx, gx_max);
            const std::size_t bx_max = mvt_detail::coord_to_grid(vx_c + rx, gx_max);
            const std::size_t by_min = mvt_detail::coord_to_grid(vy_c - ry, gy_max);
            const std::size_t by_max = mvt_detail::coord_to_grid(vy_c + ry, gy_max);
            const std::size_t bz_min = mvt_detail::coord_to_grid(vz_c - rz, gz_max);
            const std::size_t bz_max = mvt_detail::coord_to_grid(vz_c + rz, gz_max);

            const std::uint32_t *tbl = s.tables.data();
            const MutableVoxel *vox = s.voxels.data();

            for (std::size_t vx = bx_min; vx <= bx_max; ++vx)
            {
                const std::uint32_t y_off = tbl[vx];
                if (y_off == mvt_detail::SENTINEL)
                {
                    continue;
                }
                const std::uint32_t *y_tbl = tbl + y_off;
                for (std::size_t vy = by_min; vy <= by_max; ++vy)
                {
                    const std::uint32_t z_off = y_tbl[vy];
                    if (z_off == mvt_detail::SENTINEL)
                    {
                        continue;
                    }
                    const std::uint32_t *z_tbl = tbl + z_off;
                    for (std::size_t vz = bz_min; vz <= bz_max; ++vz)
                    {
                        const std::uint32_t vidx = z_tbl[vz];
                        if (vidx == mvt_detail::SENTINEL)
                        {
                            continue;
                        }
                        const MutableVoxel &voxel = vox[vidx];
                        if (voxel.aabb.closest_distsq_to(center) <= rsq)
                        {
                            if (mvt_detail::scan_soa_simd(
                                    voxel.axes[0].data(),
                                    voxel.axes[1].data(),
                                    voxel.axes[2].data(),
                                    voxel.count(),
                                    center,
                                    rsq))
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            return false;
        }
    };
}  // namespace vamp::collision
