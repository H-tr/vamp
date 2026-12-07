#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <vamp/collision/math.hh>
#include <vamp/collision/mvt.hh>

namespace vamp::collision
{
    namespace centervox_detail
    {
        struct CellKey
        {
            std::int32_t x;
            std::int32_t y;
            std::int32_t z;

            inline auto operator==(const CellKey &other) const noexcept -> bool
            {
                return x == other.x and y == other.y and z == other.z;
            }
        };

        struct CellKeyHash
        {
            inline auto operator()(const CellKey &k) const noexcept -> std::size_t
            {
                // SplitMix-inspired spatial hash for 3D voxel coordinates.
                std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.x)) * 73856093ULL;
                h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.y)) * 19349663ULL;
                h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.z)) * 83492791ULL;
                h ^= h >> 33;
                h *= 0xff51afd7ed558ccdULL;
                h ^= h >> 33;
                return static_cast<std::size_t>(h);
            }
        };

        struct VoxelEntry
        {
            Point point;
            float dist_sq;
        };
    }  // namespace centervox_detail

    /**
     * Center-Selective Voxel Filter (from VCC / Chen & Yeh ICRA 2026 and claytonwramsey/mvtable).
     *
     * Downsamples a point cloud to at most one point per cubic voxel of edge length ``voxel_size``,
     * keeping the point closest to each occupied voxel's geometric center.
     *
     * Uses an O(N) flat array fast path when the voxelized bounding box fits within
     * 8 * n_points cells, and falls back to a hash map for arbitrarily sparse/large clouds
     * (avoiding fixed-pool overflows).
     */
    template <typename PointcloudT>
    inline auto filter_pointcloud_centervox(
        const PointcloudT &pc,
        float voxel_size,
        float max_range = 0.F,
        Point origin = {0.F, 0.F, 0.F},
        Point workspace_min = {0.F, 0.F, 0.F},
        Point workspace_max = {0.F, 0.F, 0.F},
        bool cull = false) -> std::vector<Point>
    {
        if (not mvt_detail::finite_bits(voxel_size) or voxel_size <= 0.F)
        {
            throw std::invalid_argument("filter_pointcloud_centervox voxel_size must be finite and positive");
        }

        const std::size_t n = pc.shape(0);
        if (n == 0)
        {
            return {};
        }

        const float sqrange = max_range * max_range;
        const float inv_voxel = 1.F / voxel_size;

        // First pass: optional culling + compute AABB of surviving points.
        std::vector<Point> kept;
        kept.reserve(n);
        mvt_detail::Aabb3 aabb = mvt_detail::Aabb3::empty();
        for (std::size_t i = 0; i < n; ++i)
        {
            const Point p{pc(i, 0), pc(i, 1), pc(i, 2)};
            if (cull)
            {
                if (not(sql2_3(p[0], p[1], p[2], origin[0], origin[1], origin[2]) < sqrange and
                        workspace_min[0] <= p[0] and p[0] <= workspace_max[0] and workspace_min[1] <= p[1] and
                        p[1] <= workspace_max[1] and workspace_min[2] <= p[2] and p[2] <= workspace_max[2]))
                {
                    continue;
                }
            }
            kept.push_back(p);
            aabb.insert(p);
        }

        if (kept.empty())
        {
            return {};
        }

        // Check if flat array fast path applies.
        std::array<std::size_t, 3> dims{};
        bool flat_ok = true;
        std::uint64_t total_cells = 1;
        for (std::size_t k = 0; k < 3; ++k)
        {
            const double span = static_cast<double>(aabb.hi[k] - aabb.lo[k]) * static_cast<double>(inv_voxel);
            if (span > 1e7)
            {
                flat_ok = false;
                break;
            }
            dims[k] = static_cast<std::size_t>(std::floor(span)) + 1;
            if (dims[k] > 0 and total_cells > (std::numeric_limits<std::uint64_t>::max() / dims[k]))
            {
                flat_ok = false;
                break;
            }
            total_cells *= dims[k];
        }

        const std::uint64_t max_flat = std::min<std::uint64_t>(8ULL * kept.size(), 16ULL * 1024ULL * 1024ULL);
        if (flat_ok and total_cells <= max_flat)
        {
            const std::size_t stride_y = dims[2];
            const std::size_t stride_x = dims[1] * dims[2];
            std::vector<std::uint32_t> slot_to_out(
                static_cast<std::size_t>(total_cells), mvt_detail::SENTINEL);
            std::vector<Point> out;
            std::vector<float> best_dsq;
            out.reserve(kept.size());
            best_dsq.reserve(kept.size());

            for (const auto &p : kept)
            {
                const std::size_t ix =
                    mvt_detail::coord_to_grid((p[0] - aabb.lo[0]) * inv_voxel, dims[0] - 1);
                const std::size_t iy =
                    mvt_detail::coord_to_grid((p[1] - aabb.lo[1]) * inv_voxel, dims[1] - 1);
                const std::size_t iz =
                    mvt_detail::coord_to_grid((p[2] - aabb.lo[2]) * inv_voxel, dims[2] - 1);

                const float cx = aabb.lo[0] + (static_cast<float>(ix) + 0.5F) * voxel_size;
                const float cy = aabb.lo[1] + (static_cast<float>(iy) + 0.5F) * voxel_size;
                const float cz = aabb.lo[2] + (static_cast<float>(iz) + 0.5F) * voxel_size;
                const float dx = p[0] - cx;
                const float dy = p[1] - cy;
                const float dz = p[2] - cz;
                const float dsq = dx * dx + dy * dy + dz * dz;

                const std::size_t flat = ix * stride_x + iy * stride_y + iz;
                std::uint32_t &slot = slot_to_out[flat];
                if (slot == mvt_detail::SENTINEL)
                {
                    slot = static_cast<std::uint32_t>(out.size());
                    out.push_back(p);
                    best_dsq.push_back(dsq);
                }
                else if (dsq < best_dsq[slot])
                {
                    out[slot] = p;
                    best_dsq[slot] = dsq;
                }
            }
            return out;
        }

        // Sparse hash map fallback.
        std::unordered_map<
            centervox_detail::CellKey,
            centervox_detail::VoxelEntry,
            centervox_detail::CellKeyHash>
            map;
        map.reserve(kept.size());

        for (const auto &p : kept)
        {
            const auto ix = static_cast<std::int32_t>(std::floor((p[0] - aabb.lo[0]) * inv_voxel));
            const auto iy = static_cast<std::int32_t>(std::floor((p[1] - aabb.lo[1]) * inv_voxel));
            const auto iz = static_cast<std::int32_t>(std::floor((p[2] - aabb.lo[2]) * inv_voxel));
            const float cx = aabb.lo[0] + (static_cast<float>(ix) + 0.5F) * voxel_size;
            const float cy = aabb.lo[1] + (static_cast<float>(iy) + 0.5F) * voxel_size;
            const float cz = aabb.lo[2] + (static_cast<float>(iz) + 0.5F) * voxel_size;
            const float dx = p[0] - cx;
            const float dy = p[1] - cy;
            const float dz = p[2] - cz;
            const float dsq = dx * dx + dy * dy + dz * dz;

            const centervox_detail::CellKey key{ix, iy, iz};
            auto it = map.find(key);
            if (it == map.end())
            {
                map.emplace(key, centervox_detail::VoxelEntry{p, dsq});
            }
            else if (dsq < it->second.dist_sq)
            {
                it->second.point = p;
                it->second.dist_sq = dsq;
            }
        }

        std::vector<Point> out;
        out.reserve(map.size());
        for (const auto &kv : map)
        {
            out.push_back(kv.second.point);
        }
        return out;
    }

    template <>
    inline auto filter_pointcloud_centervox(
        const std::vector<Point> &pc,
        float voxel_size,
        float max_range,
        Point origin,
        Point workspace_min,
        Point workspace_max,
        bool cull) -> std::vector<Point>
    {
        struct PointcloudWrapper
        {
            inline auto shape(std::size_t dim) const noexcept -> std::size_t
            {
                return dim == 0 ? pc.size() : (dim == 1 ? 3 : 0);
            }

            inline auto operator()(std::size_t i, std::size_t j) const noexcept -> float
            {
                return pc[i][j];
            }

            const std::vector<Point> &pc;
        };

        return filter_pointcloud_centervox(
            PointcloudWrapper{pc}, voxel_size, max_range, origin, workspace_min, workspace_max, cull);
    }
}  // namespace vamp::collision
