#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <vamp/collision/mvt.hh>

namespace vamp::collision
{
    /**
     * Dense bit-packed 3D Voxel Occupancy Map with 4x4x4 hierarchical coarse mipmap.
     *
     * Geometry:
     *   Voxel (ix, iy, iz) is the axis-aligned box
     *   [ox + ix*sx, ox + (ix+1)*sx] x [oy + iy*sy, oy + (iy+1)*sy] x [oz + iz*sz, oz + (iz+1)*sz].
     *
     * Storage:
     *   - Fine grid: 1 bit per voxel packed along Z in uint64_t words (32x smaller than float32 ESDF).
     *   - Coarse grid: 1 bit per 4x4x4 fine block packed along Z in uint64_t words (~1/64 size) for
     *     rapid empty-space skipping on medium/large query spheres.
     *   - Tight occupied AABB (occ_aabb) for O(1) vectorized global culling.
     *   - Shared immutable storage so Environment<float> -> Environment<FloatVector<rake>> is O(1).
     *
     * Query:
     *   Exact sphere-vs-occupied-voxel-AABB collision using 64-bit bit-masked Z-chord tests (zero
     *   inner Z loop within each 64-voxel Z word!).
     */
    struct VoxelGrid
    {
        using FVectorT = FloatVector<>;

        struct Storage
        {
            Point origin{0.F, 0.F, 0.F};
            std::array<float, 3> spacing{1.F, 1.F, 1.F};
            std::array<float, 3> inv_spacing{1.F, 1.F, 1.F};
            Point upper{0.F, 0.F, 0.F};
            std::uint32_t nx = 0;
            std::uint32_t ny = 0;
            std::uint32_t nz = 0;
            std::size_t nz_words = 0;

            // 4x4x4 coarse occupancy mipmap
            std::uint32_t cnx = 0;
            std::uint32_t cny = 0;
            std::uint32_t cnz = 0;
            std::size_t cnz_words = 0;

            float r_point = 0.F;
            bool out_of_bounds_collides = false;
            std::size_t num_occupied = 0;
            mvt_detail::Aabb3 occ_aabb = mvt_detail::Aabb3::empty();

            std::vector<std::uint64_t> bits;
            std::vector<std::uint64_t> coarse_bits;
        };

        std::shared_ptr<const Storage> data;
        std::string name;

        VoxelGrid() = default;

        // Construct from a dense row-major occupancy array (Z contiguous, non-zero = occupied).
        VoxelGrid(
            const Point &origin,
            const std::array<float, 3> &spacing,
            const std::array<std::size_t, 3> &shape,
            const std::uint8_t *occupancy,
            bool out_of_bounds_collides = false,
            float r_point = 0.F)
        {
            validate_grid_params(origin, spacing, shape, r_point);
            if (occupancy == nullptr)
            {
                throw std::invalid_argument("VoxelGrid occupancy pointer cannot be null");
            }

            auto s = allocate_storage(origin, spacing, shape, out_of_bounds_collides, r_point);
            const std::size_t nx = shape[0];
            const std::size_t ny = shape[1];
            const std::size_t nz = shape[2];

            for (std::size_t ix = 0; ix < nx; ++ix)
            {
                const std::size_t cix = ix >> 2;
                const float x0 = origin[0] + static_cast<float>(ix) * spacing[0];
                const float x1 = x0 + spacing[0];
                for (std::size_t iy = 0; iy < ny; ++iy)
                {
                    const std::size_t ciy = iy >> 2;
                    const float y0 = origin[1] + static_cast<float>(iy) * spacing[1];
                    const float y1 = y0 + spacing[1];
                    const std::uint8_t *row = occupancy + (ix * ny + iy) * nz;
                    std::uint64_t *fine_col = s->bits.data() + (ix * ny + iy) * s->nz_words;
                    std::uint64_t *coarse_col = s->coarse_bits.data() + (cix * s->cny + ciy) * s->cnz_words;

                    for (std::size_t iz = 0; iz < nz; ++iz)
                    {
                        if (row[iz] != 0)
                        {
                            fine_col[iz >> 6] |= (1ULL << (iz & 63));
                            const std::size_t ciz = iz >> 2;
                            coarse_col[ciz >> 6] |= (1ULL << (ciz & 63));
                            ++s->num_occupied;

                            const float z0 = origin[2] + static_cast<float>(iz) * spacing[2];
                            const float z1 = z0 + spacing[2];
                            s->occ_aabb.insert(Point{x0, y0, z0});
                            s->occ_aabb.insert(Point{x1, y1, z1});
                        }
                    }
                }
            }

            data = std::move(s);
        }

        // Construct directly from a point cloud by voxelizing points onto a regular grid.
        [[nodiscard]] inline static auto from_pointcloud(
            const std::vector<Point> &points,
            float voxel_size,
            float r_point = 0.F,
            bool out_of_bounds_collides = false) -> VoxelGrid
        {
            if (not mvt_detail::finite_bits(voxel_size) or voxel_size <= 0.F)
            {
                throw std::invalid_argument("VoxelGrid voxel_size must be finite and positive");
            }
            if (not mvt_detail::finite_bits(r_point))
            {
                throw std::invalid_argument("VoxelGrid r_point must be finite");
            }
            for (const auto &p : points)
            {
                if (not mvt_detail::all_finite(p))
                {
                    throw std::invalid_argument("VoxelGrid points must all be finite");
                }
            }

            const auto bbox_opt = mvt_detail::Aabb3::bounding_box(points);
            if (not bbox_opt)
            {
                VoxelGrid vg;
                auto s = allocate_storage(
                    Point{0.F, 0.F, 0.F},
                    {voxel_size, voxel_size, voxel_size},
                    {1, 1, 1},
                    out_of_bounds_collides,
                    r_point);
                vg.data = std::move(s);
                return vg;
            }

            const auto &bbox = *bbox_opt;
            Point origin = bbox.lo;
            std::array<std::size_t, 3> shape{};
            for (std::size_t k = 0; k < 3; ++k)
            {
                const float extent = bbox.hi[k] - bbox.lo[k];
                shape[k] =
                    std::max<std::size_t>(1, static_cast<std::size_t>(std::floor(extent / voxel_size)) + 1);
            }

            return from_pointcloud_with_bounds(
                points, origin, {voxel_size, voxel_size, voxel_size}, shape, r_point, out_of_bounds_collides);
        }

        [[nodiscard]] inline static auto from_pointcloud_with_bounds(
            const std::vector<Point> &points,
            const Point &origin,
            const std::array<float, 3> &spacing,
            const std::array<std::size_t, 3> &shape,
            float r_point = 0.F,
            bool out_of_bounds_collides = false) -> VoxelGrid
        {
            validate_grid_params(origin, spacing, shape, r_point);
            for (const auto &p : points)
            {
                if (not mvt_detail::all_finite(p))
                {
                    throw std::invalid_argument("VoxelGrid points must all be finite");
                }
            }

            auto s = allocate_storage(origin, spacing, shape, out_of_bounds_collides, r_point);
            const std::size_t nx = shape[0];
            const std::size_t ny = shape[1];
            const std::size_t nz = shape[2];

            for (const auto &p : points)
            {
                const float ux = (p[0] - origin[0]) * s->inv_spacing[0];
                const float uy = (p[1] - origin[1]) * s->inv_spacing[1];
                const float uz = (p[2] - origin[2]) * s->inv_spacing[2];
                if (ux < 0.F or uy < 0.F or uz < 0.F)
                {
                    continue;
                }
                const std::size_t ix = static_cast<std::size_t>(ux);
                const std::size_t iy = static_cast<std::size_t>(uy);
                const std::size_t iz = static_cast<std::size_t>(uz);
                if (ix >= nx or iy >= ny or iz >= nz)
                {
                    continue;
                }

                std::uint64_t &word = s->bits[(ix * ny + iy) * s->nz_words + (iz >> 6)];
                const std::uint64_t bit = 1ULL << (iz & 63);
                if ((word & bit) == 0)
                {
                    word |= bit;
                    const std::size_t cix = ix >> 2;
                    const std::size_t ciy = iy >> 2;
                    const std::size_t ciz = iz >> 2;
                    s->coarse_bits[(cix * s->cny + ciy) * s->cnz_words + (ciz >> 6)] |= (1ULL << (ciz & 63));
                    ++s->num_occupied;

                    const float x0 = origin[0] + static_cast<float>(ix) * spacing[0];
                    const float y0 = origin[1] + static_cast<float>(iy) * spacing[1];
                    const float z0 = origin[2] + static_cast<float>(iz) * spacing[2];
                    s->occ_aabb.insert(Point{x0, y0, z0});
                    s->occ_aabb.insert(Point{x0 + spacing[0], y0 + spacing[1], z0 + spacing[2]});
                }
            }

            VoxelGrid vg;
            vg.data = std::move(s);
            return vg;
        }

        [[nodiscard]] inline auto collides(const Point &center, float radius) const noexcept -> bool
        {
            if (not data)
            {
                return false;
            }
            const auto &s = *data;
            if (s.out_of_bounds_collides)
            {
                if (center[0] - radius < s.origin[0] or center[0] + radius > s.upper[0] or
                    center[1] - radius < s.origin[1] or center[1] + radius > s.upper[1] or
                    center[2] - radius < s.origin[2] or center[2] + radius > s.upper[2])
                {
                    return true;
                }
            }
            if (s.num_occupied == 0)
            {
                return false;
            }
            const float r = radius + s.r_point;
            if (r < 0.F)
            {
                return false;
            }
            const float rsq = r * r;
            if (s.occ_aabb.closest_distsq_to(center) > rsq)
            {
                return false;
            }
            return collides_inbounds(s, center, r, rsq);
        }

        template <typename FVecT = FVectorT>
        [[nodiscard]] inline auto
        collides_simd(const std::array<FVecT, 3> &centers, FVecT radii) const noexcept -> bool
        {
            if (not data)
            {
                return false;
            }
            const auto &s = *data;

            if (s.out_of_bounds_collides)
            {
                const auto oob = (centers[0] - radii < FVecT::fill(s.origin[0])) |
                                 (centers[0] + radii > FVecT::fill(s.upper[0])) |
                                 (centers[1] - radii < FVecT::fill(s.origin[1])) |
                                 (centers[1] + radii > FVecT::fill(s.upper[1])) |
                                 (centers[2] - radii < FVecT::fill(s.origin[2])) |
                                 (centers[2] + radii > FVecT::fill(s.upper[2]));
                if (oob.any())
                {
                    return true;
                }
            }

            if (s.num_occupied == 0)
            {
                return false;
            }

            const FVecT r = radii + FVecT::fill(s.r_point);
            const FVecT rsq = r * r;
            unsigned int active = mvt_detail::global_aabb_cull_mask(s.occ_aabb, centers, r, rsq);
            if (active == 0)
            {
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
                if (collides_inbounds(s, c, r_arr[lane], rsq_arr[lane]))
                {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] inline auto is_occupied(std::size_t ix, std::size_t iy, std::size_t iz) const noexcept
            -> bool
        {
            if (not data or ix >= data->nx or iy >= data->ny or iz >= data->nz)
            {
                return false;
            }
            const std::uint64_t word = data->bits[(ix * data->ny + iy) * data->nz_words + (iz >> 6)];
            return (word & (1ULL << (iz & 63))) != 0;
        }

        [[nodiscard]] inline auto num_occupied() const noexcept -> std::size_t
        {
            return data ? data->num_occupied : 0;
        }

        [[nodiscard]] inline auto shape() const noexcept -> std::array<std::size_t, 3>
        {
            return data ? std::array<std::size_t, 3>{data->nx, data->ny, data->nz} :
                          std::array<std::size_t, 3>{0, 0, 0};
        }

        [[nodiscard]] inline auto origin() const noexcept -> Point
        {
            return data ? data->origin : Point{0.F, 0.F, 0.F};
        }

        [[nodiscard]] inline auto spacing() const noexcept -> std::array<float, 3>
        {
            return data ? data->spacing : std::array<float, 3>{0.F, 0.F, 0.F};
        }

        [[nodiscard]] inline auto memory_used() const noexcept -> std::size_t
        {
            if (not data)
            {
                return sizeof(*this);
            }
            return sizeof(*this) + sizeof(Storage) + data->bits.size() * sizeof(std::uint64_t) +
                   data->coarse_bits.size() * sizeof(std::uint64_t);
        }

    private:
        inline static void validate_grid_params(
            const Point &origin,
            const std::array<float, 3> &spacing,
            const std::array<std::size_t, 3> &shape,
            float r_point)
        {
            if (not mvt_detail::all_finite(origin) or not mvt_detail::all_finite(spacing) or
                not mvt_detail::finite_bits(r_point))
            {
                throw std::invalid_argument("VoxelGrid origin, spacing, and r_point must be finite");
            }
            if (not(spacing[0] > 0.F and spacing[1] > 0.F and spacing[2] > 0.F))
            {
                throw std::invalid_argument("VoxelGrid spacing must be positive");
            }
            if (shape[0] == 0 or shape[1] == 0 or shape[2] == 0)
            {
                throw std::invalid_argument("VoxelGrid dimensions must be >= 1");
            }
            constexpr std::size_t MAX_DIM = 1U << 20;
            if (shape[0] > MAX_DIM or shape[1] > MAX_DIM or shape[2] > MAX_DIM)
            {
                throw std::invalid_argument("VoxelGrid dimension exceeds supported range");
            }
        }

        inline static auto allocate_storage(
            const Point &origin,
            const std::array<float, 3> &spacing,
            const std::array<std::size_t, 3> &shape,
            bool out_of_bounds_collides,
            float r_point) -> std::shared_ptr<Storage>
        {
            auto s = std::make_shared<Storage>();
            s->origin = origin;
            s->spacing = spacing;
            s->inv_spacing = {1.F / spacing[0], 1.F / spacing[1], 1.F / spacing[2]};
            s->nx = static_cast<std::uint32_t>(shape[0]);
            s->ny = static_cast<std::uint32_t>(shape[1]);
            s->nz = static_cast<std::uint32_t>(shape[2]);
            s->upper = {
                origin[0] + static_cast<float>(shape[0]) * spacing[0],
                origin[1] + static_cast<float>(shape[1]) * spacing[1],
                origin[2] + static_cast<float>(shape[2]) * spacing[2]};
            s->nz_words = (shape[2] + 63) >> 6;

            s->cnx = static_cast<std::uint32_t>((shape[0] + 3) >> 2);
            s->cny = static_cast<std::uint32_t>((shape[1] + 3) >> 2);
            s->cnz = static_cast<std::uint32_t>((shape[2] + 3) >> 2);
            s->cnz_words = (static_cast<std::size_t>(s->cnz) + 63) >> 6;

            s->r_point = r_point;
            s->out_of_bounds_collides = out_of_bounds_collides;
            s->bits.assign(shape[0] * shape[1] * s->nz_words, 0ULL);
            s->coarse_bits.assign(
                static_cast<std::size_t>(s->cnx) * static_cast<std::size_t>(s->cny) * s->cnz_words, 0ULL);
            return s;
        }

        inline static auto
        test_z_range(const std::uint64_t *col, std::size_t iz_lo, std::size_t iz_hi) noexcept -> bool
        {
            const std::size_t w_lo = iz_lo >> 6;
            const std::size_t w_hi = iz_hi >> 6;
            const std::uint64_t mask_lo = ~0ULL << (iz_lo & 63);
            const std::uint64_t mask_hi = ~0ULL >> (63 - (iz_hi & 63));
            if (w_lo == w_hi)
            {
                return (col[w_lo] & (mask_lo & mask_hi)) != 0;
            }
            if ((col[w_lo] & mask_lo) != 0)
            {
                return true;
            }
            for (std::size_t w = w_lo + 1; w < w_hi; ++w)
            {
                if (col[w] != 0)
                {
                    return true;
                }
            }
            return (col[w_hi] & mask_hi) != 0;
        }

        // Convert continuous range [lo_u, hi_u] in voxel units to inclusive integer range [out_lo, out_hi]
        // of voxels whose closed interval [i, i+1] intersects [lo_u, hi_u]. Returns false if empty.
        inline static auto axis_voxel_range(
            float lo_u,
            float hi_u,
            std::uint32_t n,
            std::size_t &out_lo,
            std::size_t &out_hi) noexcept -> bool
        {
            const float nf = static_cast<float>(n);
            if (hi_u < 0.F or lo_u > nf)
            {
                return false;
            }
            if (lo_u <= 0.F)
            {
                out_lo = 0;
            }
            else if (lo_u >= nf)
            {
                out_lo = n - 1;
            }
            else
            {
                const int c = static_cast<int>(std::ceil(lo_u)) - 1;
                out_lo = static_cast<std::size_t>(c < 0 ? 0 : c);
            }

            if (hi_u >= nf)
            {
                out_hi = n - 1;
            }
            else if (hi_u <= 0.F)
            {
                out_hi = 0;
            }
            else
            {
                const int f = static_cast<int>(std::floor(hi_u));
                out_hi = static_cast<std::size_t>(f >= static_cast<int>(n) ? static_cast<int>(n - 1) : f);
            }
            return out_lo <= out_hi;
        }

        inline static auto
        collides_inbounds(const Storage &s, const Point &center, float r, float rsq) noexcept -> bool
        {
            // Fast path: check center voxel immediately if inside grid.
            const float ux = (center[0] - s.origin[0]) * s.inv_spacing[0];
            const float uy = (center[1] - s.origin[1]) * s.inv_spacing[1];
            const float uz = (center[2] - s.origin[2]) * s.inv_spacing[2];
            if (ux >= 0.F and ux < static_cast<float>(s.nx) and uy >= 0.F and
                uy < static_cast<float>(s.ny) and uz >= 0.F and uz < static_cast<float>(s.nz))
            {
                const std::size_t cix = static_cast<std::size_t>(ux);
                const std::size_t ciy = static_cast<std::size_t>(uy);
                const std::size_t ciz = static_cast<std::size_t>(uz);
                if ((s.bits[(cix * s.ny + ciy) * s.nz_words + (ciz >> 6)] & (1ULL << (ciz & 63))) != 0)
                {
                    return true;
                }
            }

            const float rx = r * s.inv_spacing[0];
            const float ry = r * s.inv_spacing[1];
            const float rz = r * s.inv_spacing[2];

            std::size_t ix_min, ix_max, iy_min, iy_max, iz_aabb_min, iz_aabb_max;
            if (not axis_voxel_range(ux - rx, ux + rx, s.nx, ix_min, ix_max) or
                not axis_voxel_range(uy - ry, uy + ry, s.ny, iy_min, iy_max) or
                not axis_voxel_range(uz - rz, uz + rz, s.nz, iz_aabb_min, iz_aabb_max))
            {
                return false;
            }

            // Precompute Z-slab word range & bitmasks once per sphere: skips empty columns in 1 AND
            // without ever calling sqrt/ceil/floor!
            const std::size_t w_z_lo = iz_aabb_min >> 6;
            const std::size_t w_z_hi = iz_aabb_max >> 6;
            const std::uint64_t m_z_lo = ~0ULL << (iz_aabb_min & 63);
            const std::uint64_t m_z_hi = ~0ULL >> (63 - (iz_aabb_max & 63));
            const std::uint64_t m_z_single = m_z_lo & m_z_hi;

            const auto col_has_any_in_z_slab = [&](const std::uint64_t *col) noexcept -> bool
            {
                if (w_z_lo == w_z_hi)
                {
                    return (col[w_z_lo] & m_z_single) != 0;
                }
                if ((col[w_z_lo] & m_z_lo) != 0)
                {
                    return true;
                }
                for (std::size_t w = w_z_lo + 1; w < w_z_hi; ++w)
                {
                    if (col[w] != 0)
                    {
                        return true;
                    }
                }
                return (col[w_z_hi] & m_z_hi) != 0;
            };

            const auto check_fine_column = [&](std::size_t ix, std::size_t iy, float rem_xy) noexcept -> bool
            {
                const std::uint64_t *col = s.bits.data() + (ix * s.ny + iy) * s.nz_words;
                if (not col_has_any_in_z_slab(col))
                {
                    return false;
                }
                const float hz = std::sqrt(rem_xy);
                const float hz_u = hz * s.inv_spacing[2];
                std::size_t iz_lo, iz_hi;
                if (not axis_voxel_range(uz - hz_u, uz + hz_u, s.nz, iz_lo, iz_hi))
                {
                    return false;
                }
                return test_z_range(col, iz_lo, iz_hi);
            };

            const bool use_coarse = (ix_max - ix_min >= 3) or (iy_max - iy_min >= 3);
            if (not use_coarse)
            {
                for (std::size_t ix = ix_min; ix <= ix_max; ++ix)
                {
                    const float x0 = s.origin[0] + static_cast<float>(ix) * s.spacing[0];
                    const float x1 = x0 + s.spacing[0];
                    const float ex =
                        (center[0] < x0) ? (x0 - center[0]) : ((center[0] > x1) ? (center[0] - x1) : 0.F);
                    const float rem_x = rsq - ex * ex;
                    if (rem_x < 0.F)
                    {
                        continue;
                    }
                    for (std::size_t iy = iy_min; iy <= iy_max; ++iy)
                    {
                        const float y0 = s.origin[1] + static_cast<float>(iy) * s.spacing[1];
                        const float y1 = y0 + s.spacing[1];
                        const float ey =
                            (center[1] < y0) ? (y0 - center[1]) : ((center[1] > y1) ? (center[1] - y1) : 0.F);
                        const float rem_xy = rem_x - ey * ey;
                        if (rem_xy < 0.F)
                        {
                            continue;
                        }
                        if (check_fine_column(ix, iy, rem_xy))
                        {
                            return true;
                        }
                    }
                }
                return false;
            }

            // Coarse-to-fine hierarchical traversal (4x4x4 blocks).
            const std::size_t cix_min = ix_min >> 2;
            const std::size_t cix_max = ix_max >> 2;
            const std::size_t ciy_min = iy_min >> 2;
            const std::size_t ciy_max = iy_max >> 2;
            const std::size_t ciz_min = iz_aabb_min >> 2;
            const std::size_t ciz_max = iz_aabb_max >> 2;
            const std::size_t cw_lo = ciz_min >> 6;
            const std::size_t cw_hi = ciz_max >> 6;
            const std::uint64_t cm_lo = ~0ULL << (ciz_min & 63);
            const std::uint64_t cm_hi = ~0ULL >> (63 - (ciz_max & 63));
            const std::uint64_t cm_single = cm_lo & cm_hi;
            const auto coarse_has_any = [&](const std::uint64_t *ccol) noexcept -> bool
            {
                if (cw_lo == cw_hi)
                {
                    return (ccol[cw_lo] & cm_single) != 0;
                }
                if ((ccol[cw_lo] & cm_lo) != 0)
                {
                    return true;
                }
                for (std::size_t w = cw_lo + 1; w < cw_hi; ++w)
                {
                    if (ccol[w] != 0)
                    {
                        return true;
                    }
                }
                return (ccol[cw_hi] & cm_hi) != 0;
            };

            for (std::size_t cix = cix_min; cix <= cix_max; ++cix)
            {
                const std::size_t fx_lo = std::max(ix_min, cix << 2);
                const std::size_t fx_hi = std::min(ix_max, (cix << 2) + 3);
                const float bx0 = s.origin[0] + static_cast<float>(fx_lo) * s.spacing[0];
                const float bx1 = s.origin[0] + static_cast<float>(fx_hi + 1) * s.spacing[0];
                const float bex =
                    (center[0] < bx0) ? (bx0 - center[0]) : ((center[0] > bx1) ? (center[0] - bx1) : 0.F);
                const float brem_x = rsq - bex * bex;
                if (brem_x < 0.F)
                {
                    continue;
                }

                for (std::size_t ciy = ciy_min; ciy <= ciy_max; ++ciy)
                {
                    const std::uint64_t *ccol = s.coarse_bits.data() + (cix * s.cny + ciy) * s.cnz_words;
                    if (not coarse_has_any(ccol))
                    {
                        continue;
                    }

                    const std::size_t fy_lo = std::max(iy_min, ciy << 2);
                    const std::size_t fy_hi = std::min(iy_max, (ciy << 2) + 3);
                    const float by0 = s.origin[1] + static_cast<float>(fy_lo) * s.spacing[1];
                    const float by1 = s.origin[1] + static_cast<float>(fy_hi + 1) * s.spacing[1];
                    const float bey =
                        (center[1] < by0) ? (by0 - center[1]) : ((center[1] > by1) ? (center[1] - by1) : 0.F);
                    if (brem_x - bey * bey < 0.F)
                    {
                        continue;
                    }

                    for (std::size_t ix = fx_lo; ix <= fx_hi; ++ix)
                    {
                        const float x0 = s.origin[0] + static_cast<float>(ix) * s.spacing[0];
                        const float x1 = x0 + s.spacing[0];
                        const float ex =
                            (center[0] < x0) ? (x0 - center[0]) : ((center[0] > x1) ? (center[0] - x1) : 0.F);
                        const float rem_x = rsq - ex * ex;
                        if (rem_x < 0.F)
                        {
                            continue;
                        }
                        for (std::size_t iy = fy_lo; iy <= fy_hi; ++iy)
                        {
                            const float y0 = s.origin[1] + static_cast<float>(iy) * s.spacing[1];
                            const float y1 = y0 + s.spacing[1];
                            const float ey = (center[1] < y0) ? (y0 - center[1]) :
                                                                ((center[1] > y1) ? (center[1] - y1) : 0.F);
                            const float rem_xy = rem_x - ey * ey;
                            if (rem_xy < 0.F)
                            {
                                continue;
                            }
                            if (check_fine_column(ix, iy, rem_xy))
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
