#pragma once

#include <cstddef>
#include <cstdint>

#include <vamp/collision/shapes.hh>
#include <vamp/collision/math.hh>

namespace vamp::collision
{
    // The clearance of a sphere in field index of a distance grid: the trilinear distance at
    // its centre minus its radius, and at most the sphere's room inside the field's workspace, so
    // it is negative in collision. The workspace takes the whole sphere, so a free bounding ball
    // keeps the spheres it holds inside the workspace (robots check a link's bounding ball first).
    template <typename DataT>
    inline constexpr auto sphere_distance_grid(
        const DistanceGrid<DataT> &g,
        std::size_t index,
        const DataT &x,
        const DataT &y,
        const DataT &z,
        const DataT &r) noexcept -> DataT
    {
        using IndexT = IntVector<DataT::num_scalars_per_row, DataT::num_rows>;
        const float *field = g.field(index);
        const auto &box = g.workspace(index);

        // Lattice coordinates clamped to the lattice, the cell's lower lattice point and the
        // fractions in the cell.
        const auto lx = static_cast<float>(g.nx - 1);
        const auto ly = static_cast<float>(g.ny - 1);
        const auto lz = static_cast<float>(g.nz - 1);
        const auto kx = ((x - g.x) * g.inv_xs).clamp(0.F, lx);
        const auto ky = ((y - g.y) * g.inv_ys).clamp(0.F, ly);
        const auto kz = ((z - g.z) * g.inv_zs).clamp(0.F, lz);
        const auto fx = kx.floor().clamp(0.F, lx - 1.F);
        const auto fy = ky.floor().clamp(0.F, ly - 1.F);
        const auto fz = kz.floor().clamp(0.F, lz - 1.F);
        const auto ax = kx - fx;
        const auto ay = ky - fy;
        const auto az = kz - fz;

        // Integer indices: float indices lose exactness above 2^24 points.
        const std::int32_t step_y = g.nz;
        const std::int32_t step_x = g.ny * g.nz;
        const IndexT base =
            (fx.template to<IndexT>() * g.ny + fy.template to<IndexT>()) * g.nz + fz.template to<IndexT>();

        // Nested trilinear interpolation (7 FMA-friendly lerps instead of 16 muls + 7 adds).
        const auto g000 = DataT::gather(field, base);
        const auto g001 = DataT::gather(field, base + 1);
        const auto g010 = DataT::gather(field, base + step_y);
        const auto g011 = DataT::gather(field, base + (step_y + 1));
        const auto g100 = DataT::gather(field, base + step_x);
        const auto g101 = DataT::gather(field, base + (step_x + 1));
        const auto g110 = DataT::gather(field, base + (step_x + step_y));
        const auto g111 = DataT::gather(field, base + (step_x + step_y + 1));

        const auto c00 = g000 + az * (g001 - g000);
        const auto c01 = g010 + az * (g011 - g010);
        const auto c10 = g100 + az * (g101 - g100);
        const auto c11 = g110 + az * (g111 - g110);
        const auto c0 = c00 + ay * (c01 - c00);
        const auto c1 = c10 + ay * (c11 - c10);
        const auto value = c0 + ax * (c1 - c0);

        // The smallest of the clearances, with a blend so that a face at infinity stays inert.
        auto clearance = value - r;
        for (const auto &room :
             {x - box[0] - r, y - box[1] - r, z - box[2] - r, box[3] - x - r, box[4] - y - r, box[5] - z - r})
        {
            clearance = clearance.blend(room, room < clearance);
        }

        return clearance;
    }
}  // namespace vamp::collision
