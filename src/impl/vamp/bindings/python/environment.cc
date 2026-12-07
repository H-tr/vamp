#include <vamp_python_init.hh>

#include <vamp/collision/environment.hh>
#include <vamp/collision/filter.hh>
#include <vamp/collision/filter_centervox.hh>
#include <vamp/collision/mvt.hh>
#include <vamp/collision/flat_mvt.hh>
#include <vamp/collision/voxel_grid.hh>
#include <vamp/collision/capt.hh>
#include <vamp/collision/factory.hh>
#include <vamp/collision/shapes.hh>

#include <nanobind/stl/string.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;
namespace vc = vamp::collision;
namespace vf = vamp::collision::factory;
using namespace nb::literals;

namespace
{
    inline auto
    ndarray_to_points(const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &arr)
        -> std::vector<vc::Point>
    {
        const std::size_t n = arr.shape(0);
        const float *ptr = arr.data();
        std::vector<vc::Point> out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            out.push_back(vc::Point{ptr[3 * i], ptr[3 * i + 1], ptr[3 * i + 2]});
        }
        return out;
    }
}  // namespace

void vamp::binding::init_environment(nanobind::module_ &pymodule)
{
    nb::class_<vc::Sphere<float>>(pymodule, "Sphere")
        .def(
            "__init__",
            [](vc::Sphere<float> *q, const std::array<float, 3> &center, float radius) noexcept
            { new (q) vc::Sphere<float>(vf::sphere::array(center, radius)); },
            "Constructor from center and radius.")
        .def_static("make_flat", &vf::sphere::flat)
        .def_static("make", &vf::sphere::array)
        .def_ro("x", &vc::Sphere<float>::x)
        .def_ro("y", &vc::Sphere<float>::y)
        .def_ro("z", &vc::Sphere<float>::z)
        .def_ro("r", &vc::Sphere<float>::r)
        .def_prop_ro(
            "position",
            [](vc::Sphere<float> &sphere) { return std::array<float, 3>{sphere.x, sphere.y, sphere.z}; })
        .def_ro("min_distance", &vc::Sphere<float>::min_distance)
        .def_rw("name", &vc::Sphere<float>::name);

    nb::class_<vc::Cylinder<float>>(pymodule, "Cylinder")
        .def(
            "__init__",
            [](vc::Cylinder<float> *q,
               const std::array<float, 3> &center,
               const std::array<float, 3> &euler_xyz,
               float radius,
               float length) noexcept
            { new (q) vc::Cylinder<float>(vf::cylinder::center::array(center, euler_xyz, radius, length)); },
            "Constructor from center, Euler XYZ orientation, radius, and length.")
        .def(
            "__init__",
            [](vc::Cylinder<float> *q,
               const std::array<float, 3> &endpoint1,
               const std::array<float, 3> &endpoint2,
               float radius) noexcept
            { new (q) vc::Cylinder<float>(vf::cylinder::endpoints::array(endpoint1, endpoint2, radius)); },
            "Constructor from endpoints and radius.")
        .def_ro("x1", &vc::Cylinder<float>::x1)
        .def_ro("y1", &vc::Cylinder<float>::y1)
        .def_ro("z1", &vc::Cylinder<float>::z1)
        .def_prop_ro("x2", &vc::Cylinder<float>::x2)
        .def_prop_ro("y2", &vc::Cylinder<float>::y2)
        .def_prop_ro("z2", &vc::Cylinder<float>::z2)
        .def_ro("xv", &vc::Cylinder<float>::xv)
        .def_ro("yv", &vc::Cylinder<float>::yv)
        .def_ro("zv", &vc::Cylinder<float>::zv)
        .def_ro("r", &vc::Cylinder<float>::r)
        .def_ro("rdv", &vc::Cylinder<float>::rdv)
        .def_ro("min_distance", &vc::Cylinder<float>::min_distance)
        .def_rw("name", &vc::Cylinder<float>::name);

    nb::class_<vc::Cuboid<float>>(pymodule, "Cuboid")
        .def(
            "__init__",
            [](vc::Cuboid<float> *q,
               const std::array<float, 3> &center,
               const std::array<float, 3> &euler_xyz,
               const std::array<float, 3> &half_extents) noexcept
            { new (q) vc::Cuboid<float>(vf::cuboid::array(center, euler_xyz, half_extents)); },
            "Constructor from center, Euler XYZ orientation, and XYZ half-extents.")
        .def_ro("x", &vc::Cuboid<float>::x)
        .def_ro("y", &vc::Cuboid<float>::y)
        .def_ro("z", &vc::Cuboid<float>::z)
        .def_ro("axis_1_x", &vc::Cuboid<float>::axis_1_x)
        .def_ro("axis_1_y", &vc::Cuboid<float>::axis_1_y)
        .def_ro("axis_1_z", &vc::Cuboid<float>::axis_1_z)
        .def_ro("axis_2_x", &vc::Cuboid<float>::axis_2_x)
        .def_ro("axis_2_y", &vc::Cuboid<float>::axis_2_y)
        .def_ro("axis_2_z", &vc::Cuboid<float>::axis_2_z)
        .def_ro("axis_3_x", &vc::Cuboid<float>::axis_3_x)
        .def_ro("axis_3_y", &vc::Cuboid<float>::axis_3_y)
        .def_ro("axis_3_z", &vc::Cuboid<float>::axis_3_z)
        .def_ro("axis_1_r", &vc::Cuboid<float>::axis_1_r)
        .def_ro("axis_2_r", &vc::Cuboid<float>::axis_2_r)
        .def_ro("axis_3_r", &vc::Cuboid<float>::axis_3_r)
        .def_ro("min_distance", &vc::Cuboid<float>::min_distance)
        .def_rw("name", &vc::Cuboid<float>::name);

    pymodule.def("make_heightfield", &vf::heightfield::array);

    nb::class_<vc::HeightField<float>>(pymodule, "HeightField")
        .def_ro("x", &vc::HeightField<float>::x)
        .def_ro("y", &vc::HeightField<float>::y)
        .def_ro("z", &vc::HeightField<float>::z)
        .def_ro("xs", &vc::HeightField<float>::xs)
        .def_ro("ys", &vc::HeightField<float>::ys)
        .def_ro("zs", &vc::HeightField<float>::zs)
        .def_ro("data", &vc::HeightField<float>::data);

    nb::class_<vc::DistanceGrid<float>>(pymodule, "DistanceGrid")
        .def(
            "__init__",
            [](vc::DistanceGrid<float> *q,
               const nb::ndarray<const float, nb::c_contig, nb::device::cpu> &fields,
               const std::array<float, 3> &origin,
               const std::array<float, 3> &spacing,
               const std::vector<std::array<float, 3>> &workspace_min,
               const std::vector<std::array<float, 3>> &workspace_max)
            {
                if (fields.ndim() != 3 and fields.ndim() != 4)
                {
                    throw std::invalid_argument(
                        "Distance grid fields must be an (X, Y, Z) or (fields, X, Y, Z) array");
                }

                if (workspace_min.size() != workspace_max.size())
                {
                    throw std::invalid_argument("Give as many workspace lower corners as upper corners");
                }

                std::vector<vc::DistanceGrid<float>::Workspace> workspaces;
                for (auto i = 0U; i < workspace_min.size(); ++i)
                {
                    const auto &lo = workspace_min[i];
                    const auto &hi = workspace_max[i];
                    workspaces.push_back({lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]});
                }

                const auto axis = fields.ndim() - 3;
                const std::array<std::size_t, 3> size{
                    fields.shape(axis), fields.shape(axis + 1), fields.shape(axis + 2)};
                std::vector<float> data(fields.data(), fields.data() + fields.size());
                new (q) vc::DistanceGrid<float>(
                    vf::distance_grid::array(origin, spacing, size, std::move(data), std::move(workspaces)));
            },
            "fields"_a,
            "origin"_a,
            "spacing"_a,
            "workspace_min"_a = std::vector<std::array<float, 3>>{},
            "workspace_max"_a = std::vector<std::array<float, 3>>{},
            "Constructor from signed distances (positive in free space) at the points of a regular lattice: "
            "one field as an (X, Y, Z) float32 array, or several fields as a (fields, X, Y, Z) array, with "
            "the first lattice point and the spacing along each axis. Optionally, the workspace of each "
            "field as lists of lower and upper corners (a face may lie at infinity); by default the "
            "lattice's box. A sphere collides unless it lies wholly inside the workspace of the field it "
            "reads and the distance at its centre is at least its radius.")
        .def_prop_ro(
            "origin", [](const vc::DistanceGrid<float> &g) { return std::array<float, 3>{g.x, g.y, g.z}; })
        .def_prop_ro(
            "spacing",
            [](const vc::DistanceGrid<float> &g) { return std::array<float, 3>{g.xs, g.ys, g.zs}; })
        .def_prop_ro(
            "shape",
            [](const vc::DistanceGrid<float> &g) { return std::array<std::int32_t, 3>{g.nx, g.ny, g.nz}; })
        .def_prop_ro("num_fields", &vc::DistanceGrid<float>::num_fields)
        .def_prop_ro(
            "workspaces",
            [](const vc::DistanceGrid<float> &g) { return g.workspaces; },
            "The workspace of each field: its lower corner, then its upper corner.")
        .def_prop_ro("memory_used", &vc::DistanceGrid<float>::memory_used)
        .def_rw("name", &vc::DistanceGrid<float>::name);

    nb::class_<vc::MVT>(pymodule, "MVT")
        .def(
            "__init__",
            [](vc::MVT *q, const std::vector<vc::Point> &points, float voxel_width, float r_point)
            { new (q) vc::MVT(points, voxel_width, r_point); },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "__init__",
            [](vc::MVT *q,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &points,
               float voxel_width,
               float r_point) { new (q) vc::MVT(ndarray_to_points(points), voxel_width, r_point); },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def("collides", &vc::MVT::collides, "center"_a, "radius"_a)
        .def_prop_ro("size", &vc::MVT::size)
        .def_prop_ro("num_voxels", &vc::MVT::num_voxels)
        .def_prop_ro("voxel_width", &vc::MVT::voxel_width)
        .def_prop_ro("r_point", &vc::MVT::r_point)
        .def_prop_ro("grid_width", &vc::MVT::grid_width)
        .def_prop_ro("memory_used", &vc::MVT::memory_used)
        .def_rw("name", &vc::MVT::name);

    nb::class_<vc::MutableMVT>(pymodule, "MutableMVT")
        .def(
            "__init__",
            [](vc::MutableMVT *q, const std::vector<vc::Point> &points, float voxel_width, float r_point)
            { new (q) vc::MutableMVT(points, voxel_width, r_point); },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "__init__",
            [](vc::MutableMVT *q,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &points,
               float voxel_width,
               float r_point) { new (q) vc::MutableMVT(ndarray_to_points(points), voxel_width, r_point); },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def_static(
            "with_workspace",
            &vc::MutableMVT::with_workspace,
            "lo"_a,
            "hi"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def("insert", &vc::MutableMVT::insert, "point"_a)
        .def(
            "insert_points",
            [](vc::MutableMVT &m, const std::vector<vc::Point> &points) -> std::size_t
            {
                auto start = std::chrono::steady_clock::now();
                m.insert_points(points);
                return vamp::utils::get_elapsed_nanoseconds(start);
            },
            "points"_a)
        .def(
            "insert_points",
            [](vc::MutableMVT &m,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &points)
                -> std::size_t
            {
                auto pts = ndarray_to_points(points);
                auto start = std::chrono::steady_clock::now();
                m.insert_points(pts);
                return vamp::utils::get_elapsed_nanoseconds(start);
            },
            "points"_a)
        .def("collides", &vc::MutableMVT::collides, "center"_a, "radius"_a)
        .def_prop_ro("size", &vc::MutableMVT::size)
        .def_prop_ro("num_voxels", &vc::MutableMVT::num_voxels)
        .def_prop_ro("voxel_width", &vc::MutableMVT::voxel_width)
        .def_prop_ro("r_point", &vc::MutableMVT::r_point)
        .def_prop_ro("grid_width", &vc::MutableMVT::grid_width)
        .def_prop_ro("memory_used", &vc::MutableMVT::memory_used)
        .def_rw("name", &vc::MutableMVT::name);

    nb::class_<vc::FlatMVT>(pymodule, "FlatMVT")
        .def(
            "__init__",
            [](vc::FlatMVT *q, const std::vector<vc::Point> &points, float voxel_width, float r_point)
            { new (q) vc::FlatMVT(points, voxel_width, r_point); },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "__init__",
            [](vc::FlatMVT *q,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &points,
               float voxel_width,
               float r_point) { new (q) vc::FlatMVT(ndarray_to_points(points), voxel_width, r_point); },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def("collides", &vc::FlatMVT::collides, "center"_a, "radius"_a)
        .def_prop_ro("size", &vc::FlatMVT::size)
        .def_prop_ro("num_voxels", &vc::FlatMVT::num_voxels)
        .def_prop_ro("voxel_width", &vc::FlatMVT::voxel_width)
        .def_prop_ro("r_point", &vc::FlatMVT::r_point)
        .def_prop_ro("grid_width", &vc::FlatMVT::grid_width)
        .def_prop_ro("memory_used", &vc::FlatMVT::memory_used)
        .def_rw("name", &vc::FlatMVT::name);

    nb::class_<vc::VoxelGrid>(pymodule, "VoxelGrid")
        .def(
            "__init__",
            [](vc::VoxelGrid *q,
               const nb::ndarray<const std::uint8_t, nb::ndim<3>, nb::c_contig, nb::device::cpu> &occ,
               const std::array<float, 3> &origin,
               const std::array<float, 3> &spacing,
               bool out_of_bounds_collides,
               float r_point)
            {
                const std::array<std::size_t, 3> shape{occ.shape(0), occ.shape(1), occ.shape(2)};
                new (q) vc::VoxelGrid(origin, spacing, shape, occ.data(), out_of_bounds_collides, r_point);
            },
            "occupancy"_a,
            "origin"_a,
            "spacing"_a,
            "out_of_bounds_collides"_a = false,
            "r_point"_a = 0.F)
        .def_static(
            "from_pointcloud",
            [](const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &points,
               float voxel_size,
               float r_point,
               bool out_of_bounds_collides)
            {
                return vc::VoxelGrid::from_pointcloud(
                    ndarray_to_points(points), voxel_size, r_point, out_of_bounds_collides);
            },
            "points"_a,
            "voxel_size"_a,
            "r_point"_a = 0.F,
            "out_of_bounds_collides"_a = false)
        .def_static(
            "from_pointcloud",
            [](const std::vector<vc::Point> &points,
               float voxel_size,
               float r_point,
               bool out_of_bounds_collides)
            { return vc::VoxelGrid::from_pointcloud(points, voxel_size, r_point, out_of_bounds_collides); },
            "points"_a,
            "voxel_size"_a,
            "r_point"_a = 0.F,
            "out_of_bounds_collides"_a = false)
        .def_static(
            "from_pointcloud_with_bounds",
            [](const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &points,
               const std::array<float, 3> &origin,
               const std::array<float, 3> &spacing,
               const std::array<std::size_t, 3> &shape,
               float r_point,
               bool out_of_bounds_collides)
            {
                return vc::VoxelGrid::from_pointcloud_with_bounds(
                    ndarray_to_points(points), origin, spacing, shape, r_point, out_of_bounds_collides);
            },
            "points"_a,
            "origin"_a,
            "spacing"_a,
            "shape"_a,
            "r_point"_a = 0.F,
            "out_of_bounds_collides"_a = false)
        .def("collides", &vc::VoxelGrid::collides, "center"_a, "radius"_a)
        .def("is_occupied", &vc::VoxelGrid::is_occupied, "ix"_a, "iy"_a, "iz"_a)
        .def_prop_ro("num_occupied", &vc::VoxelGrid::num_occupied)
        .def_prop_ro("shape", &vc::VoxelGrid::shape)
        .def_prop_ro("origin", &vc::VoxelGrid::origin)
        .def_prop_ro("spacing", &vc::VoxelGrid::spacing)
        .def_prop_ro("memory_used", &vc::VoxelGrid::memory_used)
        .def_rw("name", &vc::VoxelGrid::name);

    nb::class_<vc::ConvexPolytope<float>>(pymodule, "ConvexPolytope")
        .def(
            "__init__",
            [](vc::ConvexPolytope<float> *q, const std::vector<std::array<float, 4>> &planes)
            { new (q) vc::ConvexPolytope<float>(vf::polytope::from_planes(planes)); },
            "planes"_a,
            "Constructor from halfplanes as [nx, ny, nz, d].")
        .def(
            "__init__",
            [](vc::ConvexPolytope<float> *q,
               const nb::ndarray<float, nb::shape<-1, 3>, nb::device::cpu> &vertices)
            {
                std::vector<float> vx, vy, vz;
                const std::size_t num_vertices = vertices.shape(0);
                vx.reserve(num_vertices);
                vy.reserve(num_vertices);
                vz.reserve(num_vertices);

                for (std::size_t i = 0; i < num_vertices; ++i)
                {
                    vx.emplace_back(vertices(i, 0));
                    vy.emplace_back(vertices(i, 1));
                    vz.emplace_back(vertices(i, 2));
                }

                new (q) vc::ConvexPolytope<float>(vf::polytope::from_vertices(vx, vy, vz));
            },
            "vertices"_a,
            "Constructor from vertices array.")
        .def_static(
            "from_planes",
            &vf::polytope::from_planes,
            "planes"_a,
            "Create from halfplanes as List[[nx, ny, nz, d]].")
        .def_static(
            "from_vertices",
            [](const nb::ndarray<float, nb::shape<-1, 3>, nb::device::cpu> &vertices)
            {
                std::vector<float> vx, vy, vz;
                const std::size_t num_vertices = vertices.shape(0);
                vx.reserve(num_vertices);
                vy.reserve(num_vertices);
                vz.reserve(num_vertices);

                for (std::size_t i = 0; i < num_vertices; ++i)
                {
                    vx.emplace_back(vertices(i, 0));
                    vy.emplace_back(vertices(i, 1));
                    vz.emplace_back(vertices(i, 2));
                }

                return vf::polytope::from_vertices(vx, vy, vz);
            },
            "vertices"_a,
            "Create from vertices array.")
        .def_static(
            "from_both",
            [](const nb::ndarray<float, nb::shape<-1, 3>, nb::device::cpu> &vertices,
               const nb::ndarray<float, nb::shape<-1, 4>, nb::device::cpu> &planes)
            {
                std::vector<std::array<float, 3>> verts;
                std::vector<std::array<float, 4>> plns;
                const std::size_t num_vertices = vertices.shape(0);
                const std::size_t num_planes = planes.shape(0);
                verts.reserve(num_vertices);
                plns.reserve(num_planes);

                for (auto i = 0U; i < num_vertices; ++i)
                {
                    verts.emplace_back(std::array<float, 3>{vertices(i, 0), vertices(i, 1), vertices(i, 2)});
                }

                for (auto i = 0U; i < num_planes; ++i)
                {
                    plns.emplace_back(
                        std::array<float, 4>{planes(i, 0), planes(i, 1), planes(i, 2), planes(i, 3)});
                }

                return vf::polytope::from_both(verts, plns);
            },
            "vertices"_a,
            "planes"_a,
            "Create from both vertices array and planes array.")
        .def_ro("num_planes", &vc::ConvexPolytope<float>::num_planes)
        .def_ro("nx", &vc::ConvexPolytope<float>::nx)
        .def_ro("ny", &vc::ConvexPolytope<float>::ny)
        .def_ro("nz", &vc::ConvexPolytope<float>::nz)
        .def_ro("d", &vc::ConvexPolytope<float>::d)
        .def_ro("num_vertices", &vc::ConvexPolytope<float>::num_vertices)
        .def_ro("vx", &vc::ConvexPolytope<float>::vx)
        .def_ro("vy", &vc::ConvexPolytope<float>::vy)
        .def_ro("vz", &vc::ConvexPolytope<float>::vz)
        .def_ro("min_distance", &vc::ConvexPolytope<float>::min_distance)
        .def_rw("name", &vc::ConvexPolytope<float>::name);

    nb::class_<vc::Environment<float>>(pymodule, "Environment")
        .def(nb::init<>())
        .def(
            "add_sphere",
            [](vc::Environment<float> &e, const vc::Sphere<float> &s)
            {
                e.spheres.emplace_back(s);
                e.sort();
            })
        .def(
            "add_cuboid",
            [](vc::Environment<float> &e, const vc::Cuboid<float> &s)
            {
                if (s.axis_3_z == 1.)
                {
                    e.z_aligned_cuboids.emplace_back(s);
                }
                else
                {
                    e.cuboids.emplace_back(s);
                }
                e.sort();
            })
        .def(
            "add_capsule",
            [](vc::Environment<float> &e, const vc::Cylinder<float> &s)
            {
                if (s.xv == 0. and s.yv == 0.)
                {
                    e.z_aligned_capsules.emplace_back(s);
                }
                else
                {
                    e.capsules.emplace_back(s);
                }
                e.sort();
            })
        .def(
            "add_heightfield",
            [](vc::Environment<float> &e, const vc::HeightField<float> &s)
            { e.heightfields.emplace_back(s); })
        .def(
            "add_distance_grid",
            [](vc::Environment<float> &e, const vc::DistanceGrid<float> &g)
            { e.distance_grids.emplace_back(g); })
        .def(
            "add_polytope",
            [](vc::Environment<float> &e, const vc::ConvexPolytope<float> &p)
            {
                e.polytopes.emplace_back(p);
                e.sort();
            })
        .def(
            "add_pointcloud",
            [](vc::Environment<float> &e,
               const std::vector<collision::Point> &pc,
               float r_min,
               float r_max,
               float r_point)
            {
                auto start_time = std::chrono::steady_clock::now();
                e.pointclouds.emplace_back(pc, r_min, r_max, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            })
        .def(
            "add_pointcloud",
            [](vc::Environment<float> &e,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &pc,
               float r_min,
               float r_max,
               float r_point)
            {
                auto pts = ndarray_to_points(pc);
                auto start_time = std::chrono::steady_clock::now();
                e.pointclouds.emplace_back(pts, r_min, r_max, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            })
        .def("add_mvt", [](vc::Environment<float> &e, const vc::MVT &m) { e.mvts.emplace_back(m); })
        .def(
            "add_mvt",
            [](vc::Environment<float> &e, const std::vector<vc::Point> &pc, float voxel_width, float r_point)
            {
                auto start_time = std::chrono::steady_clock::now();
                e.mvts.emplace_back(pc, voxel_width, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "add_mvt",
            [](vc::Environment<float> &e,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &pc,
               float voxel_width,
               float r_point)
            {
                auto pts = ndarray_to_points(pc);
                auto start_time = std::chrono::steady_clock::now();
                e.mvts.emplace_back(pts, voxel_width, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "add_mutable_mvt",
            [](vc::Environment<float> &e, const vc::MutableMVT &m) { e.mutable_mvts.emplace_back(m); })
        .def(
            "add_mutable_mvt",
            [](vc::Environment<float> &e, const std::vector<vc::Point> &pc, float voxel_width, float r_point)
            {
                auto start_time = std::chrono::steady_clock::now();
                e.mutable_mvts.emplace_back(pc, voxel_width, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "add_mutable_mvt",
            [](vc::Environment<float> &e,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &pc,
               float voxel_width,
               float r_point)
            {
                auto pts = ndarray_to_points(pc);
                auto start_time = std::chrono::steady_clock::now();
                e.mutable_mvts.emplace_back(pts, voxel_width, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "add_flat_mvt",
            [](vc::Environment<float> &e, const vc::FlatMVT &m) { e.flat_mvts.emplace_back(m); })
        .def(
            "add_flat_mvt",
            [](vc::Environment<float> &e, const std::vector<vc::Point> &pc, float voxel_width, float r_point)
            {
                auto start_time = std::chrono::steady_clock::now();
                e.flat_mvts.emplace_back(pc, voxel_width, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "add_flat_mvt",
            [](vc::Environment<float> &e,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &pc,
               float voxel_width,
               float r_point)
            {
                auto pts = ndarray_to_points(pc);
                auto start_time = std::chrono::steady_clock::now();
                e.flat_mvts.emplace_back(pts, voxel_width, r_point);
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            },
            "points"_a,
            "voxel_width"_a,
            "r_point"_a = 0.F)
        .def(
            "add_voxel_grid",
            [](vc::Environment<float> &e, const vc::VoxelGrid &vg) { e.voxel_grids.emplace_back(vg); })
        .def(
            "add_voxel_grid_from_pointcloud",
            [](vc::Environment<float> &e,
               const nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &pc,
               float voxel_size,
               float r_point,
               bool out_of_bounds_collides)
            {
                auto pts = ndarray_to_points(pc);
                auto start_time = std::chrono::steady_clock::now();
                e.voxel_grids.emplace_back(
                    vc::VoxelGrid::from_pointcloud(pts, voxel_size, r_point, out_of_bounds_collides));
                return vamp::utils::get_elapsed_nanoseconds(start_time);
            },
            "points"_a,
            "voxel_size"_a,
            "r_point"_a = 0.F,
            "out_of_bounds_collides"_a = false)
        .def(
            "pointcloud_memory_used",
            [](const vc::Environment<float> &e)
            {
                std::size_t total = 0;
                for (const auto &pc : e.pointclouds)
                {
                    total += pc.memory_used();
                }
                return total;
            })
        .def(
            "mvt_memory_used",
            [](const vc::Environment<float> &e)
            {
                std::size_t total = 0;
                for (const auto &m : e.mvts)
                {
                    total += m.memory_used();
                }
                return total;
            })
        .def(
            "mutable_mvt_memory_used",
            [](const vc::Environment<float> &e)
            {
                std::size_t total = 0;
                for (const auto &m : e.mutable_mvts)
                {
                    total += m.memory_used();
                }
                return total;
            })
        .def(
            "flat_mvt_memory_used",
            [](const vc::Environment<float> &e)
            {
                std::size_t total = 0;
                for (const auto &m : e.flat_mvts)
                {
                    total += m.memory_used();
                }
                return total;
            })
        .def(
            "voxel_grid_memory_used",
            [](const vc::Environment<float> &e)
            {
                std::size_t total = 0;
                for (const auto &g : e.voxel_grids)
                {
                    total += g.memory_used();
                }
                return total;
            })
        .def(
            "distance_grid_memory_used",
            [](const vc::Environment<float> &e)
            {
                std::size_t total = 0;
                for (const auto &g : e.distance_grids)
                {
                    total += g.memory_used();
                }
                return total;
            })
        .def(
            "attach",
            [](vc::Environment<float> &e, const vc::Attachment<float> &a) { e.attachments.emplace(a); })
        .def("detach", [](vc::Environment<float> &e) { e.attachments.reset(); })
        .def_ro("spheres", &vc::Environment<float>::spheres)
        .def_ro("cuboids", &vc::Environment<float>::cuboids)
        .def_ro("z_aligned_cuboids", &vc::Environment<float>::z_aligned_cuboids)
        .def_ro("capsules", &vc::Environment<float>::capsules)
        .def_ro("z_aligned_capsules", &vc::Environment<float>::z_aligned_capsules)
        .def_ro("heightfields", &vc::Environment<float>::heightfields)
        .def_ro("distance_grids", &vc::Environment<float>::distance_grids)
        .def_ro("pointclouds", &vc::Environment<float>::pointclouds)
        .def_ro("mvts", &vc::Environment<float>::mvts)
        .def_ro("mutable_mvts", &vc::Environment<float>::mutable_mvts)
        .def_ro("flat_mvts", &vc::Environment<float>::flat_mvts)
        .def_ro("voxel_grids", &vc::Environment<float>::voxel_grids);

    pymodule.def(
        "filter_pointcloud",
        [](const std::vector<collision::Point> &pc,
           float min_dist,
           float max_range,
           const collision::Point &origin,
           const collision::Point &workcell_min,
           const collision::Point &workcell_max,
           bool cull) -> std::pair<std::vector<collision::Point>, std::size_t>
        {
            auto start_time = std::chrono::steady_clock::now();
            auto filtered =
                vc::filter_pointcloud(pc, min_dist, max_range, origin, workcell_min, workcell_max, cull);
            return {filtered, vamp::utils::get_elapsed_nanoseconds(start_time)};
        });

    pymodule.def(
        "filter_pointcloud",
        [](const nb::ndarray<float, nb::shape<-1, 3>, nb::device::cpu> &pc,
           float min_dist,
           float max_range,
           const collision::Point &origin,
           const collision::Point &workcell_min,
           const collision::Point &workcell_max,
           bool cull) -> std::pair<std::vector<collision::Point>, std::size_t>
        {
            auto start_time = std::chrono::steady_clock::now();
            auto filtered =
                vc::filter_pointcloud(pc, min_dist, max_range, origin, workcell_min, workcell_max, cull);
            return {filtered, vamp::utils::get_elapsed_nanoseconds(start_time)};
        });

    pymodule.def(
        "filter_pointcloud_centervox",
        [](const std::vector<collision::Point> &pc,
           float voxel_size,
           float max_range,
           const collision::Point &origin,
           const collision::Point &workcell_min,
           const collision::Point &workcell_max,
           bool cull) -> std::pair<std::vector<collision::Point>, std::size_t>
        {
            auto start_time = std::chrono::steady_clock::now();
            auto filtered = vc::filter_pointcloud_centervox(
                pc, voxel_size, max_range, origin, workcell_min, workcell_max, cull);
            return {filtered, vamp::utils::get_elapsed_nanoseconds(start_time)};
        },
        "pc"_a,
        "voxel_size"_a,
        "max_range"_a = 0.F,
        "origin"_a = collision::Point{0.F, 0.F, 0.F},
        "workcell_min"_a = collision::Point{0.F, 0.F, 0.F},
        "workcell_max"_a = collision::Point{0.F, 0.F, 0.F},
        "cull"_a = false);

    pymodule.def(
        "filter_pointcloud_centervox",
        [](const nb::ndarray<const float, nb::shape<-1, 3>, nb::device::cpu> &pc,
           float voxel_size,
           float max_range,
           const collision::Point &origin,
           const collision::Point &workcell_min,
           const collision::Point &workcell_max,
           bool cull) -> std::pair<std::vector<collision::Point>, std::size_t>
        {
            auto start_time = std::chrono::steady_clock::now();
            auto filtered = vc::filter_pointcloud_centervox(
                pc, voxel_size, max_range, origin, workcell_min, workcell_max, cull);
            return {filtered, vamp::utils::get_elapsed_nanoseconds(start_time)};
        },
        "pc"_a,
        "voxel_size"_a,
        "max_range"_a = 0.F,
        "origin"_a = collision::Point{0.F, 0.F, 0.F},
        "workcell_min"_a = collision::Point{0.F, 0.F, 0.F},
        "workcell_max"_a = collision::Point{0.F, 0.F, 0.F},
        "cull"_a = false);

    nb::class_<vc::Attachment<float>>(pymodule, "Attachment")
        .def(
            "__init__",
            [](vc::Attachment<float> *q, Eigen::Matrix4f &tf) noexcept
            {
                Eigen::Isometry3f iso;
                iso.matrix() = tf;
                new (q) vc::Attachment<float>(iso);
            },
            "Constructor for an attachment centered at a relative transform from the end-effector.")
        .def_prop_ro("relative_frame", [](vc::Attachment<float> &a) { return a.tf; })
        .def(
            "add_sphere",
            [](vc::Attachment<float> &a, collision::Sphere<float> &sphere)
            { a.spheres.emplace_back(sphere); })
        .def(
            "add_spheres",
            [](vc::Attachment<float> &a, std::vector<collision::Sphere<float>> &spheres)
            { a.spheres.insert(a.spheres.end(), spheres.cbegin(), spheres.cend()); })
        .def(
            "set_ee_pose",
            [](vc::Attachment<float> &a, Eigen::Matrix4f &tf)
            {
                Eigen::Isometry3f iso;
                iso.matrix() = tf;
                a.pose(iso);
            },
            "tf"_a)
        .def_ro("posed_spheres", &vc::Attachment<float>::posed_spheres);
}
