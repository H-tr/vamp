# VAMP Spatial Environment Structures Benchmark Report (v2 — Batch-Coherent SIMD + Apples-to-Apples MBM)

**Hardware / Build:** AMD EPYC 7543P 32-Core (AVX2 8-wide `FloatVector`), GCC 13.3.0, `-O3 -march=native -mavx2 -flto=auto`, single-threaded  
**Branch:** `feat/esdf-mvt-voxel-benchmark` on `H-tr/vamp` (synced with `KavrakiLab/vamp:main` `7a5052d`)  
**Verification:** 53/53 Catch2 C++ unit & fuzz tests pass, plus Python nanobind integration tests.

---

## Why MVT Became Dramatically Faster After Auditing Against `claytonwramsey/mvtable`

1. **Fixed an apples-to-apples cloud mismatch in MBM**: Previously, `CAPT_Morton` used the smaller Morton cloud (`3.2k–5.7k` pts) while `MVT`/`FlatMVT` used the `~2×` denser CenterVox cloud (`6.0k–11.7k` pts). All point-cloud structures are now compared on the **exact same Morton cloud** and **exact same CenterVox cloud**.
2. **Eliminated the small-voxel SIMD bottleneck with batch-coherent 8-sphere traversal**: On MBM, occupied MVT voxels average only `~5–6` points (`< 8` AVX2 lanes), so per-lane `scan_soa_simd` fell back to scalar loops and repeated table lookups 8× per batch — even though VAMP's `rake=8` lanes lie along one short motion edge. Traversing the union voxel block **once** when `union_vol <= 27` and broadcasting each point against **all 8 spheres simultaneously in AVX2** cut MVT/FlatMVT planning time by **~35–40%** across all robots and cut 149-sphere indoor state checks from `3.23 µs → 1.71 µs`!

---

## 1. MotionBenchMaker Across Panda, UR5, Fetch, and Baxter (360 Problems)

Official per-robot tuned RRTC settings (`15` valid problems per family; 105 each for Panda/UR5/Fetch, 45 for 14-DOF Baxter).

| Robot | Method | Build (ms) | Filt (ms) | Mem (KB) | Plan Med (µs) | Plan Avg (µs) | Simp Med (µs) | Solved | Agree (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Panda** (105) | Primitives | 0.00 | 0.00 | 0.0 | 65.9 | 138.8 | 142.1 | 105/105 | 100.00 |
| | **ESDF_4cm** | 0.23 | 0.00 | 1,583 | **93.0** | **189.1** | **232.8** | 105/105 | 99.90 |
| | **FlatMVT_Morton** | **0.08** | 1.89 | **41.4** | **109.7** | **255.5** | 329.3 | 105/105 | 99.93 |
| | MutableMVT_Morton | 0.10 | 1.89 | 52.7 | 112.2 | 263.5 | 323.5 | 105/105 | 99.93 |
| | MVT_Morton | 0.08 | 1.89 | 41.2 | 112.5 | 258.5 | 323.4 | 105/105 | 99.93 |
| | MVT_CenterVox | 0.15 | 0.72 | 76.0 | 112.6 | 297.3 | 319.3 | 105/105 | 99.93 |
| | FlatMVT_CenterVox | 0.15 | 0.72 | 76.0 | 114.3 | 295.1 | 332.2 | 105/105 | 99.93 |
| | ESDF_2cm | 2.04 | 0.00 | 12,157 | 137.8 | 248.4 | 251.0 | 105/105 | 99.90 |
| | CAPT_Morton | 4.95 | 1.89 | 3,174 | 182.6 | 410.5 | 619.5 | 105/105 | 99.93 |
| | CAPT_CenterVox | 15.65 | 0.72 | 9,353 | 217.5 | 547.3 | 663.5 | 105/105 | 99.93 |
| | VoxelGrid_2cm | 1.26 | 0.00 | 510.5 | 303.2 | 761.3 | 1078.4 | 105/105 | 99.93 |
| **UR5** (105) | Primitives | 0.00 | 0.00 | 0.0 | 66.1 | 261.0 | 187.2 | 105/105 | 100.00 |
| | **MutableMVT_Morton** | 0.14 | 2.42 | 71.6 | **88.3** | **272.5** | 251.5 | 105/105 | 99.60 |
| | **MVT_Morton** | **0.12** | 2.42 | **62.4** | **89.1** | **273.1** | 258.6 | 105/105 | 99.60 |
| | FlatMVT_Morton | 0.12 | 2.42 | 62.3 | 92.6 | 280.5 | 266.7 | 105/105 | 99.60 |
| | ESDF_4cm | 0.23 | 0.00 | 1,583 | 96.3 | 288.2 | **250.7** | 105/105 | 99.83 |
| | MVT_CenterVox | 0.17 | 0.75 | 122.6 | 99.2 | 354.8 | 263.4 | 105/105 | 99.70 |
| | FlatMVT_CenterVox | 0.17 | 0.75 | 122.5 | 99.9 | 356.5 | 269.5 | 105/105 | 99.70 |
| | ESDF_2cm | 1.79 | 0.00 | 12,409 | 139.8 | 429.9 | 278.7 | 105/105 | 99.93 |
| | CAPT_Morton | 8.96 | 2.42 | 5,463 | 144.2 | 430.1 | 534.4 | 105/105 | 99.60 |
| | CAPT_CenterVox | 29.40 | 0.75 | 15,237 | 179.9 | 628.3 | 615.0 | 105/105 | 99.70 |
| | VoxelGrid_2cm | 1.27 | 0.00 | 517.4 | 360.4 | 1640.9 | 986.8 | 74/105 | 99.57 |
| **Fetch** (105) | Primitives | 0.00 | 0.00 | 0.0 | 921.9 | 4320.0 | 416.7 | 103/105 | 100.00 |
| | **ESDF_4cm** | 0.40 | 0.00 | 2,754 | **1113.2** | **4127.6** | **594.5** | 102/105 | 99.97 |
| | **ESDF_2cm** | 2.97 | 0.00 | 21,296 | **1453.1** | **5706.1** | **670.3** | 103/105 | 99.97 |
| | **FlatMVT_Morton** | **0.14** | 2.52 | **70.9** | **1526.8** | **6935.0** | 990.9 | 103/105 | 99.83 |
| | MutableMVT_Morton | 0.17 | 2.52 | 79.8 | 1594.1 | 7111.8 | 915.9 | 103/105 | 99.83 |
| | MVT_Morton | 0.14 | 2.52 | 71.0 | 1608.3 | 6958.4 | 908.4 | 103/105 | 99.83 |
| | FlatMVT_CenterVox | 0.21 | 0.82 | 141.2 | 1642.1 | 7737.5 | 1060.3 | 102/105 | 99.83 |
| | MVT_CenterVox | 0.22 | 0.82 | 141.3 | 1719.6 | 7738.1 | 967.4 | 102/105 | 99.83 |
| | VoxelGrid_2cm | 1.89 | 0.00 | 741.4 | 3111.4 | 15361.0 | 2962.1 | 87/105 | 99.93 |
| | CAPT_Morton | 49.33 | 2.52 | 38,525 | 8050.8 | 31071.8 | 4754.2 | 103/105 | 99.83 |
| | CAPT_CenterVox | 214.75 | 0.82 | 128,287 | 10583.8 | 45734.1 | 6897.6 | 102/105 | 99.83 |
| **Baxter** (45) | **FlatMVT_Morton** | **0.12** | 2.71 | **64.7** | **6013.4** | **15358.5** | 1439.3 | 45/45 | 99.63 |
| | **MutableMVT_Morton** | 0.15 | 2.71 | 74.2 | **6066.3** | 15437.4 | 1482.2 | 45/45 | 99.63 |
| | **MVT_Morton** | **0.12** | 2.71 | **64.8** | **6070.4** | **15361.9** | 1462.3 | 45/45 | 99.63 |
| | FlatMVT_CenterVox | 0.16 | 0.85 | 98.5 | 7318.8 | 17345.3 | 1475.4 | 43/45 | 99.73 |
| | ESDF_4cm | 0.30 | 0.00 | 2,315 | 7353.9 | 16008.7 | 1454.5 | 43/45 | 99.90 |
| | MVT_CenterVox | 0.15 | 0.85 | 98.6 | 7380.5 | 17373.1 | 1430.7 | 43/45 | 99.73 |
| | Primitives | 0.00 | 0.00 | 0.0 | 8549.3 | 16182.0 | **838.2** | 41/45 | 100.00 |
| | ESDF_2cm | 2.59 | 0.00 | 17,869 | 9237.4 | 16174.7 | 1325.4 | 42/45 | 99.97 |
| | VoxelGrid_2cm | 1.73 | 0.00 | 659.9 | 11809.6 | 16274.6 | 3009.1 | 35/45 | 99.73 |
| | CAPT_Morton | 159.75 | 2.71 | 109,969 | 30450.5 | 55826.5 | 19164.2 | 45/45 | 99.63 |
| | CAPT_CenterVox | 454.67 | 0.85 | 270,614 | 50398.1 | 82630.2 | 24976.3 | 43/45 | 99.73 |

### Per-Robot Voxel-Width Sweep (Median RRTC Plan Time in µs)

| Robot | Structure | 0.06 m | 0.08 m | 0.10 m | 0.12 m | 0.15 m | 0.20 m | 0.30 m | 0.50 m |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Panda | MVT | 133.1 | 117.4 | 109.1 | **97.5** | 102.9 | 124.8 | 236.5 | 518.6 |
| Panda | FlatMVT | 157.0 | 129.0 | 115.0 | 102.7 | **99.0** | 120.3 | 250.6 | 512.5 |
| UR5 | MVT | 115.4 | 113.9 | 105.6 | **79.6** | 87.8 | 109.6 | 221.3 | 368.5 |
| UR5 | FlatMVT | 182.9 | 126.7 | 117.1 | 93.9 | **79.4** | 104.2 | 215.9 | 398.8 |
| Fetch | MVT | 5697.6 | 5355.0 | **4822.7** | 5565.4 | 6000.1 | 8822.6 | 16695.8 | 36409.3 |
| Fetch | FlatMVT | 6994.5 | 5152.9 | **4743.7** | 5661.1 | 6131.9 | 8786.4 | 16163.5 | 35407.0 |
| Baxter | MVT | 7207.8 | 6902.6 | **6721.0** | 6835.3 | 7309.6 | 8116.6 | 12176.8 | 25628.5 |
| Baxter | FlatMVT | 7170.1 | 6891.8 | **6690.3** | 6820.7 | 7293.1 | 8100.0 | 12137.8 | 25903.9 |

---

## 2. Issue `#129` Indoor Apartment (10m × 10m × 3m, 149-Sphere Mobile Manipulator)

| Resolution (Grid / Surface Pts) | Method | Build (ms) | Mem (MB) | Near State (µs) | Colliding State (µs) | Notes |
|---|---|---:|---:|---:|---:|---|
| **5.0 cm** (200×200×60 / 231k pts) | **DistanceGrid (ESDF)** | **0.00** (EDT 76) | 9.16 | **0.81** | **0.10** | Zero-copy if ESDF exists |
| | **FlatMVT (raw surf)** | **3.87** | 3.46 | **1.83** | **0.29** | **4.75× faster than CAPT** |
| | **MVT (raw surf)** | 4.18 | 3.48 | **1.86** | 0.36 | **4.68× faster than CAPT** |
| | MutableMVT (raw surf) | 5.54 | 5.98 | 1.92 | 0.38 | 10k-pt insert: **0.29 ms** |
| | VoxelGrid (BitMap) | 2.84 | **0.32** | 9.15 | 0.89 | **29× less RAM than ESDF** |
| | CAPT (raw surf) | 1305.92 | 727.74 | 8.70 | 1.05 | 337× slower build |
| **2.5 cm** (400×400×120 / 943k pts) | **DistanceGrid (ESDF)** | **0.00** (EDT 682) | 73.24 | **1.03** | **0.13** | |
| | **FlatMVT (raw surf)** | **14.66** | 11.61 | **1.72** | **0.28** | 47× faster than 3D EDT |
| | **MVT (raw surf)** | 17.90 | 11.63 | **1.74** | 0.37 | |
| | MutableMVT (raw surf) | 19.17 | 14.13 | 1.80 | 0.40 | 10k-pt insert: **0.25 ms** |
| | VoxelGrid (BitMap) | 23.15 | **2.52** | 6.74 | 0.45 | **29× less RAM than ESDF** |
| **2.0 cm** (500×500×150 / 1.48M pts) | **DistanceGrid (ESDF)** | **0.00** (EDT 1242) | 143.05 | **1.09** | **0.14** | |
| | **MVT (raw surf)** | 35.81 | 17.80 | **1.71** | 0.37 | Within **1.57×** of ESDF |
| | **FlatMVT (raw surf)** | **28.20** | 17.78 | **1.80** | **0.30** | 44× faster than 3D EDT |
| | MutableMVT (raw surf) | 33.36 | 18.80 | 1.77 | 0.39 | 10k-pt insert: **0.26 ms** |
| | VoxelGrid (BitMap) | 42.96 | **5.84** | 7.11 | 0.48 | **24.5× less RAM than ESDF** |

---

## 3. Pure C++ Panda Sphere-Cage Planning (30 Trials, RRTC + Simplify)

| Environment | Build (ms) | Mem (KB) | Plan Med (µs) | Plan Avg (µs) | Simp Med (µs) | Agreement (%) |
|---|---:|---:|---:|---:|---:|---:|
| Primitives (14 spheres) | 0.00 | 2.6 | 178.2 | 244.4 | 238.6 | 100.00 |
| **DistanceGrid (2 cm ESDF)** | 3.99 | 6348.4 | **381.1** | **515.7** | **375.6** | 99.66 |
| **MVT (0.15 m)** | 0.26 | **177.2** | **613.6** | **774.9** | **766.1** | **99.72** |
| **FlatMVT (0.15 m)** | **0.22** | 177.5 | **623.2** | **790.4** | 833.2 | **99.72** |
| MutableMVT (0.15 m) | 0.31 | 215.0 | 631.8 | 802.6 | 784.4 | 99.72 |
| CAPT (14k pts) | 33.88 | 16242.5 | 1140.2 | 1383.1 | 1339.5 | 99.64 |
| VoxelGrid (2 cm) | 1.16 | 236.5 | 4555.3 | 4724.4 | 3082.1 | 98.48 |

---

## 4. Scattered-Batch `#110` Optimization Ablation (4m × 4m × 2.5m Room)

| N_pts | Structure | Build (ms) | Mem (MB) | SIMD (ns/batch) | SIMD (ns/sphere) | Scalar (ns/sphere) |
|---:|---|---:|---:|---:|---:|---:|
| 50,000 | CAPT | 220.05 | 127.30 | 399.2 | 49.9 | 155.5 |
| 50,000 | MVT | 1.28 | 0.69 | 191.5 | 23.9 | 67.1 |
| 50,000 | FlatMVT_Base (flat only) | 1.14 | 0.70 | 170.3 | 21.3 | 62.4 |
| 50,000 | FlatMVT_Morton (+Morton) | 1.32 | 0.70 | 173.6 | 21.7 | 62.0 |
| 50,000 | FlatMVT_Radial (+Radial) | 1.32 | 0.70 | 218.1 | 27.3 | 83.9 |
| 50,000 | **FlatMVT_Gather (+Flat+Morton+Gather)** | **1.30** | **0.70** | **90.5** | **11.3** | **61.1** |
| 50,000 | VoxelGrid (5 cm) | 0.55 | 0.054 | 171.0 | 21.4 | 75.7 |
| 50,000 | **ESDF (5 cm / 2.5 cm)** | **0.00** (EDT 15 / 120) | 1.52 / 11.88 | **53.0 / 61.9** | **6.6 / 7.7** | — |
| 200,000 | **FlatMVT_Gather** | **4.65** | **2.42** | **64.7** | **8.1** | **61.8** |
| 200,000 | **ESDF (5 cm / 2.5 cm)** | **0.00** (EDT 14 / 116) | 1.52 / 11.88 | **54.9 / 62.7** | **6.9 / 7.8** | — |
