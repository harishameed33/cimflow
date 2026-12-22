# CiMFlow 0.4 validation (22 Dec 2026)

Default settings: `scheme="rk3"` (SSP-RK3, third-order upwind advection, projection at every stage, automatic
sub-stepping) and `wall="sharp"` (no-slip exactly on the body surface). New in 0.4: `StretchedDomain`, a grid of
uniform fine cells around the body that grow smoothly outside it. The square-cylinder benchmark now uses it by
default.

**Validated range:** Taylor–Green vortex, lid-driven cavity at Re 100, 400 and 1000, and the fixed square
cylinder at Re 100. Other Reynolds numbers for the square have not been validated.

| benchmark | result | criterion | verdict |
|---|---|---|---|
| Taylor–Green vortex | velocity error 3.4e-6 at 128²; pressure second order | order ≥ 0.9 | PASS |
| Cavity Re 100 (128²) | max \|Δu\| 0.0049, max \|Δv\| 0.0089 vs Ghia | ≤ 0.03 | PASS |
| Cavity Re 400 (128²) | max \|Δu\| 0.0018, max \|Δv\| 0.0037 | ≤ 0.03 | PASS |
| Cavity Re 1000 (128²) | max \|Δu\| 0.0063, max \|Δv\| 0.0077 | ≤ 0.03 | PASS |
| Square Re 100, stretched D/40 | St 0.1482, CD 1.471: +1.5 % and +0.8 % outside the range 0.144–0.146 / 1.444–1.460 | within 5 % | PASS |

## Stretched grid checks

* **Same answer as the uniform grid.** With `ratio=1` the stretched code reproduces the uniform solver to 1e-13
  in CD, CL and velocity. On the square at D/20 the stretched grid (227 × 166 cells) gives the same St and CD as
  the uniform grid (420 × 360 cells) to 4 digits.
* **Exact pressure solve.** The fast stretched solver agrees with a sparse LU solve to 2e-13, and the velocity
  stays divergence-free to 1e-14.
* **Cost.** Square at Re 100, D/40 in the core: 375 × 256 = 96 000 cells instead of 604 800 on a uniform D/40
  grid; about 25 minutes for t* = 200 on 4 cores.

## Square cylinder at Re 100 (domain of Sohankar et al. 1999: blockage 5.6 %, statistics over t* = 100–200)

| grid | cells | dt* | St | CD | CL rms |
|---|---|---|---|---|---|
| uniform D/20 | 420 × 360 | 0.02 | 0.1485 | 1.484 | 0.193 |
| uniform D/30 | 630 × 540 | 0.0133 | 0.1481 | 1.474 | 0.198 |
| stretched D/20 | 227 × 166 | 0.02 | 0.1484 | 1.484 | 0.193 |
| stretched D/40 | 375 × 256 | 0.01 | 0.1482 | 1.471 | 0.198 |

Stretched grid: core box x −1.5..4.5, y −1.5..1.5 D; growth 4 % per cell outside; largest cell 0.2 D.
Reference: Sohankar, Norberg & Davidson 1998, Int. J. Numer. Meth. Fluids 26, 39 (St 0.146, CD 1.460 at 5 %
blockage; St 0.144, CD 1.444 at lower blockage). Ghia, Ghia & Shin 1982 for the cavity.

Heaving bodies have not been validated yet.
