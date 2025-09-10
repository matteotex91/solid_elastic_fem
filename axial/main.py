"""
Axisymmetric dynamic linear elasticity (cylindrical coords, axisymmetric)
- 2D (r,z) axisymmetric: unknowns u_r(r,z,t), u_z(r,z,t)
- Small-strain linear elasticity (isotropic): sigma = lambda tr(eps) I + 2 mu eps
- Equations of motion in cylindrical coordinates (axisymmetric)
- Explicit central difference time integrator (2nd order)
- Finite differences (centered)
- Simplified BCs: bottom z=0 fixed; r=0 symmetry; outer surfaces approx free
- Educational demonstrator — not a production FEM solver
"""

import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Physical parameters
# -------------------------
rho = 7800.0  # density kg/m^3
E = 2.0e11  # Young's modulus Pa
nu = 0.3  # Poisson's ratio

# Lame parameters
mu = E / (2 * (1 + nu))
_lam = E * nu / ((1 + nu) * (1 - 2 * nu))

# -------------------------
# Geometry & discretization
# -------------------------
R = 0.02  # radius (m)
H = 0.08  # height (m)

nr = 80
nz = 200
r = np.linspace(0.0, R, nr)
z = np.linspace(0.0, H, nz)
dr = r[1] - r[0]
dz = z[1] - z[0]

# time step (CFL)
c_p = np.sqrt((_lam + 2 * mu) / rho)  # approx longitudinal wave speed
cfl = 0.35
dt = cfl * min(dr, dz) / c_p
t_total = 0.0005  # total simulated time (s)
nt = int(max(1, t_total / dt))

print(
    f"Grid: {nr}x{nz}, dr={dr:.3e}, dz={dz:.3e}, dt={dt:.3e}, steps={nt}, c_p={c_p:.1f} m/s"
)

# -------------------------
# Fields (displacements)
# -------------------------
u_r = np.zeros((nr, nz))
u_z = np.zeros((nr, nz))
u_r_old = np.zeros_like(u_r)
u_z_old = np.zeros_like(u_z)

# body forces (zero here)
f_r = np.zeros_like(u_r)
f_z = np.zeros_like(u_z)


# initial pulse (axial velocity -> set u_old to create initial velocity)
def apply_initial_pulse(u_z_old, amplitude=0.01, r0=None, z0=None, sr=None, sz=None):
    if r0 is None:
        r0 = R * 0.2
    if z0 is None:
        z0 = H * 0.2
    if sr is None:
        sr = R * 0.05
    if sz is None:
        sz = H * 0.05
    Rr, Zz = np.meshgrid(r, z, indexing="ij")
    pulse = amplitude * np.exp(
        -((Rr - r0) ** 2 / (2 * sr**2) + (Zz - z0) ** 2 / (2 * sz**2))
    )
    u_z_old[:] = -pulse * dt / 2.0


apply_initial_pulse(u_z_old, amplitude=0.01)


# -------------------------
# Finite-difference helpers
# -------------------------
def dd_r(field):
    d = np.zeros_like(field)
    d[1:-1, :] = (field[2:, :] - field[:-2, :]) / (2 * dr)
    # r=0 forward difference (symmetry)
    d[0, :] = (field[1, :] - field[0, :]) / dr
    # outer radial backward diff
    d[-1, :] = (field[-1, :] - field[-2, :]) / dr
    return d


def dd_z(field):
    d = np.zeros_like(field)
    d[:, 1:-1] = (field[:, 2:] - field[:, :-2]) / (2 * dz)
    d[:, 0] = (field[:, 1] - field[:, 0]) / dz
    d[:, -1] = (field[:, -1] - field[:, -2]) / dz
    return d


# -------------------------
# Time loop
# -------------------------
snapshots = []
snapshot_times = [0.0, t_total * 0.25, t_total * 0.5, t_total * 0.75, t_total * 0.99]
next_snap_idx = 0
time = 0.0

# Precompute boolean mask for r==0
r_col = r[:, None]
is_r0 = r_col == 0.0

for step in range(int(nt)):
    # derivatives of displacements
    ur_r = dd_r(u_r)
    ur_z = dd_z(u_r)
    uz_r = dd_r(u_z)
    uz_z = dd_z(u_z)

    # strains (axisymmetric)
    eps_rr = ur_r
    # eps_tt = u_r / r ; treat r=0 separately
    with np.errstate(divide="ignore", invalid="ignore"):
        eps_tt = np.zeros_like(u_r)
        eps_tt = np.where(is_r0, ur_r, u_r / r_col)
    eps_zz = uz_z
    eps_rz = 0.5 * (ur_z + uz_r)

    tr_eps = eps_rr + eps_tt + eps_zz

    # stresses (Hooke)
    sigma_rr = _lam * tr_eps + 2 * mu * eps_rr
    sigma_tt = _lam * tr_eps + 2 * mu * eps_tt
    sigma_zz = _lam * tr_eps + 2 * mu * eps_zz
    sigma_rz = 2 * mu * eps_rz

    # divergence (cylindrical axisymmetric)
    # term1 = (1/r) ∂(r σ_rr)/∂r  -> handle r=0 specially
    r_sigma_rr = r_col * sigma_rr
    d_r_rsigma = dd_r(r_sigma_rr)
    term1 = np.where(is_r0, dd_r(sigma_rr), d_r_rsigma / r_col)

    d_z_sigma_rz = dd_z(sigma_rz)
    # div_r
    div_r = term1 + d_z_sigma_rz - np.where(is_r0, 0.0, sigma_tt / r_col)
    # at r=0 the -sigma_tt/r limit cancels appropriately; we used dd_r(sigma_rr) above

    # div_z = (1/r) ∂(r σ_rz)/∂r + ∂σ_zz/∂z
    r_sigma_rz = r_col * sigma_rz
    d_r_rsigma_rz = dd_r(r_sigma_rz)
    term_rz = np.where(is_r0, dd_r(sigma_rz), d_r_rsigma_rz / r_col)
    d_z_sigma_zz = dd_z(sigma_zz)
    div_z = term_rz + d_z_sigma_zz

    # accelerations
    a_r = div_r / rho + f_r / rho
    a_z = div_z / rho + f_z / rho

    # central difference time integration
    u_r_new = 2 * u_r - u_r_old + (dt**2) * a_r
    u_z_new = 2 * u_z - u_z_old + (dt**2) * a_z

    # BCs:
    # - bottom (z=0) fixed
    u_r_new[:, 0] = 0.0
    u_z_new[:, 0] = 0.0
    # - axis symmetry: u_r(0)=0
    u_r_new[0, :] = 0.0

    # simple sponge at top to reduce reflections
    sponge_width = int(0.05 * nz)
    if sponge_width > 0:
        for k in range(sponge_width):
            damp = 1.0 - 0.6 * (k / sponge_width) ** 2
            idx = -1 - k
            u_r_new[:, idx] *= damp
            u_z_new[:, idx] *= damp

    # advance
    u_r_old[:, :] = u_r
    u_z_old[:, :] = u_z
    u_r[:, :] = u_r_new
    u_z[:, :] = u_z_new

    time += dt
    if next_snap_idx < len(snapshot_times) and time >= snapshot_times[next_snap_idx]:
        snapshots.append((time, u_r.copy(), u_z.copy(), sigma_zz.copy()))
        next_snap_idx += 1

# final snapshot
snapshots.append((time, u_r.copy(), u_z.copy(), sigma_zz.copy()))


# -------------------------
# plotting helper
# -------------------------
def plot_snapshot(time, ur_snap, uz_snap, szz_snap, title_suffix=""):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    extent = [0, H, 0, R]
    im0 = axes[0].imshow(
        ur_snap.T, origin="lower", extent=extent, aspect="auto", interpolation="nearest"
    )
    axes[0].set_title(f"u_r (m) at t={time * 1e3:.2f} ms {title_suffix}")
    axes[0].set_xlabel("z (m)")
    axes[0].set_ylabel("r (m)")
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(
        uz_snap.T, origin="lower", extent=extent, aspect="auto", interpolation="nearest"
    )
    axes[1].set_title("u_z (m)")
    axes[1].set_xlabel("z (m)")
    axes[1].set_ylabel("r (m)")
    fig.colorbar(im1, ax=axes[1])
    im2 = axes[2].imshow(
        szz_snap.T / 1e6,
        origin="lower",
        extent=extent,
        aspect="auto",
        interpolation="nearest",
    )
    axes[2].set_title("sigma_zz (MPa)")
    axes[2].set_xlabel("z (m)")
    axes[2].set_ylabel("r (m)")
    fig.colorbar(im2, ax=axes[2])
    plt.tight_layout()
    plt.show()


# Show a subset of snapshots
for t_snap, ur_snap, uz_snap, szz_snap in snapshots[:: max(1, len(snapshots) // 4)]:
    plot_snapshot(t_snap, ur_snap, uz_snap, szz_snap)
