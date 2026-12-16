"""
===============================================================================
Paper #3: Second-Moment Evolution and Spatial Purity in Non-Paraxial and
Aberrated Systems
Author: Kenneth A. Menard
File: cawoptics.py
Master Publication Figure Generator (Fast Vector PDF Edition)
===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    gaussian_filter = None

# =============================================================================
# GLOBAL AESTHETICS: Bold, crisp fonts optimized for journal layout
# =============================================================================
plt.rcParams.update({
    'font.size': 12.0,
    'font.family': 'sans-serif',
    'axes.labelsize': 13.5,
    'axes.titlesize': 13.5,
    'xtick.labelsize': 11.5,
    'ytick.labelsize': 11.5,
    'legend.fontsize': 10.5,
    'lines.linewidth': 2.2,
    'figure.dpi': 300,
    'mathtext.fontset': 'cm'
})


# =============================================================================
# 1. OPTICAL CAW SOLVER WITH (mu, M^2, S, N_W) DIAGNOSTICS
# =============================================================================
class OpticalCAWSolver:
    def __init__(self, Nx, Nkx, Lx, kx_max, wavelength=0.6328, n0=1.0):
        self.Nx, self.Nkx = Nx, Nkx
        self.Lx, self.kx_max = Lx, kx_max
        self.wavelength, self.n0 = wavelength, n0
        self.k0 = 2.0 * np.pi / wavelength

        self.x = np.linspace(-Lx / 2.0, Lx / 2.0, Nx, endpoint=False)
        self.kx = np.linspace(-kx_max, kx_max, Nkx, endpoint=False)
        self.dx = Lx / Nx
        self.dkx = 2.0 * kx_max / Nkx
        self.dA = self.dx * self.dkx

        self.xi = 2.0 * np.pi * np.fft.fftfreq(Nx, d=self.dx)
        self.eta = 2.0 * np.pi * np.fft.fftfreq(Nkx, d=self.dkx)

        self.X, self.KX = np.meshgrid(self.x, self.kx, indexing='ij')
        self.XI, self.KX_grid = np.meshgrid(self.xi, self.kx, indexing='ij')
        self.X_grid, self.ETA = np.meshgrid(self.x, self.eta, indexing='ij')

        self.Phi_T = None
        self.Phi_V_half = None
        self.A_mask = None

    def compile_free_space_helmholtz(self, dz, apply_filter=True, p_cut_factor=1.25):
        k_plus = self.KX_grid + 0.5 * self.XI
        k_minus = self.KX_grid - 0.5 * self.XI
        k0_n0 = self.k0 * self.n0
        k0_n0_sq = k0_n0**2

        kz_plus = np.sqrt(k0_n0_sq - k_plus**2 + 0j)
        kz_minus = np.sqrt(k0_n0_sq - k_minus**2 + 0j)
        Delta_kz = kz_plus - np.conj(kz_minus)
        self.Phi_T = np.exp(+1j * dz * Delta_kz)

        if apply_filter:
            p_cut = p_cut_factor * k0_n0
            p_abs_p = np.abs(k_plus)
            p_abs_m = np.abs(k_minus)
            filt_p = np.where(
                p_abs_p > k0_n0,
                np.exp(-np.clip(((p_abs_p - k0_n0) / (p_cut - k0_n0))**8, 0.0, 700.0)),
                1.0
            )
            filt_m = np.where(
                p_abs_m > k0_n0,
                np.exp(-np.clip(((p_abs_m - k0_n0) / (p_cut - k0_n0))**8, 0.0, 700.0)),
                1.0
            )
            self.Phi_T *= (filt_p * filt_m)

    def compile_paraxial_kinetic(self, dz):
        Delta_kz_parax = - (self.KX_grid * self.XI) / (self.k0 * self.n0)
        self.Phi_T = np.exp(+1j * dz * Delta_kz_parax)

    def compile_absorbing_boundary(self, x_abs_frac=0.90, m_abs=8):
        x_abs = x_abs_frac * (self.Lx / 2.0)
        self.A_mask = np.exp(-np.clip((self.X / x_abs)**(2 * m_abs), 0.0, 700.0))

    def apply_thin_phase_screen_exact(self, W, phase_func):
        x_plus = self.X_grid + 0.5 * self.ETA
        x_minus = self.X_grid - 0.5 * self.ETA
        Delta_S = phase_func(x_plus) - phase_func(x_minus)
        Phi_screen = np.exp(-1j * self.k0 * Delta_S)
        W_eta = np.fft.fft(W, axis=1) * Phi_screen
        return np.real(np.fft.ifft(W_eta, axis=1))

    def step(self, W, apply_mask=False):
        W = np.real(np.fft.ifft(np.fft.fft(W, axis=0) * self.Phi_T, axis=0))
        if apply_mask and self.A_mask is not None:
            W *= self.A_mask
        return W

    def build_modal_wigner(self, weights, w0):
        r2 = 2.0 * (self.X / w0)**2 + 0.5 * (self.KX * w0)**2
        u = 2.0 * r2
        exp_factor = np.exp(-np.clip(r2, 0.0, 700.0)) / np.pi

        W = np.zeros_like(self.X)
        L_prev2 = np.ones_like(u)
        L_prev1 = 1.0 - u

        for n, w_n in enumerate(weights):
            if n == 0:
                L_n = L_prev2
            elif n == 1:
                L_n = L_prev1
            else:
                L_n = ((2 * n - 1 - u) * L_prev1 - (n - 1) * L_prev2) / n
                L_prev2, L_prev1 = L_prev1, L_n

            if w_n != 0.0:
                W += w_n * ((-1)**n) * exp_factor * L_n
        return W

    def build_thermal_wigner(self, w0, M2_target):
        r2 = 2.0 * (self.X / w0)**2 + 0.5 * (self.KX * w0)**2
        return (1.0 / (np.pi * M2_target)) * np.exp(-np.clip(r2 / M2_target, 0.0, 700.0))

    def measure_state_metrics(self, W):
        P = np.sum(W) * self.dA
        Wn = W / P

        mu = 2.0 * np.pi * np.sum(Wn**2) * self.dA
        nu = np.sqrt(max(0.0, mu))

        x_mean = np.sum(self.X * Wn) * self.dA
        kx_mean = np.sum(self.KX * Wn) * self.dA
        dx_c = self.X - x_mean
        dkx_c = self.KX - kx_mean

        V_xx = np.sum((dx_c**2) * Wn) * self.dA
        V_kk = np.sum((dkx_c**2) * Wn) * self.dA
        V_xk = np.sum((dx_c * dkx_c) * Wn) * self.dA

        det_V = max(0.0, V_xx * V_kk - V_xk**2)
        M2 = 2.0 * np.sqrt(det_V)
        negativity = 0.5 * (np.sum(np.abs(Wn)) * self.dA - 1.0)

        return {
            "P": P, "mu": mu, "nu": nu, "M2": M2,
            "G": mu * M2, "negativity": max(0.0, negativity),
            "V_xx": V_xx, "V_kk": V_kk
        }

    def measure_modal_strehl(self, W, W_ref):
        Wn = W / (np.sum(W) * self.dA)
        Wn_ref = W_ref / (np.sum(W_ref) * self.dA)
        return 2.0 * np.pi * np.sum(Wn * Wn_ref) * self.dA

    def optimize_gaussian_strehl(self, W, w_ref_grid):
        best_S, best_w = 0.0, w_ref_grid[0]
        for w_ref in w_ref_grid:
            W_ref = self.build_modal_wigner([1.0], w_ref)
            S_val = self.measure_modal_strehl(W, W_ref)
            if S_val > best_S:
                best_S, best_w = S_val, w_ref
        return best_S, best_w


# =============================================================================
# 2. BENCHMARK FIGURE GENERATORS
# =============================================================================
def generate_figure_1():
    """Figure 1: Evanescent Purification, Kinetic Dip & Drift, and Raw (mu, M^2) Trajectory."""
    print("\n[1/3] Generating Figure 1 (Clean 3-Panel Dynamics)...")
    wavelength = 0.6328
    k0 = 2.0 * np.pi / wavelength
    dz = 0.02 * wavelength
    z_max = 3.0 * wavelength
    n_steps = int(round(z_max / dz))

    solver = OpticalCAWSolver(1024, 512, Lx=50.0, kx_max=2.8 * k0, wavelength=wavelength)
    solver.compile_absorbing_boundary(x_abs_frac=0.90, m_abs=8)

    w0 = 0.35 * wavelength
    W_init = solver.build_thermal_wigner(w0=w0, M2_target=2.5)

    # 1. Non-Paraxial Helmholtz CAW
    solver.compile_free_space_helmholtz(dz)
    W_caw = W_init.copy()
    z_arr, mu_caw, M2_caw = [], [], []
    for step_idx in range(n_steps + 1):
        m = solver.measure_state_metrics(W_caw)
        z_arr.append(step_idx * dz / wavelength)
        mu_caw.append(m["mu"])
        M2_caw.append(m["M2"])
        if step_idx < n_steps:
            W_caw = solver.step(W_caw, apply_mask=True)

    # 2. Paraxial Fresnel Propagation
    solver.compile_paraxial_kinetic(dz)
    W_bpm = W_init.copy()
    mu_bpm, M2_bpm = [], []
    for step_idx in range(n_steps + 1):
        m = solver.measure_state_metrics(W_bpm)
        mu_bpm.append(m["mu"])
        M2_bpm.append(m["M2"])
        if step_idx < n_steps:
            W_bpm = solver.step(W_bpm, apply_mask=False)

    print(f"  Init (z=0):       mu={mu_caw[0]:.4f}, M^2={M2_caw[0]:.4f}")
    print(f"  Min M^2 dip:      M^2={min(M2_caw):.4f}")
    print(f"  CAW (z=3 lambda): mu={mu_caw[-1]:.4f}, M^2={M2_caw[-1]:.4f}")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.8, 3.2), layout='constrained')

    ax1.plot(z_arr, mu_caw, color='#d62728', lw=2.4, label='Helmholtz CAW')
    ax1.plot(z_arr, mu_bpm, color='#1b4f72', ls='--', lw=2.2, label='Paraxial Fresnel')
    ax1.set_xlabel(r'Propagation Distance $z / \lambda_0$')
    ax1.set_ylabel(r'Spatial Purity $\mu(z)$')
    ax1.set_xlim(0.0, 3.0)
    ax1.set_title(r'(a) Evanescent Purification', pad=6, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(loc='lower right', framealpha=0.92)

    ax2.plot(z_arr, M2_caw, color='#d62728', lw=2.4, label='Helmholtz CAW')
    ax2.plot(z_arr, M2_bpm, color='#1b4f72', ls='--', lw=2.2, label='Paraxial Fresnel')
    ax2.set_xlabel(r'Propagation Distance $z / \lambda_0$')
    ax2.set_ylabel(r'Beam Quality Factor $M^2(z)$')
    ax2.set_xlim(0.0, 3.0)
    ax2.set_title(r'(b) Kinetic $M^2$ Dip & Drift', pad=6, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(loc='upper left', framealpha=0.92)

    ax3.plot(M2_caw, mu_caw, color='#d62728', lw=2.6, label='Helmholtz CAW')
    ax3.scatter(M2_caw[0], mu_caw[0], color='#1b4f72', s=70, zorder=6, label=r'Start / Paraxial ($z=0$)')
    ax3.scatter(M2_caw[-1], mu_caw[-1], color='#d62728', marker='>', s=75, zorder=6)
    ax3.set_xlabel(r'Beam Quality Factor $M^2$')
    ax3.set_ylabel(r'Spatial Purity $\mu$')
    ax3.set_xlim(1.8, max(M2_caw) * 1.06)
    ax3.set_ylim(0.385, 0.530)
    ax3.set_title(r'(c) $(\mu, M^2)$ Phase Trajectory', pad=6, fontweight='bold')
    ax3.grid(True, linestyle='--', alpha=0.35)
    ax3.legend(loc='lower right', framealpha=0.92)

    plt.savefig('fig1_nonparaxial_mum2.pdf', format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved clean 3-panel 'fig1_nonparaxial_mum2.pdf'")


def generate_figure_2():
    """Figure 2: Caustic Topology Breakdown at M^2 = 3 (Unaliased 8.0 k0, 1536x2048)."""
    print("\n[2/3] Generating Figure 2 (Unaliased 8.0 k0 Caustic Topology)...")
    wavelength = 0.6328
    k0 = 2.0 * np.pi / wavelength
    solver = OpticalCAWSolver(1536, 2048, Lx=60.0, kx_max=8.0 * k0, wavelength=wavelength)

    w_beam = 6.0
    f, C4, C6 = 30.0, 2.0e-4, 5.0e-7
    S_aberr = lambda x: -(x**2 / (2.0 * f)) + C4 * (x**4) + C6 * (x**6)

    states = [
        ("State A (Pure HG1)",         solver.build_modal_wigner([0.0, 1.0], w_beam)),
        ("State B (50/50 HG0+HG2)",    solver.build_modal_wigner([0.5, 0.0, 0.5], w_beam)),
        ("State C (Gaussian Thermal)", solver.build_thermal_wigner(w_beam, M2_target=3.0)),
        ("State D (Triangular N=4)",   solver.build_modal_wigner([0.4, 0.3, 0.2, 0.1], w_beam)),
    ]

    n_steps = 30
    dz = f / n_steps
    solver.compile_free_space_helmholtz(dz)
    w_ref_grid = np.linspace(0.5, 3.0, 26)

    fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.8), layout='constrained')
    axes = axes.ravel()

    # Crop visualization to visible region |x|<=13 um, |kx/k0|<=1.0 (metrics computed on full grid)
    ix = np.abs(solver.x) <= 13.0
    ik = np.abs(solver.kx / k0) <= 1.0
    x_sub = solver.x[ix]
    kx_sub = solver.kx[ik]
    KX_sub = solver.KX_grid[np.ix_(ix, ik)]
    extent_box = [
        x_sub[0] - 0.5 * solver.dx,
        x_sub[-1] + 0.5 * solver.dx,
        (kx_sub[0] - 0.5 * solver.dkx) / k0,
        (kx_sub[-1] + 0.5 * solver.dkx) / k0
    ]

    focal_records = {}
    for idx, (name, W_in) in enumerate(states):
        W_lens = solver.apply_thin_phase_screen_exact(W_in, S_aberr)
        m0 = solver.measure_state_metrics(W_lens)
        W_foc = W_lens.copy()
        for _ in range(n_steps):
            W_foc = solver.step(W_foc)

        mf = solver.measure_state_metrics(W_foc)
        S_opt, _ = solver.optimize_gaussian_strehl(W_foc, w_ref_grid)
        nu_disp = np.sqrt(round(mf['mu'], 3))
        print(f"  {name:27s}: M2(0+)={m0['M2']:.2f} | mu={mf['mu']:.4f}, Neg={mf['negativity']:.4f}, "
              f"S={S_opt:.4f} <= nu={nu_disp:.3f}")
        focal_records[name] = (mf['mu'], S_opt)

        ax = axes[idx]
        W_norm = W_foc / np.max(np.abs(W_foc))
        W_sub = W_norm[np.ix_(ix, ik)]

        ax.imshow(
            W_sub.T, origin='lower', aspect='auto', extent=extent_box,
            cmap='coolwarm', vmin=-0.5, vmax=1.0, interpolation='bilinear'
        )

        if gaussian_filter is not None:
            W_env = gaussian_filter(np.abs(W_sub), sigma=(8.4, 2.8))
        else:
            W_env = np.abs(W_sub)

        mask = (W_env >= 0.020) & (np.abs(KX_sub / k0) <= 0.38)
        W_contour = np.where(mask, W_sub, np.nan)

        if mf['negativity'] > 1e-4:
            ax.contour(
                x_sub[::4], (kx_sub / k0)[::2], W_contour[::4, ::2].T,
                levels=[0.0], colors='black', linewidths=0.65, alpha=0.85
            )

        title_str = (
            f"{name}\n"
            + rf"$\mu={mf['mu']:.3f},\; \mathcal{{N}}_W={mf['negativity']:.3f},\; \mathcal{{S}}={S_opt:.3f} \leq \nu={nu_disp:.3f}$"
        )
        ax.set_title(title_str, pad=5, fontsize=12.0, fontweight='bold')
        ax.set_xlabel(r"Position $x$ [$\mu\mathrm{m}$]", fontsize=12.5)
        ax.set_ylabel(r"$k_x / k_0$", fontsize=12.5)
        ax.set_xlim(-12, 12)
        ax.set_ylim(-0.8, 0.8)
        ax.tick_params(axis='both', labelsize=11.0)

    plt.savefig('fig2_caustic_coherence.pdf', format='pdf', dpi=200, bbox_inches='tight')
    plt.close()
    print("  -> Saved lightweight 'fig2_caustic_coherence.pdf'")
    return focal_records


def generate_figure_3(focal_records):
    """Figure 4 (file fig3_compensation_strehl.pdf): Aberration Compensation (8.0 k0) & Coupling Bound."""
    print("\n[3/3] Generating Figure 3 (8.0 k0 Aberration Compensation & Modal Coupling)...")
    wavelength = 0.6328
    k0 = 2.0 * np.pi / wavelength
    solver = OpticalCAWSolver(512, 2048, Lx=60.0, kx_max=8.0 * k0, wavelength=wavelength)

    w_beam = 6.0
    f, C4_lens, C6_lens = 30.0, 2.0e-4, 5.0e-7
    S_lens = lambda x: -(x**2 / (2.0 * f)) + C4_lens * (x**4) + C6_lens * (x**6)

    states_dict = {
        r"State A ($\mu=1.0$)":   (solver.build_modal_wigner([0.0, 1.0], w_beam), '#1f77b4', 'o'),
        r"State B ($\mu=0.50$)":  (solver.build_modal_wigner([0.5, 0.0, 0.5], w_beam), '#2ca02c', 's'),
        r"State C ($\mu=0.33$)":  (solver.build_thermal_wigner(w_beam, M2_target=3.0), '#d62728', '^'),
        r"State D ($\mu=0.30$)":  (solver.build_modal_wigner([0.4, 0.3, 0.2, 0.1], w_beam), '#ff7f0e', 'D'),
    }

    gamma_sweep = np.linspace(0.0, 1.05, 12)
    trajectories = {}

    for name, (W_base, color, marker) in states_dict.items():
        m2_list, mu_list = [], []
        for gamma in gamma_sweep:
            S_eff = lambda x, g=gamma: S_lens(x) - g * C4_lens * (x**4)
            W_screen = solver.apply_thin_phase_screen_exact(W_base, S_eff)
            m = solver.measure_state_metrics(W_screen)
            m2_list.append(m["M2"])
            mu_list.append(m["mu"])
        trajectories[name] = (np.array(mu_list), np.array(m2_list), color, marker)

    M2_in_B = trajectories[r"State B ($\mu=0.50$)"][1][0]
    Phi_AO_B = (M2_in_B - 3.0) / (M2_in_B - 2.0)
    print(f"  State B (8.0 k0): M2_in={M2_in_B:.4f}, Phi_AO={Phi_AO_B:.4f}")

    mu_cont = np.linspace(1e-3, 1.0, 1000)
    S_universal_upper = np.sqrt(mu_cont)
    S_gaussian_thermal = 2.0 * mu_cont / (1.0 + mu_cont)
    S_equal_modes = mu_cont

    bench_data = [
        ("A", *focal_records["State A (Pure HG1)"],         '#1f77b4', 'o'),
        ("B", *focal_records["State B (50/50 HG0+HG2)"],    '#2ca02c', 's'),
        ("C", *focal_records["State C (Gaussian Thermal)"], '#d62728', '^'),
        ("D", *focal_records["State D (Triangular N=4)"],   '#ff7f0e', 'D'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4), layout='constrained')

    # --- Subplot (a) ---
    m2_grid = np.linspace(1.0, 56.0, 600)
    ax1.plot(m2_grid, 1.0 / m2_grid, color='black', lw=1.6, ls='-', label=r'Gaussian: $\mu M^2 = 1$')
    ax1.plot(m2_grid, 8.0 / (9.0 * m2_grid), color='gray', lw=1.6, ls='--', label=r'Floor: $\mu M^2 = 8/9$')

    for name, (mu_vals, m2_vals, col, mark) in trajectories.items():
        ax1.plot(m2_vals, mu_vals, color=col, lw=2.2)
        ax1.scatter(m2_vals[0], mu_vals[0], color=col, marker=mark, s=45, zorder=5)
        ax1.scatter(m2_vals[-2], mu_vals[-2], color=col, marker=mark, s=45, facecolors='none', lw=1.8, zorder=5)

    ax1.axvline(2.0, color='#2ca02c', ls=':', lw=1.5)
    ax1.annotate(r'$M^2_{\mathrm{pas}}=2$', xy=(2.0, 0.53), xytext=(6.5, 0.65),
                 fontsize=9.5, color='#2ca02c',
                 arrowprops=dict(arrowstyle="->", color='#2ca02c', lw=1.2))

    ax1.set_xlabel(r'Beam Quality $M^2$')
    ax1.set_ylabel(r'Spatial Purity $\mu$')
    ax1.set_xlim(1.0, 55.0)
    ax1.set_ylim(0.18, 1.06)
    ax1.set_title(r'(a) Trajectories in $(\mu, M^2)$ Plane', pad=6, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(loc='upper right', fontsize=8.8, framealpha=0.92)

    # --- Subplot (b) ---
    ax2.plot(mu_cont, S_universal_upper, color='#1b4f72', lw=2.4,
             label=r'Ceiling: $\mathcal{S} \leq \sqrt{\mu} = \nu$')
    ax2.plot(mu_cont, S_gaussian_thermal, color='#d62728', ls='--', lw=2.0,
             label=r'Gaussian: $2\mu/(1+\mu)$')
    ax2.plot(mu_cont, S_equal_modes, color='gray', ls=':', lw=1.5,
             label=r'Equal modes ($\mathcal{S} = \mu$)')

    for lbl, mu_v, s_v, col, mark in bench_data:
        ax2.scatter(mu_v, s_v, color=col, marker=mark, s=55, zorder=6,
                    label=rf'State {lbl} ($\mathcal{{S}}={s_v:.2f}$)')

    ax2.set_xlabel(r'Spatial Purity $\mu$')
    ax2.set_ylabel(r'Modal Coupling $\mathcal{S}$')
    ax2.set_xlim(0.0, 1.05)
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_title(r'(b) Modal Coupling Bound $\mathcal{S} \leq \nu$', pad=6, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(loc='lower right', fontsize=8.2, framealpha=0.92)

    plt.savefig('fig3_compensation_strehl.pdf', format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print("  -> Saved 'fig3_compensation_strehl.pdf'")


def run_convergence_audit():
    print("\n" + "=" * 85)
    print("RUNNING TABLE 3 CONVERGENCE, BANDWIDTH & DOMAIN AUDIT (States A, C, D)")
    print("=" * 85)
    wavelength = 0.6328
    k0 = 2.0 * np.pi / wavelength
    w_beam, f, C4, C6 = 6.0, 30.0, 2.0e-4, 5.0e-7
    S_aberr = lambda x: -(x**2 / (2.0 * f)) + C4 * (x**4) + C6 * (x**6)

    configs = [
        ("256x256, Lx=60, 2k0",     256,  256,  60.0, 2.0, 1.25),
        ("512x512, Lx=60, 2k0",     512,  512,  60.0, 2.0, 1.25),
        ("1024x1024, Lx=60, 2k0",  1024, 1024,  60.0, 2.0, 1.25),
        ("512x512, Lx=60, p=1.50",  512,  512,  60.0, 2.0, 1.50),
        ("1536x2048, Lx=60, 8k0",  1536, 2048,  60.0, 8.0, 1.25),
        ("768x512, Lx=90, 2k0",     768,  512,  90.0, 2.0, 1.25),
        ("1024x512, Lx=120, 2k0",  1024,  512, 120.0, 2.0, 1.25),
        ("1280x512, Lx=150, 2k0",  1280,  512, 150.0, 2.0, 1.25),
    ]
    for label, Nx, Nkx, Lx, kfac, pcut in configs:
        s = OpticalCAWSolver(Nx, Nkx, Lx=Lx, kx_max=kfac * k0, wavelength=wavelength)
        s.compile_free_space_helmholtz(f / 30.0, p_cut_factor=pcut)
        inputs = [
            s.build_modal_wigner([0.0, 1.0], w_beam),           # State A
            s.build_thermal_wigner(w_beam, 3.0),                # State C
            s.build_modal_wigner([0.4, 0.3, 0.2, 0.1], w_beam)  # State D
        ]
        res = []
        for W0 in inputs:
            W = s.apply_thin_phase_screen_exact(W0, S_aberr)
            for _ in range(30):
                W = s.step(W)
            m = s.measure_state_metrics(W)
            box = np.abs(s.X) <= 30.0
            Wn_box = W[box] / (np.sum(W) * s.dA)
            N_box = 0.5 * (np.sum(np.abs(Wn_box)) * s.dA - np.sum(Wn_box) * s.dA)
            res.append(f"({m['mu']:.3f},{m['negativity']:.3f},b30={N_box:.3f})")
        print(f"{label:24s} | A:{res[0]} | C:{res[1]} | D:{res[2]}")


# =============================================================================
# 3. MAIN RUNNER
# =============================================================================
if __name__ == "__main__":
    generate_figure_1()
    focal_recs = generate_figure_2()
    generate_figure_3(focal_recs)
    run_convergence_audit()