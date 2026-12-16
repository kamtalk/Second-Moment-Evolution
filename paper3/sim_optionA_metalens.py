"""
===============================================================================
Option A Validation: 4-Panel High-NA Metalens Suite (PAPER #3)
  - Panel (a): M^2(z) vs z/f (Coherent, mu_0 = 1)
  - Panel (b): M^2(z) vs z/f (Thermal, mu_0 = 1/3) [Locked y-axis 0 to 11.2]
  - Panel (c): Transverse beam radius w(z) = 2*sigma_x(z) vs z/f
  - Panel (d): Focal-plane intensity profiles I(x; f) [-2, 2] um (Legend upper left)
Requires: cawoptics.py in the same directory
===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from cawoptics import OpticalCAWSolver

# Aesthetic styling optimized for journal layout
plt.rcParams.update({
    'font.size': 11.0,
    'font.family': 'sans-serif',
    'axes.labelsize': 12.0,
    'axes.titlesize': 12.0,
    'xtick.labelsize': 10.5,
    'ytick.labelsize': 10.5,
    'legend.fontsize': 9.0,
    'lines.linewidth': 2.0,
    'figure.dpi': 300,
    'mathtext.fontset': 'cm'
})


def apply_classical_shear_screen(solver, W, dS_dx_func):
    """Applies ONLY k_x -> k_x + k0 * S'(x), omitting eta^3 S'''(x)/24 and higher."""
    Phi_class = np.exp(-1j * solver.k0 * solver.ETA * dS_dx_func(solver.X_grid))
    W_eta = np.fft.fft(W, axis=1) * Phi_class
    return np.real(np.fft.ifft(W_eta, axis=1))


def predict_moments_analytic_from_W(solver, W_post, z_array):
    """
    Evaluates the propagating-band covariance law for M^2(z) and w(z) = 2*sigma_x(z)
    from W_{0^+}, conditioned on the propagating manifold |k_x| < 0.999 * k0 * n0.
    """
    k_lim = 0.999 * solver.k0 * solver.n0
    prop_mask = np.abs(solver.KX) < k_lim
    P_prop = np.sum(W_post * prop_mask) * solver.dA
    Wn = np.where(prop_mask, W_post / P_prop, 0.0)

    kz = np.where(
        prop_mask,
        np.sqrt(np.maximum((solver.k0 * solver.n0)**2 - solver.KX**2, 1e-12)),
        1.0
    )
    vg = np.where(prop_mask, solver.KX / kz, 0.0)

    xm = np.sum(solver.X * Wn) * solver.dA
    km = np.sum(solver.KX * Wn) * solver.dA
    vm = np.sum(vg * Wn) * solver.dA

    dx = solver.X - xm
    dk = solver.KX - km
    dv = vg - vm

    V_xx0 = np.sum((dx**2) * Wn) * solver.dA
    V_kk0 = np.sum((dk**2) * Wn) * solver.dA
    V_xk0 = np.sum((dx * dk) * Wn) * solver.dA
    V_xv0 = np.sum((dx * dv) * Wn) * solver.dA
    V_kv0 = np.sum((dk * dv) * Wn) * solver.dA
    V_vv0 = np.sum((dv**2) * Wn) * solver.dA

    M2_list, w_list = [], []
    for z in z_array:
        V_xx = V_xx0 + 2.0 * z * V_xv0 + (z**2) * V_vv0
        V_xk = V_xk0 + z * V_kv0
        V_kk = V_kk0
        det_V = max(0.0, V_xx * V_kk - V_xk**2)
        M2_list.append(2.0 * np.sqrt(det_V))
        w_list.append(2.0 * np.sqrt(max(0.0, V_xx)))
    return np.array(M2_list), np.array(w_list)


def compute_fwhm(x, I_x):
    """Computes full width at half maximum via linear interpolation."""
    half = 0.5 * np.max(I_x)
    idx_peak = np.argmax(I_x)
    left = np.where(I_x[:idx_peak] <= half)[0]
    right = np.where(I_x[idx_peak:] <= half)[0]
    if len(left) == 0 or len(right) == 0:
        return np.nan
    il = left[-1]
    x_left = x[il] + (half - I_x[il]) * (x[il + 1] - x[il]) / (I_x[il + 1] - I_x[il])
    ir = idx_peak + right[0]
    x_right = x[ir - 1] + (half - I_x[ir - 1]) * (x[ir] - x[ir - 1]) / (I_x[ir] - I_x[ir - 1])
    return x_right - x_left


def run_optionA_metalens_4panel():
    wavelength = 0.6328
    n0 = 1.0
    k0 = 2.0 * np.pi / wavelength

    # High-NA metalens parameters
    f = 8.0
    sigma_x = 3.2
    w_eff = 2.0 * sigma_x
    C4_err = 2.0e-4

    solver = OpticalCAWSolver(
        Nx=768, Nkx=1024, Lx=48.0, kx_max=2.8 * k0,
        wavelength=wavelength, n0=n0
    )
    solver.compile_absorbing_boundary(x_abs_frac=0.90, m_abs=8)

    n_steps_f = 32
    n_steps_tot = 44  # Propagate to z = 1.375 * f
    dz = f / n_steps_f
    z_grid = np.arange(n_steps_tot + 1) * dz
    solver.compile_free_space_helmholtz(dz, apply_filter=True, p_cut_factor=1.25)

    S_hyp = lambda x: n0 * (f - np.sqrt(x**2 + f**2))
    dS_hyp = lambda x: -n0 * x / np.sqrt(x**2 + f**2)

    S_par = lambda x: -n0 * (x**2) / (2.0 * f)
    dS_par = lambda x: -n0 * x / f

    S_hyp_ab = lambda x: S_hyp(x) + C4_err * (x**4)
    dS_hyp_ab = lambda x: dS_hyp(x) + 4.0 * C4_err * (x**3)

    W_coh = solver.build_modal_wigner([1.0], w0=w_eff)
    W_th = solver.build_thermal_wigner(w0=w_eff / np.sqrt(3.0), M2_target=3.0)

    cases = [
        ("Coh_Hyp",    W_coh, S_hyp,    dS_hyp),
        ("Coh_Par",    W_coh, S_par,    dS_par),
        ("Coh_HypAb",  W_coh, S_hyp_ab, dS_hyp_ab),
        ("Th3_Hyp",    W_th,  S_hyp,    dS_hyp),
        ("Th3_Par",    W_th,  S_par,    dS_par),
        ("Th3_HypAb",  W_th,  S_hyp_ab, dS_hyp_ab),
    ]

    w_ref_grid = np.linspace(0.25, 2.5, 46)
    results = {}

    print("=" * 95)
    print(f"RUNNING 4-PANEL HIGH-NA METALENS SUITE (f={f:.1f} um, NA_1/e2=0.625, NA_2w=0.848)")
    print("=" * 95)

    for label, W_in, S_fn, dS_fn in cases:
        m_in = solver.measure_state_metrics(W_in)
        W_post = solver.apply_thin_phase_screen_exact(W_in, S_fn)
        M2_ana, w_ana = predict_moments_analytic_from_W(solver, W_post, z_grid)

        W_curr = W_post.copy()
        M2_caw = np.zeros(n_steps_tot + 1)
        w_caw = np.zeros(n_steps_tot + 1)
        W_foc = None

        for step_idx in range(n_steps_tot + 1):
            m = solver.measure_state_metrics(W_curr)
            M2_caw[step_idx] = m["M2"]
            w_caw[step_idx] = 2.0 * np.sqrt(m["V_xx"])
            if step_idx == n_steps_f:
                W_foc = W_curr.copy()
            if step_idx < n_steps_tot:
                W_curr = solver.step(W_curr, apply_mask=True)

        mf = solver.measure_state_metrics(W_foc)
        S_opt, _ = solver.optimize_gaussian_strehl(W_foc, w_ref_grid)
        I_foc = np.sum(W_foc, axis=1) * solver.dkx / m_in["P"]
        fwhm = compute_fwhm(solver.x, I_foc)

        print(f"  {label:11s} -> M2(0+)={M2_caw[0]:6.3f}, M2(f)={M2_caw[n_steps_f]:6.3f}, "
              f"M2_ana(f)={M2_ana[n_steps_f]:6.3f}, mu(f)={mf['mu']:.3f}, "
              f"w(f)={w_caw[n_steps_f]:5.2f} um, FWHM={fwhm:5.2f} um, S={S_opt:.3f}")

        results[label] = {
            "M2_caw": M2_caw,
            "w_caw": w_caw,
            "M2_ana": M2_ana,
            "w_ana": w_ana,
            "I_foc": I_foc,
            "fwhm": fwhm,
        }

    # --- Regression assertions & §3.3 diagnostic checks ---
    for suffix in ("Hyp", "Par", "HypAb"):
        diff_sr = abs(results[f"Th3_{suffix}"]["M2_caw"][0]**2 - results[f"Coh_{suffix}"]["M2_caw"][0]**2 - 8.0)
        assert diff_sr < 1e-2, f"Sum rule violated for {suffix}: delta={diff_sr:.4f}"

    W_cls = apply_classical_shear_screen(solver, W_coh, dS_hyp)
    M2_cls_0 = solver.measure_state_metrics(W_cls)["M2"]
    M2_cls_ana, _ = predict_moments_analytic_from_W(solver, W_cls, z_grid)
    M2_coh_f = results["Coh_Hyp"]["M2_caw"][n_steps_f]
    moyal_gap_pct = 100.0 * (M2_coh_f - M2_cls_ana[n_steps_f]) / M2_coh_f

    peak_hyp = np.max(results["Coh_Hyp"]["I_foc"])
    peak_par = np.max(results["Coh_Par"]["I_foc"])
    peak_drop_pct = 100.0 * (1.0 - peak_par / peak_hyp)
    th_offset_pct = 100.0 * abs(results["Th3_Hyp"]["M2_ana"][n_steps_f] - results["Th3_Hyp"]["M2_caw"][n_steps_f]) / results["Th3_Hyp"]["M2_caw"][n_steps_f]

    print("-" * 95)
    print(f"  Sum rule check (Hyp):  M2_th(0+)^2 - M2_coh(0+)^2 = "
          f"{results['Th3_Hyp']['M2_caw'][0]**2 - results['Coh_Hyp']['M2_caw'][0]**2:.4f} (exact: 8.0000)")
    print(f"  Coh_Hyp_cls:           M2_cls(0+)={M2_cls_0:.3f}, M2_cls(f)={M2_cls_ana[n_steps_f]:.3f} "
          f"(Moyal gap: {moyal_gap_pct:.1f}%)")
    print(f"  Th3_Hyp analytic gap:  {th_offset_pct:.2f}% | Coh_Par peak drop: {peak_drop_pct:.1f}%")

    # -------------------------------------------------------------------------
    # 4-Panel Master Plot
    # -------------------------------------------------------------------------
    z_norm = z_grid / f
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(9.6, 7.2), layout='constrained')

    # --- Panel (a): Coherent M^2(z) ---
    l_par, = ax1.plot(z_norm, results["Coh_Par"]["M2_caw"], color='#1b4f72', ls='--', lw=2.2,
                      label='Parabolic (CAW)')
    l_hyp, = ax1.plot(z_norm, results["Coh_Hyp"]["M2_caw"], color='#d62728', lw=2.4,
                      label='Hyperbolic Metalens (CAW)')
    l_eq,  = ax1.plot(z_norm[::3], results["Coh_Hyp"]["M2_ana"][::3], 'o', color='#d62728',
                      mfc='none', ms=5.5, mew=1.6, label='Hyperbolic (Analytic)')
    l_ab,  = ax1.plot(z_norm, results["Coh_HypAb"]["M2_caw"], color='#ff7f0e', ls='-.', lw=2.1,
                      label=r'Hyperbolic $+ C_4 x^4$')
    ax1.axvline(1.0, color='gray', ls=':', lw=1.3)
    ax1.axhline(1.0, color='#666666', ls=':', lw=1.1, alpha=0.8)
    ax1.text(1.34, 0.35, r'$M_0^2 = 1$', ha='right', va='bottom', fontsize=9.0, color='#555555')
    ax1.set_xlabel(r'Propagation Distance $z / f$')
    ax1.set_ylabel(r'Beam Quality Factor $M^2(z)$')
    ax1.set_xlim(0.0, z_norm[-1])
    ax1.set_ylim(0.0, 11.2)
    ax1.set_yticks([0, 2, 4, 6, 8, 10])
    ax1.set_title(r'(a) Coherent ($M_0^2=1,\;\mu_0=1$)', pad=6, fontweight='bold')
    ax1.grid(True, ls='--', alpha=0.35)

    # Shared Legend anchored above the top row
    fig.legend(
        handles=[l_par, l_hyp, l_eq, l_ab],
        loc='outside upper center', ncol=4, fontsize=9.2, frameon=True, framealpha=0.95
    )

    # --- Panel (b): Partially Coherent Thermal M^2(z) [Exact same vertical scale] ---
    ax2.plot(z_norm, results["Th3_Par"]["M2_caw"], color='#1b4f72', ls='--', lw=2.2)
    ax2.plot(z_norm, results["Th3_Hyp"]["M2_caw"], color='#d62728', lw=2.4)
    ax2.plot(z_norm[::3], results["Th3_Hyp"]["M2_ana"][::3], 'o', color='#d62728',
             mfc='none', ms=5.5, mew=1.6)
    ax2.plot(z_norm, results["Th3_HypAb"]["M2_caw"], color='#ff7f0e', ls='-.', lw=2.1)
    ax2.axvline(1.0, color='gray', ls=':', lw=1.3)
    ax2.axhline(3.0, color='#666666', ls=':', lw=1.1, alpha=0.8)
    ax2.text(1.34, 2.30, r'$M_0^2 = 3$', ha='right', va='bottom', fontsize=9.0, color='#555555')
    ax2.set_xlabel(r'Propagation Distance $z / f$')
    ax2.set_ylabel(r'Beam Quality Factor $M^2(z)$')
    ax2.set_xlim(0.0, z_norm[-1])
    ax2.set_ylim(0.0, 11.2)
    ax2.set_yticks([0, 2, 4, 6, 8, 10])
    ax2.set_title(r'(b) Thermal ($M_0^2=3,\;\mu_0=1/3$)', pad=6, fontweight='bold')
    ax2.grid(True, ls='--', alpha=0.35)

    # --- Panel (c): Beam Envelope w(z) = 2*sigma_x(z) ---
    ax3.plot(z_norm, results["Coh_Par"]["w_caw"], color='#1b4f72', ls='--', lw=2.2,
             label=rf'Coh. Par. ($w_f={results["Coh_Par"]["w_caw"][n_steps_f]:.2f}\,\mu\mathrm{{m}}$)')
    ax3.plot(z_norm, results["Coh_Hyp"]["w_caw"], color='#d62728', lw=2.4,
             label=rf'Coh. Hyp. ($w_f={results["Coh_Hyp"]["w_caw"][n_steps_f]:.2f}\,\mu\mathrm{{m}}$)')
    ax3.plot(z_norm[::3], results["Coh_Hyp"]["w_ana"][::3], 'o', color='#d62728',
             mfc='none', ms=5.0, mew=1.5, label='Coh. Hyp. (Analytic)')
    ax3.plot(z_norm, results["Coh_HypAb"]["w_caw"], color='#ff7f0e', ls='-.', lw=2.0,
             label=rf'Coh. Hyp.$+C_4$ ($w_f={results["Coh_HypAb"]["w_caw"][n_steps_f]:.2f}\,\mu\mathrm{{m}}$)')
    ax3.plot(z_norm, results["Th3_Hyp"]["w_caw"], color='#2ca02c', lw=2.2,
             label=rf'Th. Hyp. ($w_f={results["Th3_Hyp"]["w_caw"][n_steps_f]:.2f}\,\mu\mathrm{{m}}$)')
    ax3.axvline(1.0, color='gray', ls=':', lw=1.3)
    ax3.set_xlabel(r'Propagation Distance $z / f$')
    ax3.set_ylabel(r'Beam Radius $w(z) = 2\sigma_x$ [$\mu\mathrm{m}$]')
    ax3.set_xlim(0.0, z_norm[-1])
    ax3.set_ylim(0.0, 7.5)
    ax3.set_title(r'(c) Transverse Beam Envelope $w(z)$', pad=6, fontweight='bold')
    ax3.grid(True, ls='--', alpha=0.35)
    ax3.legend(loc='upper right', fontsize=8.0, framealpha=0.92)

    # --- Panel (d): Focal-Plane Intensity Profiles I(x; z=f) ---
    I_ref_peak = np.max(results["Coh_Hyp"]["I_foc"])
    ax4.plot(solver.x, results["Coh_Hyp"]["I_foc"] / I_ref_peak, color='#d62728', lw=2.3,
             label=rf'Coh. Hyp. ({results["Coh_Hyp"]["fwhm"]:.2f} $\mu$m)')
    ax4.plot(solver.x, results["Coh_Par"]["I_foc"] / I_ref_peak, color='#1b4f72', ls='--', lw=2.0,
             label=rf'Coh. Par. ({results["Coh_Par"]["fwhm"]:.2f} $\mu$m)')
    ax4.plot(solver.x, results["Coh_HypAb"]["I_foc"] / I_ref_peak, color='#ff7f0e', ls='-.', lw=1.9,
             label=rf'Coh. Hyp.$+C_4$ ({results["Coh_HypAb"]["fwhm"]:.2f} $\mu$m)')
    ax4.plot(solver.x, results["Th3_Hyp"]["I_foc"] / I_ref_peak, color='#2ca02c', lw=2.1,
             label=rf'Th. Hyp. ({results["Th3_Hyp"]["fwhm"]:.2f} $\mu$m)')
    ax4.set_xlabel(r'Focal Position $x$ [$\mu\mathrm{m}$]')
    ax4.set_ylabel(r'Normalized Intensity $I(x; f) / I_{\max}^{\mathrm{ideal}}$')
    ax4.set_xlim(-2.0, 2.0)
    ax4.set_ylim(-0.02, 1.12)
    ax4.set_title(r'(d) Focal Intensity ($z = f$)', pad=6, fontweight='bold')
    ax4.grid(True, ls='--', alpha=0.35)
    ax4.legend(
        title='Focal FWHM', title_fontsize=8.0,
        loc='upper left', fontsize=7.8, framealpha=0.92
    )

    plt.savefig('fig4_metalens_4panel.pdf', format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n  -> Saved 4-panel master figure 'fig4_metalens_4panel.pdf'")


if __name__ == "__main__":
    run_optionA_metalens_4panel()