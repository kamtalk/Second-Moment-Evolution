import numpy as np

lam, f, w_eff = 0.6328, 8.0, 6.40
k0 = 2.0 * np.pi / lam
Nx, Lx = 4096, 64.0
x = np.linspace(-Lx/2, Lx/2, Nx, endpoint=False)
dx = Lx / Nx
kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
kz = np.sqrt(k0**2 - kx**2 + 0j)

def field_metrics(u):
    I = np.abs(u)**2
    P = np.sum(I) * dx
    xm = np.sum(x * I) * dx / P
    Vxx = np.sum((x - xm)**2 * I) * dx / P
    uk = np.fft.fft(u)
    Sk = np.abs(uk)**2
    Pk = np.sum(Sk)
    km = np.sum(kx * Sk) / Pk
    Vkk = np.sum((kx - km)**2 * Sk) / Pk
    du = np.fft.ifft(1j * kx * uk)
    Vxk = np.real(np.sum((x - xm) * np.conj(u) * (-1j * du - km * u)) * dx / P)
    return 2.0 * np.sqrt(Vxx * Vkk - Vxk**2), 2.0 * np.sqrt(Vxx)

u0 = np.exp(-(x / w_eff)**2)
u_post = u0 * np.exp(+1j * k0 * (f - np.sqrt(x**2 + f**2)))
u_foc = np.fft.ifft(np.fft.fft(u_post) * np.exp(+1j * kz * f))

M2_0, w_0 = field_metrics(u_post)
M2_f, w_f = field_metrics(u_foc)
print(f"Independent Field AS: M2(0+)={M2_0:.4f}, M2(f)={M2_f:.4f}, w(f)={w_f:.4f} um")