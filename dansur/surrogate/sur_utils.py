# gwsurrogate must be imported before torch: the other order shifts CPU outputs by
# ~5e-5 relative (even with MKL_CBWR pinned). This order reproduces the published results.
import gwsurrogate  # noqa: F401
import torch
import os
import warnings
import cmath
import functools
import math
import gwtools as _gwtools 
import numpy as np
from gwtools import gwutils as _gwutils
from gwsurrogate import SurrogateEvaluator
from typing import Any
from .inspiral import PhenomTInspiral, PNAmplitudes
# from gwsurrogate.surrogate import EvaluateSingleModeSurrogate
# from EvaluateSingleModeSurrogate import adjust_merger_phase

def pn_amplitudes(modes, v, q, chi1, chi2, amp=None):
    """Complex PN amplitudes H_lm(v) of inspiral.py (IMRPhenomTHM / Blanchet et al. 2008, with spin
    terms), Blanchet convention, for several modes: a dict of tensors of shape (n,) on v's device.
    q >= 1, chi1 (heavier black hole), chi2: arrays or tensors of shape (n,); `amp`, their
    PNAmplitudes if already set up. The arguments of H_lm set the phase of each mode relative to the
    (2,2) at the start of the network grid."""
    if amp is None:
        amp = PNAmplitudes(q, chi1, chi2, device=v.device, modes=modes)
    if hasattr(amp, 'dense') and all(lm in amp.modes for lm in modes):
        return amp.evaluate_dense(v, modes)
    v = v[:, None]
    pw = [None, v]
    for k in range(2, 8):
        pw.append(pw[-1] * v)
    if amp.needs_log(modes):
        pw.append(pw[6] * torch.log(16 * v * v))
    zero = torch.zeros_like(v)
    return {lm: torch.complex(*((zero if p is None else p.expand_as(v)) for p in parts))[:, 0]
            for lm, parts in amp.evaluate(pw, modes).items()}


def pn_amplitude(l, m, v, q, chi1, chi2):
    """pn_amplitudes for a single mode."""
    return pn_amplitudes([(l, m)], v, q, chi1, chi2)[(l, m)]


MERGER_ANCHOR = 3900.0  # M before the (2,2) peak where the orbital-phase branch is fixed from PN


def merger_reference(t, modes, q, chi1, chi2, anchor=MERGER_ANCHOR):
    """Re-reference the modes to the orbital phase at the merger: rotate h_lm -> h_lm exp(i m Phi_pk) so that the
    (2,2) phase is zero at the peak of |h22| (refined between samples). Returns (rotated modes, Phi_pk).

    The orbital phase is only defined up to pi by the (2,2) mode. Taking arg(h22)/2 at the peak would flip the odd-m
    modes wherever that phase crosses +-pi, a seam in parameter space. Instead the branch is fixed `anchor` M before
    the peak, in the inspiral, where the odd-m modes follow PN, h_lm ~ |h_lm| exp(i arg H_lm) exp(-i m Phi), and the
    orbital phase is carried from there to the peak by unwrapping the (2,2) phase. The result is continuous in the
    binary's parameters. The same function is applied to DANSur, to NR injections and to other models, so that all
    share one phase convention.

    t: (L,) or (n, L) uniform times in M; modes: {(l, m): (n, L) complex}, (2,2) included, -m modes allowed;
    q >= 1, chi1 (heavier black hole), chi2: tensors of shape (n,)."""
    odd = [lm for lm in modes if lm[1] % 2 and lm[1] > 0]
    g = lambda f, i: torch.gather(f, 1, i[:, None])[:, 0]
    phi_pk = merger_phase(t, modes[(2, 2)], odd, lambda ia: torch.stack([g(modes[lm], ia) for lm in odd], 1),
                          q, chi1, chi2, anchor)
    return {(l, m): h * torch.exp(1j * m * phi_pk)[:, None] for (l, m), h in modes.items()}, phi_pk


def merger_phase(t, h22, odd, odd_at, q, chi1, chi2, anchor=MERGER_ANCHOR, amp=None, pn_odd=None, m_odd=None):
    """Phi_pk of merger_reference, from the (2,2) mode (n, L) and the odd-m modes `odd` at one sample:
    odd_at(ia) returns the odd modes at the anchor index ia (n,), stacked as (n, len(odd)) complex. Lets callers
    avoid materialising the rotated odd modes (DANSur._evaluate_chunk computes them from the network output on the
    fly). pn_odd(v) -> (n, len(odd)) complex PN amplitudes and m_odd (len(odd),), if given, replace the evaluation
    from q, chi1, chi2 (and contain no host-to-device copies, so the function can be captured in a CUDA graph)."""
    n, L = h22.shape
    dev = h22.device
    t = torch.as_tensor(t, dtype=torch.float64, device=dev)
    t = t.expand(n, -1) if t.dim() == 1 else t
    dt = t[:, 1] - t[:, 0]
    g = lambda f, i: torch.gather(f, 1, i[:, None])[:, 0]
    # peak of |h22|, refined with a parabola through the three highest samples (neighbours gathered at once)
    a = h22.abs()
    i = a[:, 1:-1].argmax(-1) + 1
    y0, y1, y2 = a.gather(1, torch.stack([i - 1, i, i + 1], 1)).unbind(1)
    den = y0 - 2 * y1 + y2
    d = torch.where(den != 0, 0.5 * (y0 - y2) / torch.where(den != 0, den, torch.ones_like(den)), torch.zeros_like(den))
    d = d.clamp(-0.5, 0.5)
    t_pk = t[:, 0] + i * dt + d * dt  # t is uniform
    # unwrapped (2,2) phase, relative to the first sample
    inc = torch.angle(h22[:, 1:] * h22[:, :-1].conj())
    P = torch.cat([torch.zeros(n, 1, dtype=inc.dtype, device=dev), torch.cumsum(inc, -1)], -1)
    # anchor in the inspiral; clamped to the first sample if the data start later
    ia = torch.round((t_pk - anchor - t[:, 0]) / dt).long().clamp(0, L - 2)
    Pm, P0, Pp, Pa = P.gather(1, torch.stack([i - 1, i, i + 1, ia], 1)).unbind(1)
    P_pk = P0 + d * torch.where(d >= 0, Pp - P0, P0 - Pm)
    phi0 = -torch.angle(g(h22, ia)) / 2  # orbital phase at the anchor, up to pi
    v_a = (g(inc, ia).abs() / dt / 2) ** (1.0 / 3.0)
    score = torch.zeros(n, dtype=torch.float64, device=dev)
    if odd:
        if pn_odd is not None:
            Hs, m = pn_odd(v_a), m_odd
        else:
            H = pn_amplitudes(odd, v_a, q, chi1, chi2, amp=amp)
            Hs = torch.stack([H[lm] for lm in odd], 1)
            m = torch.tensor([mm for _, mm in odd], dtype=torch.float64, device=dev)
        score = torch.real(odd_at(ia) * torch.exp(1j * (m * phi0[:, None] - torch.angle(Hs)))).sum(1)
    phi_a = phi0 + math.pi * (score < 0)
    return phi_a - (P_pk - Pa) / 2


def row_interpolator(t, domain):
    """Linear interpolation along rows, as np.interp(t[i], domain[i], f[i]) with zero
    outside each row's domain. t is (n, T), domain (n, L) increasing. Returns a function
    of complex f (n, L) -> (n, T); the indices are computed once and shared across calls."""
    L = domain.shape[-1]
    t = t.contiguous()
    j_raw = torch.searchsorted(domain.contiguous(), t, right=True) - 1
    j = j_raw.clamp(0, L - 2)
    x0, x1 = domain.gather(1, j), domain.gather(1, j + 1)
    inside = (t >= domain[:, :1]) & (t <= domain[:, -1:])
    jj = j[..., None].expand(-1, -1, 2)

    def interp(f):
        f = torch.view_as_real(f)
        f0, f1 = f.gather(1, jj), f.gather(1, jj + 1)
        res = (f1 - f0) / (x1 - x0)[..., None] * (t - x0)[..., None] + f0
        res = torch.where((j_raw == L - 1)[..., None], f[:, -1:], res)
        res = torch.where(inside[..., None], res, 0.0)
        return torch.view_as_complex(res.contiguous())

    return interp



def row_interpolator_modes(t, domain, dtype=torch.float64):
    """row_interpolator for all modes at once: f (n, K, L) complex -> (n, K, T), with the indices and weights of each
    row shared by its K modes (one gather instead of one per mode); weights in `dtype`."""
    L = domain.shape[-1]
    t = t.contiguous()
    j_raw = torch.searchsorted(domain.contiguous(), t, right=True) - 1
    j = j_raw.clamp(0, L - 2)
    x0, x1 = domain.gather(1, j), domain.gather(1, j + 1)
    w = ((t - x0) / (x1 - x0)).to(dtype)[:, None, :, None]
    inside = ((t >= domain[:, :1]) & (t <= domain[:, -1:]))[:, None, :, None]
    last = (j_raw == L - 1)[:, None, :, None]

    def interp(f):
        f = torch.view_as_real(f)  # (n, K, L, 2)
        jj = j[:, None, :, None].expand(-1, f.shape[1], -1, 2)
        f0, f1 = f.gather(2, jj), f.gather(2, jj + 1)
        res = (f1 - f0) * w + f0
        res = torch.where(last, f[:, :, -1:], res)
        res = torch.where(inside, res, 0.0)
        return torch.view_as_complex(res.contiguous())

    return interp



@functools.lru_cache(None)
def _sylm_terms(lms, s=-2):
    """Terms of the explicit Wigner-d sum for the spin-weighted harmonics of lms (Goldberg et al. 1967 convention,
    as LAL and gwsurrogate): sY_lm = e^{i m phi} sum_j coef_j sin(theta/2)^a_j cos(theta/2)^b_j."""
    f = math.factorial
    idx, coef, a, b = [], [], [], []
    for j, (l, m) in enumerate(lms):
        pre = (-1) ** m * math.sqrt(f(l + m) * f(l - m) * (2 * l + 1) / (4 * math.pi * f(l + s) * f(l - s)))
        for r in range(max(0, m - s), min(l - s, l + m) + 1):  # 0 <= r + s - m <= l + s
            k = 2 * r + s - m
            idx.append(j); a.append(2 * l - k); b.append(k)
            coef.append(pre * math.comb(l - s, r) * math.comb(l + s, r + s - m) * (-1) ** (l - r - s))
    return tuple(np.array(v) for v in (idx, coef, a, b)) + (np.array([m for _, m in lms]),)


def sylm(lms, theta, phi, s=-2):
    """sY_lm(theta, phi) for every (l, m) of lms, as a complex array. Same values as gwsurrogate's _sYlm, in one
    vectorised evaluation (~20x faster) and accurate to rounding also near the poles (_sYlm loses ~1e-8 there)."""
    idx, coef, a, b, m = _sylm_terms(tuple(lms), s)
    v = np.bincount(idx, coef * np.sin(theta / 2) ** a * np.cos(theta / 2) ** b, minlength=len(lms))
    return v * np.exp(1j * m * phi)


def _contract_modes(h, a, b, rdt, cdt):
    """sum_k [a_k conj(h_k) + b_k h_k] for h (n, K, L) complex64 and a, b (n, K) complex128, in precision rdt.
    Real form, sum_k [(a+b)_k u_k + i (b-a)_k w_k] with h = u + i w: one real batched product (faster on the GPU
    than a complex batched product or a loop over the modes)."""
    n, K, L = h.shape
    P, Q = a + b, 1j * (b - a)
    coef = torch.stack([torch.stack([P.real, Q.real], -1), torch.stack([P.imag, Q.imag], -1)], 1).reshape(n, 2, 2 * K)
    uw = torch.view_as_real(h).permute(0, 1, 3, 2).reshape(n, 2 * K, L).to(rdt)  # rows u_0, w_0, u_1, ...
    r = torch.bmm(coef.to(rdt), uw)
    return torch.complex(r[:, 0], r[:, 1])


HYBRID_WINDOW = (-3900.0, -3400.0)  # M; the network grid starts at -3996 M


def _unwrap(p):
    d = torch.diff(p, dim=-1)
    d = d - 2 * math.pi * torch.round(d / (2 * math.pi))
    return torch.cat([p[..., :1], p[..., :1] + torch.cumsum(d, -1)], -1)


def hybridise(t, base, h_modes, insp, window=HYBRID_WINDOW):
    """DANSur modes h_modes[(l, m)] (n, L), given on the network grid base (L,) in M, placed on
    times t (n, T) in M and continued before the window with the IMRPhenomT(HM) inspiral `insp`
    (an inspiral.PhenomTInspiral of the batch), blended across the window with a sin^2 weight.

    The inspiral is aligned to DANSur on the (2,2) phase in the window, by least squares over a
    time shift and a phase shift (Gauss-Newton); the pi ambiguity of the orbital phase is resolved
    on the odd-m modes. Each mode's inspiral amplitude gets one pseudo-PN factor
    1 + kappa (x / x_w)^4, as IMRPhenomTHM calibrates its amplitudes, with kappa fitted to DANSur's
    amplitude in the window, so the amplitude is continuous and tends to PN at early times.
    """
    t1, t2 = window
    n, T, dev = t.shape[0], t.shape[1], t.device
    w = (base >= t1) & (base <= t2)
    tw = base[w].expand(n, -1)
    hw = {lm: h[:, w] for lm, h in h_modes.items()}

    phi = -_unwrap(torch.angle(hw[(2, 2)]))
    dt = torch.zeros(n, 1, dtype=torch.float64, device=dev)
    for _ in range(6):
        omega, phase = insp.omega_phase22(tw + dt)
        r, J = phi - phase, -omega
        r, J = r - r.mean(-1, keepdim=True), J - J.mean(-1, keepdim=True)
        dt = dt - (r * J).sum(-1, keepdim=True) / (J * J).sum(-1, keepdim=True)
    dphi = (phi - insp.phase22(tw + dt)).mean(-1, keepdim=True)

    hp, x = insp.modes(tw + dt, modes=list(hw), phase_shift=dphi, return_x=True)
    odd = [lm for lm in hw if lm[1] % 2]
    if odd:  # phase22 + 2 pi is the other orbital branch: flips the odd-m modes (|hp| is unchanged)
        e0 = sum(((hw[lm] - hp[lm]).abs() ** 2).sum(-1) for lm in odd)
        e1 = sum(((hw[lm] + hp[lm]).abs() ** 2).sum(-1) for lm in odd)
        dphi = dphi + 2 * math.pi * (e1 < e0)[:, None]

    xw = x.mean(-1, keepdim=True)
    s = (x / xw) ** 4
    kappa = {}
    for lm in hw:
        aD, aP = hw[lm].abs(), hp[lm].abs()
        k = ((aD - aP) * aP * s).sum(-1, keepdim=True) / ((aP * s) ** 2).sum(-1, keepdim=True).clamp_min(1e-300)
        # ponytail: the clamp guards modes that vanish (odd m at q = 1), where the fit is noise
        kappa[lm] = k.clamp(-0.5, 0.5)

    # The blend weight b is 0 for t <= t1 and 1 for t >= t2, so with t increasing along each row the
    # inspiral is only needed on columns [0, hi) and DANSur only on [lo, T)
    if T > 1 and bool((t[:, 1:] >= t[:, :-1]).all()):
        lo, hi = int((t < t1).sum(-1).min()), int((t <= t2).sum(-1).max())
    else:
        lo, hi = 0, T
    ins, xo = insp.modes(t[:, :hi].clamp(max=t2) + dt, modes=list(h_modes), phase_shift=dphi, return_x=True)
    so = (xo / xw) ** 4
    b = torch.sin(math.pi / 2 * ((t[:, lo:hi] - t1) / (t2 - t1)).clamp(0, 1)) ** 2
    interp = row_interpolator(t[:, lo:].contiguous(), base.expand(n, -1))
    out = {}
    for lm, h in h_modes.items():
        d = interp(h)
        o = torch.empty(n, T, dtype=torch.complex128, device=dev)
        o[:, :lo] = ins[lm][:, :lo] * (1 + kappa[lm] * so[:, :lo])
        o[:, lo:hi] = (1 - b) * ins[lm][:, lo:hi] * (1 + kappa[lm] * so[:, lo:hi]) + b * d[:, :hi - lo]
        o[:, hi:] = d[:, hi - lo:]
        out[lm] = o
    return out


NET_MODES = [(2, 2), (3, 3), (2, 1), (4, 4), (3, 2), (5, 5), (4, 3)]  # the network's output channels, in order


class DANSur(SurrogateEvaluator):


    def __init__(self, modes_list = [(2, 2), (3, 3), (2, 1), (4, 4), (3, 2), (5, 5), (4, 3)], device='cpu', path=None,
                 hybridize=False, backend='auto', phase_reference='merger', post_precision='double'):
        """
        gwsurrogate-style wrapper for DANSur_HM. Intrinsic parameters are mass ratio (q) and aligned spins (chiA0, chiB0).
        Single waveforms: q, chiA0, chiB0 are floats (or spins as [0, 0, chiz]).
        Batches: q of shape (N,) and spins of shape (N, 3) with zero in-plane components; outputs then have shape (N, n_times).
        device: torch device for the network and all post-processing (e.g. 'cuda'); results are returned as numpy arrays.
        hybridize: when evaluated on `times`, continue the waveform before HYBRID_WINDOW (the network
            covers only the last ~4000 M) with the IMRPhenomT(HM) inspiral; see hybridise(). Off by
            default for now: samples before the network grid are then zero, as before. Without
            `times`, the network grid is returned as is.
        backend: how the network runs (see dansur.surrogate.fastnet). 'auto' (default): on CUDA a network compiled
            for this GPU (built on first use, ~1 min, then cached), on CPU plain PyTorch; 'eager': plain PyTorch;
            'aoti': the compiled network; 'torchscript': the original TorchScript export (earlier results bit for
            bit). The others agree with it to float32 rounding and are ~2-2.5x faster.
        phase_reference: what phi_ref refers to. 'merger' (default): the orbital phase at the peak of |h22|
            (see merger_reference), the convention of the NR injections in scripts/; 'start': the orbital phase
            at the start of the network's 4096 M grid, as in releases before 2026-11-24.
        post_precision: precision of the post-processing of the network output (inter-mode phases, merger
            reference, sum over modes, units). 'double' (default): float64/complex128, as before; 'single':
            float32/complex64, about twice as fast on the GPU, agreeing with 'double' to float32 rounding.
        """
        self.name = 'DANSur'
        self.device = device
        self.hybridize = hybridize
        self.backend = backend
        if phase_reference not in ('merger', 'start'):
            raise ValueError("phase_reference must be 'merger' or 'start'")
        self.phase_reference = phase_reference
        if post_precision not in ('double', 'single'):
            raise ValueError("post_precision must be 'double' or 'single'")
        self.post_precision = post_precision

        # load the dimensionless surrogate
        self._sur_dimless = self._load_dimless_surrogate(path)
        # last sample of the network time grid, in M (the grid of _evaluate_chunk)
        with torch.no_grad():
            L = self._sur_dimless(torch.tensor([[1.0, 0.0, 0.0]], device=device)).shape[-1]
        self.t_end = 100 - 4096 / L

        self._domain_type = 'Time'
        if self._domain_type not in ['Time', 'Frequency']:
            raise Exception('Invalid domain_type.')

        # Get some useful keywords, set missing keywords to default values
        self.keywords = {}
        self._check_keywords_and_set_defaults()

        self.soft_param_lims = [8,0.8]
        self.hard_param_lims = [10,0.8]

        

        
        self.modes_list = modes_list
        
        print(f'Loaded {self.name} model on {self.device} (backend: {self.backend_info["backend"]})')
          #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    def amp_phase(self,h):
        """Get amplitude and phase of waveform, h = A*exp(i*phi)"""
        return np.abs(h), np.unwrap(np.angle(h))
    
    def phi_merger(self,h):
        """Phase of mode at amplitude's discrete peak. h = A*exp(i*phi)."""

        amp = np.abs(h)
        phase = np.unwrap(np.angle(h))
        argmax_amp = np.argmax(amp)

        return phase[argmax_amp] 
    def get_phi_init(self,h):
        """Phase of mode at time t=0. h = A*exp(i*phi)."""

        amp = np.abs(h)
        phase = np.unwrap(np.angle(h))
        return phase[0]

    #!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    def adjust_merger_phase(self,h,phiref):
        """Modify GW mode's phase such that at time of amplitude peak, t_peak, we have phase(t_peak) = phiref"""

        phimerger = self.phi_merger(h)
        phiadj    = phiref - phimerger

        return h * np.exp(1j * phiadj)
    def adjust_init_phase(self,h,phi_init):
        return h * np.exp(1j * phi_init)
    def compute_initial_velocity(self, t_grid, phi_22_net):
        """
        Computes the initial characteristic velocity v0 from the (2,2) phase.
        t_grid: Array of dimensionless time values (e.g., -3996 to 1000).
        phi_22_net: Array of the (2,2) phase predicted by the network.
        """
        # Use a finite difference over the first few time steps to get the initial frequency
        dt = t_grid[1] - t_grid[0]
        
        # omega_22 = d(phi_22)/dt
        omega_22_initial = (phi_22_net[1] - phi_22_net[0]) / dt
        
        # The orbital frequency is half the (2,2) frequency
        omega_orb_initial = omega_22_initial / 2.0
        
        # Characteristic velocity v = omega_orb^(1/3)
        v0 = omega_orb_initial ** (1.0 / 3.0)
        return v0

    def get_pn_phase_offset(self, l, m, v0, q, chi1z, chi2z):
        """
        Extracts the initial phase offset xi_lm from the PN amplitude.
        """
        if l == 2 and m == 2:
            return 0.0  # The (2,2) mode is the gauge reference
            
        # ------------------------------------------------------------------
        # NOTE: Replace this block with a call to your preferred PN library.
        # For example, using lalsimulation.SimInspiralPNModeAmplitudes
        # Evaluate the complex amplitude H_lm^{PN} at velocity v0.
        # ------------------------------------------------------------------
        H_lm_complex = self.get_pn_amplitude(l, m, v0, q, chi1z, chi2z)
        
        # The offset xi_lm is the complex argument of the PN amplitude
        xi_lm = np.angle(H_lm_complex)
        return xi_lm

    def spin_weighted_spherical_harmonic(self, spin, l, m, inclination, phi_ref):
        """
        Evaluates the spin-weighted spherical harmonic.
        Replace with `spherical_functions` or `quaternionic` module calls.
        """
        # Placeholder return
        return 1.0 + 0.0j

    def recombine_waveform(self, t_grid, network_predictions, q, chi1z, chi2z, inclination, phi_ref):
        """
        Recombines the neural network predictions into the full observer strain.
        
        network_predictions: Dictionary keyed by (l, m) tuples containing
                            (A_net, phi_net) arrays predicted by the networks.
        """
        # 1. Determine the initial velocity from the (2,2) phase
        phi_22_net = network_predictions[(2, 2)][1]
        v0 = self.compute_initial_velocity(t_grid, phi_22_net) 
        
        total_strain = np.zeros_like(t_grid, dtype=complex)
        
        for (l, m), (A_net, phi_net) in network_predictions.items():
            if m < 0:
                continue # We handle m < 0 via symmetry
                
            # 2. Compute the PN phase offset
            xi_lm = self.get_pn_phase_offset(l, m, v0, q, chi1z, chi2z)
            
            # 3. Shift the predicted phase
            phi_phys = phi_net + xi_lm
            
            # 4. Construct the complex strain for the +m mode
            h_lm = A_net * np.exp(-1j * phi_phys)
            
            # 5. Project onto the spin-weighted spherical harmonic
            Y_lm = self.spin_weighted_spherical_harmonic(-2, l, m, inclination, phi_ref)
            total_strain += h_lm * Y_lm
            
            # 6. Apply equatorial symmetry for the -m mode
            if m > 0:
                h_l_minus_m = ((-1)**l) * np.conjugate(h_lm)
                Y_l_minus_m = self.spin_weighted_spherical_harmonic(-2, l, -m, inclination, phi_ref)
                total_strain += h_l_minus_m * Y_l_minus_m
                
        return total_strain
    def get_pn_amplitude(self, l: int, m: int, v: Any, q: Any, chi1z: Any = 0.0, chi2z: Any = 0.0) -> Any:
        """pn_amplitude for scalars or numpy arrays (q >= 1); returns complex (array)."""
        v, q, c1, c2 = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (v, q, chi1z, chi2z)))
        H = pn_amplitude(l, m, *(torch.as_tensor(np.atleast_1d(a)) for a in (v, q, c1, c2))).numpy()
        return H if v.ndim else complex(H[0])

    def compute_initial_phase_offsets(self, modes_list, v0, q, chi1z=0.0, chi2z=0.0):
        """
        Utility function to compute the exact phase shift xi_lm for a list of modes.
        
        Parameters:
        -----------
        modes_list : list of tuples, e.g., [(2,2), (2,1), (3,3), (4,4)]
        
        Returns:
        --------
        phase_offsets : dict, Mode tuples mapped to their float phase offset in radians.
        """
        phase_offsets = {}
        for (l, m) in modes_list:
            if l == 2 and m == 2:
                phase_offsets[(l, m)] = 0.0
                continue
                
            H_lm = self.get_pn_amplitude(l, m, v0, q, chi1z, chi2z)
            
            if H_lm == 0.0j:
                # Fallback if a mode is not yet implemented
                phase_offsets[(l, m)] = 0.0
            else:
                phase_offsets[(l, m)] = cmath.phase(H_lm)
                
        return phase_offsets

    GRAPH_MAX_BATCH = 512  # CUDA batches up to this size run as a captured CUDA graph (see _run_graphed)

    def _evaluate_chunk(self, x, q, t_scale, amp_scale, inclination, phi_ref,
                        times, taper_end_duration, negative_m=True):
        """Network evaluation and post-processing of one batch chunk, in torch on self.device.
        negative_m=False returns only the m > 0 modes (callers that use equatorial symmetry themselves).

        The same result as _evaluate_chunk_reference (the original, mode by mode implementation, kept for tests and
        the hybrid), computed with far less work: every phase rotation of a mode (its PN offset at the start of the
        grid, the merger reference) is folded into one complex factor per mode, and the strain is one contraction of
        the network output over the modes, so that the 7 + 7 modes are never materialised. Everything that does not
        depend on the network output (PN coefficients, spherical harmonics, scales, taper, target times) is prepared
        here; the rest is one device function, _post, which on CUDA, for batches up to GRAPH_MAX_BATCH, runs as a
        CUDA graph captured once per input shape: the same arithmetic without the per-operation launch overhead.
        Returns (domain, h) as torch tensors on self.device; domain is None if `times` is given, h is the strain if
        `inclination` is given, else a dict of modes.
        """
        dev = self.device
        n = x.shape[0]
        modes = [tuple(mode) for mode in self.modes_list]
        t = None
        if times is not None:
            t = torch.as_tensor(times, dtype=torch.float64, device=dev).expand(n, -1) / t_scale.to(dev)[:, None]
            if self.hybridize and bool((t < HYBRID_WINDOW[1]).any()):
                out = self._evaluate_chunk_reference(x, q, t_scale, amp_scale, inclination, phi_ref, times,
                                                     taper_end_duration)
                if not negative_m and inclination is None:
                    out = (out[0], {lm: v for lm, v in out[1].items() if lm[1] > 0})
                return out
            t = t.contiguous()
        k = self._post_constants()
        # PN coefficients of the non-(2,2) modes, from the parameters (on the host, before any device work)
        D = PNAmplitudes(q, x[:, 1], x[:, 2], device=dev, modes=k['others']).dense
        Yc = None
        if inclination is not None:
            Y = sylm(modes + [(l, -mm) for l, mm in modes], inclination, np.pi / 2 - phi_ref)
            K = len(modes)
            Y[K:] *= [(-1) ** l for l, _ in modes]
            Yc = torch.from_numpy(Y.reshape(2, K)).to(dev)
        a_s = amp_scale.to(dev, torch.float64) if amp_scale is not None else None
        # the compiled (AOTInductor) network cannot run inside a CUDA graph: evaluate it first, graph the rest
        net_in = self._sur_dimless(x.to(dev)) if self.backend_info.get('backend') == 'aoti' else x.to(dev)
        args = (net_in, D, D[:, k['odd_in_others']], Yc, a_s, t)
        config = (inclination is not None, taper_end_duration)
        if str(dev).startswith('cuda') and n <= self.GRAPH_MAX_BATCH and not self._graph_failed:
            out = self._run_graphed((n, None if t is None else t.shape[1]) + config, args, config)
        else:
            out = self._post(*args, config=config)
        domain = None
        if times is None:
            domain = k['base'].expand(n, -1) * t_scale.to(dev)[:, None]
        if inclination is None:
            out = {lm: out[:, j] for j, lm in enumerate(modes)}
            if negative_m and not self.keywords['Precessing']:
                for (l, mm) in modes:
                    if mm > 0 and (l, -mm) not in out:
                        out[(l, -mm)] = (-1) ** l * out[(l, mm)].conj()
        return domain, out

    def _post_constants(self):
        """Mode bookkeeping as device tensors, made once (no host-to-device copies inside _post)."""
        if getattr(self, '_post_k', None) is None:
            dev = self.device
            modes = [tuple(mode) for mode in self.modes_list]
            if not set(modes) <= set(NET_MODES) or (2, 2) not in modes:
                raise ValueError(f'modes_list must contain (2, 2) and only modes of {NET_MODES}, not {modes}')
            others = [lm for lm in modes if lm != (2, 2)]
            odd = [lm for lm in modes if lm[1] % 2 and lm[1] > 0]
            L = self._sur_dimless(torch.zeros(1, 3, device=dev)).shape[-1]
            self._post_k = dict(
                modes=modes, others=others, odd=odd, k22=modes.index((2, 2)), L=L,
                # network channels of the requested modes (None: all of them, in order)
                net_idx=None if modes == NET_MODES else torch.tensor([NET_MODES.index(lm) for lm in modes], dtype=torch.long, device=dev),
                others_idx=torch.tensor([modes.index(lm) for lm in others], dtype=torch.long, device=dev),  # long also when empty
                odd_idx=torch.tensor([modes.index(lm) for lm in odd], dtype=torch.long, device=dev),  # long also when empty
                odd_in_others=torch.tensor([others.index(lm) for lm in odd], dtype=torch.long, device=dev),  # long also when empty
                m=torch.tensor([lm[1] for lm in modes], dtype=torch.float64, device=dev),
                m_odd=torch.tensor([lm[1] for lm in odd], dtype=torch.float64, device=dev),
                base=torch.arange(-4096 + 100, 100, 4096 / L, dtype=torch.float64, device=dev),
                pw=torch.arange(8, device=dev),
            )
            self._graphs, self._graph_failed = {}, False
        return self._post_k

    def _post(self, x, D, D_odd, Yc, a_s, t, config):
        """The device part of _evaluate_chunk: network, inter-mode phases, merger reference, taper, interpolation,
        sum over the modes. Pure device work (no host synchronisation or host-to-device copies), so that it can be
        captured in a CUDA graph. Returns the strain (n, L or T) if Yc is given, else the modes (n, K, L or T)."""
        strain, taper_end_duration = config
        k = self._post_constants()
        single = self.post_precision == 'single'
        rdt, cdt = (torch.float32, torch.complex64) if single else (torch.float64, torch.complex128)
        h = x if x.is_complex() else self._sur_dimless(x)  # (n, K, L) complex64 modes (x: their network input)
        if k['net_idx'] is not None:  # a subset of the modes (e.g. (2,2) only)
            h = h[:, k['net_idx']]
        n, K, L = h.shape
        base = k['base']
        domain = base.expand(n, -1)

        def pn(Dm, v):  # PN amplitudes sum_k D[..., k] v^k (k < 8) + D[..., 8] v^6 log(16 v^2)
            P = torch.cat([v[:, None] ** k['pw'], (v ** 6 * torch.log(16 * v * v))[:, None]], 1)
            return torch.einsum('nmk,nk->nm', Dm, P.to(Dm.dtype))

        # one complex factor per mode, c_k: the PN phase of the mode relative to (2,2) at the start of the grid
        # (see _evaluate_chunk_reference), times exp(i m Phi_pk) for the merger reference
        angle_22 = torch.angle(h[:, k['k22'], :2]).double()
        dphi = torch.remainder(angle_22[:, 1] - angle_22[:, 0] + math.pi, 2 * math.pi) - math.pi
        v0 = (dphi.abs() / (base[1] - base[0]) / 2.0) ** (1.0 / 3.0)
        Hs = pn(D, v0)
        c = torch.ones(n, K, dtype=torch.complex128, device=h.device)
        c[:, k['others_idx']] = torch.exp(1j * torch.angle(Hs))  # exp(i arg H); finite where H = 0 (q = 1: odd modes)
        if self.phase_reference == 'merger':
            def odd_at(ia):
                at = torch.gather(h, 2, ia[:, None, None].expand(-1, K, 1))[..., 0].conj().to(torch.complex128) * c
                return at[:, k['odd_idx']]
            phi_pk = merger_phase(base, h[:, k['k22']].conj().to(torch.complex128), k['odd'], odd_at, None, None, None,
                                  pn_odd=lambda v: pn(D_odd, v), m_odd=k['m_odd'])
            c = c * torch.exp(1j * k['m'][None] * phi_pk[:, None])
        if a_s is not None:
            c = c * a_s[:, None]
        sigma = None
        if taper_end_duration is not None:  # Planck taper over the last taper_end_duration M
            tol = 0.005
            val = (domain[:, -1:] - domain) / taper_end_duration
            v = val.clamp(tol, 1.0 - tol)
            sigma = 1.0 / (torch.exp(1.0 / v - 1.0 / (1.0 - v)) + 1.0)
            sigma = torch.where(val < tol, 0.0, torch.where(val > 1.0 - tol, 1.0, sigma)).to(rdt)
        if strain:
            # h+ - i hx = sum_k [Y_lm p_k + (-1)^l Y_l-m conj(p_k)] with p_k = conj(h_k) c_k the physical mode
            # (equatorial symmetry for -m) = sum_k [a_k conj(h_k) + b_k h_k], a_k = Y_lm c_k, b_k = (-1)^l Y_l-m conj(c_k)
            out = _contract_modes(h, Yc[0][None] * c, Yc[1][None] * c.conj(), rdt, cdt)
            if sigma is not None:
                out = out * sigma
            if t is not None:
                out = row_interpolator(t, domain)(out)
            return out
        # all modes at once: taper on the grid, onto the requested times, then the per-mode factors in one pass
        hh = h.to(cdt)
        if sigma is not None:
            hh = hh * sigma[:, None]
        if t is not None:
            hh = row_interpolator_modes(t, domain, rdt)(hh)
        return hh.conj() * c.to(cdt)[:, :, None]

    def _run_graphed(self, key, args, config, max_graphs=8):
        """_post through a CUDA graph captured once per key (batch size, number of target times, strain or modes,
        taper): the inputs are copied into the graph's static buffers, the graph is replayed and its output cloned.
        The arithmetic is that of _post; only the launch overhead goes away."""
        g = self._graphs.get(key)
        if g is None:
            if len(self._graphs) >= max_graphs:
                self._graphs.pop(next(iter(self._graphs)))
            static = [a.clone() if a is not None else None for a in args]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):  # warm-up outside the capture (lazy initialisations, allocator)
                    self._post(*static, config=config)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, capture_error_mode='thread_local'):
                    out = self._post(*static, config=config)
            except RuntimeError as e:  # not capturable in this setup: run eagerly from now on (same results)
                self._graph_failed = True
                warnings.warn(f'DANSur: CUDA graph capture failed ({str(e).splitlines()[0]}); small batches run '
                              'without it (same results, more launch overhead).', RuntimeWarning, stacklevel=3)
                return self._post(*args, config=config)
            g = self._graphs[key] = (graph, static, out)
        graph, static, out = g
        for buf, a in zip(static, args):
            if a is not None:
                buf.copy_(a)
        graph.replay()
        return out.clone()

    def _evaluate_chunk_reference(self, x, q, t_scale, amp_scale, inclination, phi_ref,
                                  times, taper_end_duration):
        """Network evaluation and post-processing of one batch chunk, in torch on self.device.

        Follows the dtypes of the original numpy implementation: complex64 network
        output, float64/complex128 from the phase alignment on.
        Returns (domain, h) as torch tensors on self.device; domain is None if
        `times` is given, h is the strain if `inclination` is given, else a dict of modes.
        """
        dev = self.device
        n = x.shape[0]
        h = self._sur_dimless(x.to(dev))  # (n, n_modes, L), complex64
        L = h.shape[-1]
        modes = [tuple(mode) for mode in self.modes_list]

        # Time grid in M. The network is trained with the peak at t = 0 (SXS max_norm_time
        # lies on a grid point), so the grid is fixed; re-finding the peak with an argmax
        # would snap it to a neighbouring sample and shift the waveform by 0.5 M or more.
        base = torch.arange(-4096 + 100, 100, 4096 / L, dtype=torch.float64, device=dev)
        domain = base.expand(n, -1)

        # Phase of each mode relative to (2,2) at the start of the grid, from the PN amplitudes at
        # the initial velocity. The network's modes each start at zero phase (the training never
        # sees inter-mode phases), so these offsets set them; higher-order PN matters here, the
        # 1.5PN amplitudes left the (3,3) ~0.04 rad off near merger.
        angle_22 = torch.angle(h[:, modes.index((2, 2)), :2]).double()
        dphi = torch.remainder(angle_22[:, 1] - angle_22[:, 0] + math.pi, 2 * math.pi) - math.pi
        v0 = (dphi.abs() / (domain[:, 1] - domain[:, 0]) / 2.0) ** (1.0 / 3.0)
        # The requested times in M, and the inspiral if they reach before the hybrid window
        t = None if times is None else torch.as_tensor(times, dtype=torch.float64, device=dev).expand(n, -1) / t_scale.to(dev)[:, None]
        insp = (PhenomTInspiral(q, x[:, 1], x[:, 2], device=dev)
                if t is not None and self.hybridize and bool((t < HYBRID_WINDOW[1]).any()) else None)
        H = pn_amplitudes([lm for lm in modes if lm != (2, 2)], v0, q, x[:, 1], x[:, 2],
                          amp=None if insp is None else insp.amp)
        h_modes = {}
        for k, (l, m) in enumerate(modes):
            hlm = h[:, k].conj().to(torch.complex128)
            if (l, m) != (2, 2):
                hlm = hlm * torch.exp(1j * torch.angle(H[(l, m)]))[:, None]
            h_modes[(l, m)] = hlm
        # phi_ref = orbital phase at the merger (continuous in the parameters; see merger_reference)
        if self.phase_reference == 'merger':
            h_modes, _ = merger_reference(base, h_modes, q, x[:, 1], x[:, 2])

        # Planck taper over the last taper_end_duration M
        if taper_end_duration is not None:
            tol = 0.005
            val = (domain[:, -1:] - domain) / taper_end_duration
            v = val.clamp(tol, 1.0 - tol)
            sigma = 1.0 / (torch.exp(1.0 / v - 1.0 / (1.0 - v)) + 1.0)
            sigma = torch.where(val < tol, 0.0, torch.where(val > 1.0 - tol, 1.0, sigma))
            h_modes = {mode: hlm * sigma for mode, hlm in h_modes.items()}

        # Onto the requested times (in M), continued with the inspiral before the network grid
        if t is not None:
            if insp is not None:
                h_modes = hybridise(t, base, h_modes, insp)
            else:
                interp = row_interpolator(t, domain)
                h_modes = {k: interp(v) for k, v in h_modes.items()}

        if inclination is not None:
            # Strain h = h+ - i hx at (inclination, pi/2 - phi_ref), LAL convention;
            # for nonprecessing systems the m<0 modes follow from equatorial symmetry
            from gwsurrogate.surrogate import _sYlm
            phi = np.pi / 2 - phi_ref
            out = 0
            for (l, m), hlm in h_modes.items():
                out = out + _sYlm(-2, l, m, inclination, phi) * hlm
                if m > 0 and not self.keywords['Precessing']:
                    out = out + (-1) ** l * _sYlm(-2, l, -m, inclination, phi) * hlm.conj()
        else:
            out = h_modes
            if not self.keywords['Precessing']:
                for (l, m) in list(h_modes):
                    if m > 0 and (l, -m) not in h_modes:
                        h_modes[(l, -m)] = (-1) ** l * h_modes[(l, m)].conj()

        # Physical units
        if amp_scale is not None:
            a = amp_scale.to(dev)[:, None]
            out = out * a if inclination is not None else {k: v * a for k, v in out.items()}
        return (domain * t_scale.to(dev)[:, None] if times is None else None), out

    def _load_dimless_surrogate(self, path=None):
        """The network: (n, 3) float32 (q, chi1z, chi2z) -> (n, n_modes, L) complex64 modes on the native grid,
        through the backend chosen in __init__ (see dansur.surrogate.fastnet.load_network). Stored as
        self._sur_dimless; self.backend_info records the backend actually used."""
        from .fastnet import load_network
        net, self.backend_info = load_network(self.device, path, self.backend)
        return net
    def _get_intrinsic_parameters(self, q, chiA0, chiB0, precessing_opts,
            tidal_opts, par_dict):
        """
        This function, which must be overriden for each derived class of
        SurrogateEvaluator, puts all intrinsic parameters of the surrogate
        into a single array.
        For example:
            For NRHybSur3dq8: x = [q, chiA0, chiB0].
            For NRSur7dq4: x = [q, chiA, chiB], where chiA/chiB are vectors of
                size 3.
        """
        # print(q, chiA0, chiB0)
        # print(q.shape, chiA0.shape, chiB0.shape)
        # check inputs are torch tensors. If not, convert them
        #if not isinstance(q, torch.Tensor):
        #    q = torch.tensor(q)
        #if not isinstance(chiA0, torch.Tensor):
        #    chiA0 = torch.tensor(chiA0)
        #if not isinstance(chiB0, torch.Tensor):
        #    chiB0 = torch.tensor(chiB0)
        # print((chiA0).shape)
        # print(np.sum(chiA0, axis=-1))
        if (chiA0).shape[-1] != 1:
            if (chiA0.sum(dim=-1) != chiA0[...,-1]).any():
                raise Exception('chiA0 should have only the z component if 3 dimensional')
            chiA0 = chiA0[...,2]
        if (chiB0).shape[-1] != 1:
            if (chiB0.sum(dim=-1) != chiB0[...,-1]).any():
                raise Exception('chiB0 should have only the z component if 3 dimensional')
            chiB0 = chiB0[...,2]


        if len(q.shape) == 0:
                q = q.unsqueeze(0)
        if len(chiA0.shape) == 0:
                chiA0 = chiA0.unsqueeze(0)
        if len(chiB0.shape) == 0:
                chiB0 = chiB0.unsqueeze(0)
        if (q<=1).all(): q = 1./q

        # check for batch dimension. If not present, add it
        
        # if len(q.shape) == 1:
        #     q = q.unsqueeze(-1)
        #if (chiA0).shape[-1] != 1:
        #    chiA0 = chiA0[...,2]
        #if (chiB0).shape[-1] != 1:
        #    chiB0 = chiB0[...,2]
        # print(q, chiA0, chiB0)
        # print(chiA0.shape,chiB0.shape)

        q_in = q if (q<=1.).all() else 1./q
        torch_inputs = torch.stack((q_in, chiA0, chiB0)).float().T
        if len(torch_inputs.shape) == 3:
            torch_inputs = torch_inputs.squeeze(0)
        return torch_inputs
    def _check_params(self, q, chiA0, chiB0, precessing_opts, tidal_opts,
            par_dict):
        """ Checks that the parameters are valid.

            Raises a warning if outside self.soft_param_lims and
            raises an error if outside self.hard_param_lims.
            If these are None, skips the checks.

            Also some sanity checks for precessing and tidal models.
        """
        ## Allow violations within this value.
        # Sometimes, chi can be 1+1e-16 due to machine precision limitations,
        # this will ignore such cases
        grace = 1e-14

        chiAmag = torch.linalg.norm(chiA0, dim=-1) if len(chiA0.shape)!=1 else chiA0
        chiBmag = torch.linalg.norm(chiB0, dim=-1) if len(chiB0.shape)!=1 else chiB0

        if not self.keywords['Precessing']:
            # print(chiA0.shape,chiB0.shape)
            # print(chiA0[..., :2])
            # print(torch.linalg.norm(chiA0[..., :2]) )
            if chiA0.shape[-1]==1:
                assert chiB0.shape[-1]==1

            else:
                if (torch.linalg.norm(chiA0[..., :2]) > grace
                        or torch.linalg.norm(chiB0[..., :2]) > grace):
                    raise Exception('Got precessing spins for a nonprecessing '
                        'model')

                if precessing_opts is not None:
                    raise Exception('precessing_opts should be None for '
                            'nonprecessing models')


        if self.keywords['Tidal']:
            if (tidal_opts is None) or (('Lambda1' not in tidal_opts.keys())
                    or ('Lambda2' not in tidal_opts.keys())):
                raise Exception('Tidal parameters Lambda1 and Lambda2 should '
                        'be passed through tidal_opts for this model.')
        else:
            if tidal_opts is not None:
                raise Exception('tidal_opts should be None for nontidal '
                        'models')


        # Extrapolation checks
        if self.hard_param_lims is not None:
            qMax = self.hard_param_lims[0]
            chiMax = self.hard_param_lims[1]
            if (q > qMax + grace).any() or (q < 0.99).any():
                # print(q.shape)
                raise Exception(f'Mass ratio q={q} is outside allowed '
                    f'range: 1<=q<={qMax}')
            # print(chiAmag, chiAmag.shape)
            if (chiAmag > chiMax + grace).any():
                raise Exception(f'Spin magnitude of BhA={chiAmag} is outside '
                    f'allowed range: chi<={chiMax}')
            if (chiBmag > chiMax + grace).any():
                raise Exception(f'Spin magnitude of BhB={chiBmag} is outside '
                    f'allowed range: chi<={chiMax}')

        if self.soft_param_lims is not None:
            qMax = self.soft_param_lims[0]
            chiMax = self.soft_param_lims[1]
            if (q > qMax).any():
                
                warnings.warn('Mass ratio q=%.4f is outside training '
                    'range: 1<=q<=%.4f'%(q.max(), qMax))
            if (chiAmag > chiMax).any():
                warnings.warn('Spin magnitude of BhA=%.4f is outside '
                    'training range: chi<=%.4f'%(chiAmag, chiMax))
            if (chiBmag > chiMax).any():
                warnings.warn('Spin magnitude of BhB=%.4f is outside '
                    'training range: chi<=%.4f'%(chiBmag, chiMax))
    # @torch.compile(mode='reduce-overhead', fullgraph=True, dynamic=True)
    @staticmethod
    def to_wave(x):
        wav = x[...,:x.shape[-1]//2]*torch.exp(1j*x[...,x.shape[-1]//2:])
        # wav = torch.roll(wav, 50, dims=-1)
        return wav
    @torch.inference_mode()
    def __call__(self, q, chiA0, chiB0, M=None, dist_mpc=None, f_low=0,
        f_ref=None, dt=None, df=None, times=None, freqs=None,
        mode_list=None, ellMax=None, inclination=None, phi_ref=0,
        precessing_opts=None, tidal_opts=None, par_dict=None,
        units='dimensionless', skip_param_checks=False,
        taper_end_duration=None, DEBUG=False):
        r"""
    INPUT
    =====
    q :         Mass ratio, mA/mB >= 1.
    chiA0:      Dimensionless spin vector of the heavier black hole at
                reference epoch.
    chiB0:      Dimensionless spin vector of the lighter black hole at
                reference epoch.

                This follows the same convention as LAL, where the spin
                components are defined as:
                \chi_z = \chi \cdot \hat{L}, where L is the orbital angular
                    momentum vector at the epoch.
                \chi_x = \chi \cdot \hat{n}, where n = body2 -> body1 is the
                    separation vector at the epoch. body1 is the heavier body.
                \chi_y = \chi \cdot \hat{L \cross n}.
                These spin components are frame-independent as they are
                defined using vector inner products. This is equivalent to
                specifying the spins in the coorbital frame used in the
                surrogate papers.

    M, dist_mpc: Either specify both M and dist_mpc or neither.
        M        :  Total mass (solar masses). Default: None.
        dist_mpc :  Distance to binary system (MegaParsecs). Default: None.

    f_low :     Instantaneous initial frequency of the (2, 2) mode. In
                practice, this is estimated to be twice the initial orbital
                frequency in the coprecessing frame. Note: the coprecessing
                frame is the minimal rotation frame of arXiv:1110.2965.

                f_low should be in cycles/M if units = 'dimensionless',
                should be in Hertz if units = 'mks'.
                If 0, the entire waveform is returned.
                Default: None, must be specified by user.

                NOTE: For some models like NRSur7dq4, f_low=0 is recommended.
                The role of f_low is only to truncate the lower frequencies
                before returning the waveform. Since this model is already
                very short, this truncation is not required. On the other hand,
                f_ref is used to set the reference epoch, and can be freely
                specified.

                WARNING: Using f_low=0 with a small dt (like 0.1M) can lead to
                very expensive evaluation for hybridized surrogates like
                NRHybSur3dq8.

    f_ref:      Frequency used to set the reference epoch at which the
                reference frame is defined and the spins are specified.
                See below for definition of the reference frame.
                Should be in cycles/M if units = 'dimensionless', should be
                in Hertz if units = 'mks'.
                Default: If f_ref is not given, we set f_ref = f_low. If
                f_low is 0, this corresponds to the initial index.

                For time domain models, f_ref is used to determine a t_ref,
                such that the orbital frequency in the coprecessing frame
                equals f_ref/2 at t=t_ref.

    dt, df :    Time/Frequency step size, specify at most one of dt/df,
                depending on whether the surrogate is a time/frequency domain
                surrogate.
                Default: None. If None, the internal domain of the surrogate is
                used, which can be nonuniformly sampled.
                dt (df) Should be in M (cycles/M) if units = 'dimensionless',
                should be in seconds (Hertz) if units = 'mks'. Do not specify
                times/freqs if using dt/df.


    times, freqs:
                Array of time/frequency samples at which to evaluate the
                waveform, depending on whether the surrogate is a
                time/frequency domain surrogate. time (freqs) should be in
                M (cycles/M) if units = 'dimensionless', should be in
                seconds (Hertz) if units = 'mks'. Do not specify dt/df if
                using times/freqs. Default None.

    ellMax:     Maximum ell index for modes to include. All available m
                indicies for each ell will be included automatically. The 
                m<0 modes will automatically be included for nonprecessing
                models. 
                Default: None, in which case all available ells will be
                included. 

    mode_list : A list of (ell, m) modes tuples to be included. Valid only
                for nonprecessing models.

                Example: mode_list = [(2,2),(2,1)].
                Default: None, in which case all available modes are included.

                At most one of ellMax and mode_list can be specified.

                Note: mode_list is allowed only for nonprecessing models; for
                precessing models use ellMax. For precessing systems, all m
                indices of a given ell index mix with each other, so there is
                no clear hierarchy. To get the individual modes just don't
                specify inclination and a dictionary of modes will be returned.

                Note: When the inclination is set, the m<0 modes are 
                automatically included. For example, passing mode_list = [(2,2)] 
                will include the (2,2) and (2,-2) modes in the computation of
                the strain.

                Note: When the inclination is None, the m<0 modes are
                automatically generated.

    inclination : Inclination angle between the orbital angular momentum
                direction at the reference epoch and the line-of-sight to the
                observer. If inclination is None, the mode data is returned
                as a dictionary.
                Default: None.

    phi_ref :   The azimuthal angle on the sky of the source frame following
                the LAL convention.
                Default: 0.

                If inclination/phi_ref are specified, the complex strain (h =
                hplus -i hcross) evaluated at (inclination, pi/2 - phi_ref) on
                the sky of the reference frame is returned. This follows the
                same convention as LAL. See below for definition of the
                reference frame.

    precessing_opts:
                A dictionary containing optional parameters for a precessing
                surrogate model. Default: None.
                Allowed keys are:
                init_orbphase: The orbital phase in the coprecessing frame
                    at the reference epoch.
                    Default: 0, in which case the coorbital frame and
                    coprecessing frame are the same.
                init_quat: The unit quaternion (length 4 vector) giving the
                    rotation from the coprecessing frame to the inertial frame
                    at the reference epoch.
                    Default: None, in which case the coprecessing frame is the
                    same as the inertial frame.
                return_dynamics:
                    Return the frame dynamics and spin evolution along with
                    the waveform. Default: False.
                Example: precessing_opts = {
                                    'init_orbphase': 0,
                                    'init_quat': [1,0,0,0],
                                    'return_dynamics': True
                                    }

    tidal_opts:
                A dictionary containing optional parameters for a tidal
                surrogate model. Default: None.
                Allowed keys are:
                Lambda1: The tidal deformability parameter for the heavier
                    object.
                Lambda2: The tidal deformability parameter for the lighter
                    object.
                Example: tidal_opts = {'Lambda1': 200, 'Lambda2': 300}


    par_dict:   A dictionary containing any additional parameters needed for a
                particular surrogate model. Default: None.

    units:      'dimensionless' or 'mks'. Default: 'dimensionless'.
                If 'dimensionless': Any of f_low, f_ref, dt, df, times and
                    freqs, if specified, must be in dimensionless units. That
                    is, dt/times should be in units of M, while f_ref, f_low
                    and df/freqs should be in units of cycles/M.
                    M and dist_mpc must be None. The waveform and domain are
                    returned as dimensionless quantities as well.
                If 'mks': Any of f_low, f_ref, dt, df, times and freqs, if
                    specified, must be in MKS units. That is, dt/times should
                    be in seconds, while f_ref, f_low and df/freqs should be
                    in Hz. M and dist_mpc must be specified. The waveform and
                    domain are returned in MKS units as well.


    skip_param_checks :
                Skip sanity checks for inputs. Use this if you want to
                extrapolate outside allowed range. Default: False.

    taper_end_duration:
                Taper the last TAPER_END_DURATION (M) of a time-domain waveform
                in units of M. For exmple, passing 40 will taper the last 40M.
                When set to None, no taper is applied
                Default: None.

    RETURNS
    =====

    domain, h, dynamics


    domain :    Array of time/frequency samples corresponding to h and
                dynamics, depending on whether the surrogate is a
                time/frequency domain model. This is the same as times/freqs
                if times/freqs are given as an inputs.
                For time domain models the time is set to 0 at the peak of
                the waveform. The time (frequency) values are in M (cycles/M)
                if units = 'dimensionless', they are in seconds (Hertz) if
                units = 'mks'

    h :         The waveform.
                    If inclination is specified, the complex strain (h = hplus
                    -i hcross) evaluated at (inclination, pi/2 - phi_ref) on
                    the sky of the reference frame is returned. This follows
                    the LAL convention, see below for details.  This includes
                    all modes given in the ellMax/mode_list argument. For
                    nonprecessing systems the m<0 modes are automatically
                    deduced from the m>0 modes. To see if a model is precessing
                    check self.keywords.

                    Else, h is a dictionary of available modes with (l, m)
                    tuples as keys. For example, h22 = h[(2,2)].

                    If M and dist_mpc are given, the physical waveform
                    at that distance is returned. Else, it is returned in
                    code units: r*h/M extrapolated to future null-infinity.

    dynamics:   A dict containing the frame dynamics and spin evolution. This
                is None for nonprecessing models. This is also None if
                return_dynamics in precessing_opts is False (Default).

                The dynamics include (L=len(domain)):

                q_copr = dynamics['q_copr']
                    The quaternion representing the coprecessing frame with
                    shape (4, L)
                orbphase = dynamics['orbphase']
                    The orbital phase in the coprecessing frame with length L.
                chiA = dynamics['chiA']
                    The inertial frame chiA with shape (L, 3)
                chiB = dynamics['chiB']
                    The inertial frame chiB with shape (L, 3)


    IMPORTANT NOTES:
    ===============

    The reference frame (or inertial frame) is defined as follows:
        The +ve z-axis is along the orbital angular momentum at the reference
        epoch. The separation vector from the lighter BH to the heavier BH at
        the reference epoch is along the +ve x-axis. The y-axis completes the
        right-handed triad. The reference epoch is set using f_ref.

        Now, if inclination/phi_ref are given, the waveform is evaluated at
        (inclination, pi/2 - phi_ref) in the reference frame. This agrees with
        the LAL convention. See LIGO DCC document T1800226 for the LAL frame
        diagram.
        """

        if not isinstance(q, torch.Tensor):
            q = torch.tensor(q)
            if len(q.shape) == 0:
                q = q.unsqueeze(0)
        if not isinstance(chiA0, torch.Tensor):
            chiA0 = torch.tensor(chiA0)
            if len(chiA0.shape) == 0:
                chiA0 = chiA0.unsqueeze(0)
        if not isinstance(chiB0, torch.Tensor):
            chiB0 = torch.tensor(chiB0)
            if len(chiB0.shape) == 0:
                chiB0 = chiB0.unsqueeze(0)
        if (q<=1).all(): q = 1./q

        # Sanity checks
        if not skip_param_checks:

            if (M is None) ^ (dist_mpc is None):
                raise ValueError("Either specify both M and dist_mpc, or "
                        "neither")

            if (M is not None) ^ (units == 'mks'):
                raise ValueError("M/dist_mpc must be specified if and only if"
                    " units='mks'")

            if (dt is not None) and (self._domain_type != 'Time'):
                raise ValueError("%s is not a Time domain model, cannot "
                        "specify dt"%self.name)

            if (times is not None) and (self._domain_type != 'Time'):
                raise ValueError("%s is not a Time domain model, cannot "
                        "specify times"%self.name)

            if (df is not None) and (self._domain_type != 'Frequency'):
                raise ValueError("%s is not a Frequency domain model, cannot"
                    " specify df"%self.name)

            if (freqs is not None) and (self._domain_type != 'Frequency'):
                raise ValueError("%s is not a Frequency domain model, cannot"
                    " specify freqs"%self.name)

            if (dt is not None) and (times is not None):
                raise ValueError("Cannot specify both dt and times.")

            if (df is not None) and (freqs is not None):
                raise ValueError("Cannot specify both df and freqs.")

            if (f_low is None):
                raise ValueError("f_low must be specified.")

            if (f_ref is not None) and (f_ref < f_low):
                raise ValueError("f_ref cannot be lower than f_low.")

            if (mode_list is not None) and (ellMax is not None):
                raise ValueError("Cannot specify both mode_list and ellMax.")

            if (mode_list is not None) and self.keywords['Precessing']:
                raise ValueError("mode_list is not allowed for precessing "
                        "models, use ellMax instead.")

            if (taper_end_duration is not None) and self._domain_type !='Time':
                raise ValueError("%s is not a Time domain model, cannot taper")

            # more sanity checks including extrapolation checks
            self._check_params(q, chiA0, chiB0, precessing_opts, tidal_opts,
                    par_dict)


        x = self._get_intrinsic_parameters(q, chiA0, chiB0, precessing_opts,
            tidal_opts, par_dict)
        # print(x)

        # Get scalings from dimensionless units to mks units
        if units == 'dimensionless':
            amp_scale = np.ones_like(q)
            t_scale = np.ones_like(q)
        elif units == 'mks':
            M=np.array(M)
            dist_mpc=np.array(dist_mpc)
            if (not isinstance(M, np.ndarray) or M.ndim == 0) or \
               (not isinstance(dist_mpc, np.ndarray) or dist_mpc.ndim == 0):
                if (isinstance(M, np.ndarray) and M.ndim!=0) or (isinstance(dist_mpc, np.ndarray) and dist_mpc.ndim!=0):
                    if isinstance(M, np.ndarray) and M.ndim != 0:
                        dist_mpc = np.tile(dist_mpc, M.shape[0])
                    elif isinstance(dist_mpc, np.ndarray) and dist_mpc.ndim != 0:
                        M = np.tile(M, dist_mpc.shape[0])
                else:
                    M = np.array([M])
                    dist_mpc = np.array([dist_mpc])
            
            
            amp_scale = \
                M*_gwtools.Msuninsec*_gwtools.c/(1e6*dist_mpc*_gwtools.PC_SI)
            t_scale = _gwtools.Msuninsec * M
        else:
            raise Exception('Invalid units')

        if dt is not None:
            raise ValueError('dt is not supported; pass a uniform `times` array instead.')

        t_scale = torch.as_tensor(np.broadcast_to(t_scale, q.shape), dtype=torch.float64)
        amp_scale = (torch.as_tensor(np.broadcast_to(amp_scale, q.shape), dtype=torch.float64)
                     if np.array(amp_scale != 1).any() else None)

        # Chunked so large batches fit in GPU memory; only final results leave the
        # device, copied straight into preallocated CPU outputs
        out = {}
        for i in range(0, x.shape[0], 1024):
            sl = slice(i, i + 1024)
            domain_c, h_c = self._evaluate_chunk(
                x[sl], q[sl], t_scale[sl], None if amp_scale is None else amp_scale[sl],
                inclination, phi_ref, times, taper_end_duration)
            parts = dict(h_c) if inclination is None else {'h': h_c}
            if domain_c is not None:
                parts['domain'] = domain_c
            for key, t in parts.items():
                if key not in out:
                    out[key] = torch.empty((x.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype)
                out[key][sl] = t

        dynamics = None
        domain = out.pop('domain', None)
        interp_h = out['h'].numpy() if inclination is not None else {k: v.numpy() for k, v in out.items()}
        interp_domain = times if times is not None else domain.numpy()

        # Squeeze batch dimension if N = 1
        if q.shape[0] == 1:
            if isinstance(interp_h, dict):
                interp_h = {mode: hlm[0] for mode, hlm in interp_h.items()}
            else:
                interp_h = interp_h[0] # type: ignore
            interp_domain = interp_domain[0] if times is None else interp_domain # type: ignore

        return interp_domain, interp_h, dynamics
