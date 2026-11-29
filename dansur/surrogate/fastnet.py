"""Fast backends for the DANSur_HM network (the part that maps (q, chi1z, chi2z) to the 7 modes on the native grid).

Backends (DANSur(backend=...)):
  'auto'        (default) 'aoti' on CUDA when available, else 'eager'.
  'aoti'        AOTInductor package compiled for this GPU, torch and Triton version. Built on first use (~1 min,
                once per machine) and cached; later loads take ~1-2 s. If the build fails, falls back to 'eager'
                with a warning, and the failure is remembered until something in the cache key changes or
                `dansur build --force` is run.
  'eager'       The same network as plain PyTorch: the 7 per-mode MLPs as batched matmuls, inverse PCA with
                baddbmm, complex modes from amp cos / amp sin. No compiler needed; ~2x the TorchScript model on GPU and CPU.
  'torchscript' The bundled TorchScript model as exported after training (reproduces earlier results bit for bit).
'eager' and 'aoti' agree with 'torchscript' to float32 rounding: max |dh| / max |h| of a few 1e-3 at most for the
raw modes (phases reach 10^2 - 10^3 rad; float32 sums in a different order), ~1e-5 for the final waveforms.

Cache: $DANSUR_CACHE_DIR, else $XDG_CACHE_HOME/dansur, else ~/.cache/dansur. DANSUR_AOTI=0 disables the AOTInductor
backend ('auto' then means 'eager').

Command line (`dansur ...`, or `python -m dansur.surrogate.fastnet ...`):
  dansur info                 backends available here, cache directory, cached packages
  dansur build [--force]      build the package for this GPU now (e.g. in a GPU job, before a long run)
  dansur check                agreement and speed of every backend on this machine
  dansur clear-cache          delete the cached packages
"""
import argparse, hashlib, json, os, sys, time, traceback, warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE_VERSION = '1'  # bump when the exported graph changes
DEFAULT_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'DANSur_HM_jitted.pt')
BACKENDS = ('auto', 'aoti', 'eager', 'torchscript')


# ---------------------------------------------------------------------------------------------- the network
class StackedNet(nn.Module):
    """The DANSur_HM network with the per-mode MLPs stacked (weights (n_modes, in, out)) for batched matmuls.

    x: (batch, 3) float32 (q, chi1z, chi2z). Returns complex64 (n_modes, batch, L); with real_output=True,
    float32 (n_modes, batch, L, 2) with the polar step as real ops (what is exported: no complex dtypes in the
    graph, and Inductor fuses the cos / sin / multiply)."""

    def __init__(self, sd, n_modes=7, real_output=False):
        super().__init__()
        st = lambda key: torch.stack([sd[f'decoders.{i}.{key}'] for i in range(n_modes)])
        for k, j in enumerate((0, 2, 4, 6)):
            self.register_buffer(f'w{k}', st(f'decoder.{j}.weight').transpose(1, 2).contiguous())
            self.register_buffer(f'b{k}', st(f'decoder.{j}.bias')[:, None, :].contiguous())
        for name, key in (('ab', 'amp_basis'), ('am', 'amp_mean'), ('pb', 'phase_basis'), ('pm', 'phase_mean')):
            self.register_buffer(name, st(key).contiguous())
        self.n_modes, self.na, self.real_output = n_modes, int(self.ab.shape[1]), real_output

    def forward(self, x):
        h = x.unsqueeze(0).expand(self.n_modes, -1, -1)
        h = F.gelu(torch.baddbmm(self.b0, h, self.w0))
        h = F.gelu(torch.baddbmm(self.b1, h, self.w1))
        h = F.gelu(torch.baddbmm(self.b2, h, self.w2))
        c = torch.baddbmm(self.b3, h, self.w3)
        amp = torch.baddbmm(self.am, c[:, :, :self.na], self.ab)
        ph = torch.baddbmm(self.pm, c[:, :, self.na:], self.pb)
        if self.real_output:
            return torch.stack((amp * torch.cos(ph), amp * torch.sin(ph)), -1)
        return torch.complex(amp * torch.cos(ph), amp * torch.sin(ph))  # = torch.polar, ~4x faster on CPU


def _load_torchscript(path, device):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)  # torch.jit.load is deprecated in recent torch
        m = torch.jit.load(path, map_location=device)
    # the exported invPCA layers store the export device as a string and move their inputs there on every call
    for module in m.modules():
        if hasattr(module, 'device'):
            module.device = str(device)
    return m.eval()


def _weights(path, device):
    sd = _load_torchscript(path, 'cpu').state_dict()
    n = len({k.split('.')[1] for k in sd if k.startswith('decoders.')})
    return {k: v.to(device) for k, v in sd.items()}, n


def _eager(path, device):
    sd, n = _weights(path, device)
    m = StackedNet(sd, n).eval()

    def net(x):
        # Fresh, aligned float32 copy: on CPU the batched matmuls round differently for transposed or unaligned
        # inputs (DANSur passes a transpose; slices of a batch start unaligned), ~3e-5 relative, which made the
        # bilby-source and batched PE paths disagree. The copy makes the result depend on the values only.
        with torch.no_grad():
            return m(x.to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)).permute(1, 0, 2)
    return net


# ---------------------------------------------------------------------------------------------- the cache
def cache_dir():
    d = (os.environ.get('DANSUR_CACHE_DIR')
         or os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache'), 'dansur'))
    os.makedirs(d, exist_ok=True)
    return d


def _weights_hash(path, n=1 << 20):
    """Content hash of the weights file, cached by (real path, size, mtime) so it is computed once."""
    st, real = os.stat(path), os.path.realpath(path)
    entry = dict(size=st.st_size, mtime_ns=st.st_mtime_ns)
    index = os.path.join(cache_dir(), 'weights_hashes.json')
    try:
        with open(index) as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    rec = known.get(real)
    if rec and all(rec.get(k) == v for k, v in entry.items()):
        return rec['sha']
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(n):
            h.update(chunk)
    known[real] = dict(entry, sha=h.hexdigest()[:16])
    tmp = f'{index}.{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(known, f, indent=1)
    os.replace(tmp, index)
    return known[real]['sha']


def _triton_version():
    try:
        import triton
        return triton.__version__
    except Exception:
        return 'none'


def cache_key(device, path=DEFAULT_WEIGHTS):
    """Everything the compiled package depends on: GPU architecture, torch, CUDA, Triton, the weights, this code."""
    cc = torch.cuda.get_device_capability(torch.device(device))
    parts = dict(sm=f'{cc[0]}{cc[1]}', torch=torch.__version__.split('+')[0], cuda=torch.version.cuda or 'none',
                 triton=_triton_version(), weights=_weights_hash(path), v=CACHE_VERSION)
    return 'dansur-' + '-'.join(f'{k}{v}' for k, v in parts.items()).replace('.', '_'), parts


def _lock(f):
    try:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX)
    except ImportError:  # no fcntl (Windows): no locking; Triton / AOTInductor are Linux-only there anyway
        pass


def build(device='cuda', path=DEFAULT_WEIGHTS, force=False, quiet=False):
    """Build (or find) the AOTInductor package for this GPU. Returns (package path, built_now). Raises on failure.

    Concurrent processes build it once: the others wait on a lock and then load it. A failed build is recorded
    and not retried unless force=True (or the cache key changes, e.g. after installing / upgrading Triton)."""
    device = torch.device(device)
    key, parts = cache_key(device, path)
    d = cache_dir()
    pkg, failed = os.path.join(d, key + '.pt2'), os.path.join(d, key + '.failed')
    with open(os.path.join(d, key + '.lock'), 'w') as lf:
        _lock(lf)
        if os.path.exists(pkg) and not force:
            return pkg, False
        if os.path.exists(failed) and not force:
            with open(failed) as f:
                last = f.read().strip().splitlines()[-1]
            raise RuntimeError('an earlier build failed for this setup (`dansur build --force` retries): ' + last)
        if not quiet:
            print(f'DANSur: compiling the network for this GPU ({torch.cuda.get_device_name(device)}, sm_{parts["sm"]}, '
                  f'torch {parts["torch"]}); about a minute, once per machine. Cached in {d}', file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        tmp = os.path.join(d, f'.{key}.{os.getpid()}.pt2')
        try:
            from torch._inductor import aoti_compile_and_package
            sd, n = _weights(path, device)
            net = StackedNet(sd, n, real_output=True).eval()
            batch = torch.export.Dim('batch', min=1, max=1 << 20)
            ep = torch.export.export(net, (torch.rand(64, 3, device=device),), dynamic_shapes={'x': {0: batch}})
            aoti_compile_and_package(ep, package_path=tmp)
            os.replace(tmp, pkg)  # atomic: other processes never see a partial package
        except Exception as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            with open(failed, 'w') as f:
                f.write(json.dumps(parts) + '\n' + traceback.format_exc())
            raise RuntimeError(f'{type(e).__name__}: {str(e).splitlines()[0][:200]}') from e
        if os.path.exists(failed):
            os.remove(failed)
        if not quiet:
            print(f'DANSur: compiled in {time.perf_counter() - t0:.0f} s', file=sys.stderr, flush=True)
        return pkg, True


def _aoti(path, device):
    from torch._inductor import aoti_load_package
    pkg, built = build(device, path)
    index = torch.device(device).index
    m = aoti_load_package(pkg, device_index=-1 if index is None else index)

    def net(x):
        # the compiled kernels assume the layout they were traced with: a contiguous float32 (batch, 3) input.
        # DANSur builds x as a transpose (non-contiguous), which they would misread.
        with torch.no_grad():
            return torch.view_as_complex(m(x.contiguous().float())).permute(1, 0, 2)
    return net, dict(package=pkg, built_now=built)


# ---------------------------------------------------------------------------------------------- entry point
def load_network(device='cpu', path=None, backend='auto'):
    """(net, info): net(x) maps (batch, 3) float32 to the (batch, n_modes, L) complex64 modes on `device`;
    info['backend'] is the backend actually used ('aoti', 'eager' or 'torchscript')."""
    path = path or DEFAULT_WEIGHTS
    if backend not in BACKENDS:
        raise ValueError(f'backend must be one of {BACKENDS}, not {backend!r}')
    device = torch.device(device)
    if backend == 'torchscript':
        return _load_torchscript(path, device), dict(backend='torchscript')
    want_aoti = backend == 'aoti' or (backend == 'auto' and device.type == 'cuda'
                                      and os.environ.get('DANSUR_AOTI', '1') != '0')
    if want_aoti:
        if device.type != 'cuda':
            raise ValueError("backend='aoti' needs a CUDA device")
        try:
            net, info = _aoti(path, device)
            return net, dict(backend='aoti', **info)
        except Exception as e:
            warnings.warn(f'DANSur: the compiled GPU backend is unavailable ({e}); using the eager backend instead '
                          '(about 1.3x slower on GPU, same results). `dansur info` shows why; DANSUR_AOTI=0 '
                          'silences this.', RuntimeWarning, stacklevel=3)
            return _eager(path, device), dict(backend='eager', reason=str(e))
    return _eager(path, device), dict(backend='eager')


# ---------------------------------------------------------------------------------------------- command line
def _cmd_info(args):
    print(f'torch {torch.__version__}, CUDA {torch.version.cuda}, Triton {_triton_version()}')
    print(f'cache directory: {cache_dir()}')
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            dev = torch.device('cuda', i)
            key, _ = cache_key(dev)
            d = cache_dir()
            state = ('compiled package cached' if os.path.exists(os.path.join(d, key + '.pt2')) else
                     'build failed earlier: ' + open(os.path.join(d, key + '.failed')).read().strip().splitlines()[-1][:150]
                     if os.path.exists(os.path.join(d, key + '.failed')) else 'not built yet (built on first use)')
            print(f'cuda:{i} {torch.cuda.get_device_name(i)}: backend "auto" -> '
                  f'{"eager (DANSUR_AOTI=0)" if os.environ.get("DANSUR_AOTI", "1") == "0" else "aoti"}; {state}')
    else:
        print('no CUDA device: backend "auto" -> eager (CPU)')
    pk = sorted(f for f in os.listdir(cache_dir()) if f.endswith('.pt2') and not f.startswith('.'))
    for f in pk:
        print(f'  {f}  ({os.path.getsize(os.path.join(cache_dir(), f)) / 1e6:.0f} MB)')


def _cmd_build(args):
    if not torch.cuda.is_available():
        sys.exit('dansur build: no CUDA device visible (run it on a GPU node / inside a GPU job)')
    pkg, built = build(args.device, force=args.force)
    print(('built ' if built else 'already cached: ') + pkg)


def _cmd_check(args):
    import numpy as np
    devs = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    rng = np.random.default_rng(0)
    for dev in devs:
        x = torch.as_tensor(np.stack([rng.uniform(1, 8, args.batch), *rng.uniform(-.8, .8, (2, args.batch))], -1),
                            dtype=torch.float32, device=dev)
        sync = torch.cuda.synchronize if dev == 'cuda' else (lambda: None)
        print(f'{dev}, batch {args.batch}:')
        rows, outs = [], {}
        for b in ['torchscript', 'eager'] + (['aoti'] if dev == 'cuda' else []):
            try:
                net, info = load_network(dev, backend=b)
                with torch.inference_mode():  # as DANSur runs it; timed first, outputs compared afterwards
                    for _ in range(10):  # TorchScript's executor re-optimises over its first calls
                        net(x)
                    ts = []
                    for _ in range(10):
                        sync(); t0 = time.perf_counter(); net(x); sync()
                        ts.append(time.perf_counter() - t0)
                    outs[b] = net(x).clone()
                rows.append((info['backend'], sorted(ts)[len(ts) // 2] / args.batch * 1e6, b))
            except Exception as e:
                rows.append((b, None, str(e)))
        ref = outs.get('torchscript')
        for name, t, b in rows:
            if t is None:
                print(f'  {name:12s} unavailable: {b}')
                continue
            err = ((outs[b] - ref).abs().amax(-1) / ref.abs().amax(-1)).max().item() if ref is not None else float('nan')
            print(f'  {name:12s} {t:8.2f} us per waveform (median)   max|dh|/max|h| vs torchscript {err:.1e}')


def _cmd_clear(args):
    d = cache_dir()
    n = 0
    for f in os.listdir(d):
        if f.startswith(('dansur-', '.dansur-')) or f == 'weights_hashes.json':
            os.remove(os.path.join(d, f)); n += 1
    print(f'removed {n} files from {d}')


def main(argv=None):
    p = argparse.ArgumentParser(prog='dansur', description='DANSur_HM fast backends: compiled GPU network and its cache.')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('info', help='backends available here, cache directory, cached packages').set_defaults(f=_cmd_info)
    b = sub.add_parser('build', help='compile the network for this GPU now')
    b.add_argument('--device', default='cuda'); b.add_argument('--force', action='store_true', help='rebuild / retry')
    b.set_defaults(f=_cmd_build)
    c = sub.add_parser('check', help='agreement and speed of every backend on this machine')
    c.add_argument('--batch', type=int, default=1000); c.set_defaults(f=_cmd_check)
    sub.add_parser('clear-cache', help='delete the cached packages').set_defaults(f=_cmd_clear)
    args = p.parse_args(argv)
    args.f(args)


if __name__ == '__main__':
    main()
