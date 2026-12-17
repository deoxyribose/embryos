"""Layered forward model for overlapping cells in brightfield images.

Every shape (cell or fragment) is a semi-transparent layer:
  interior: reflectance c(x) = sigmoid(c0 + grid_c(u,v) + radial profile(rho))  (in [0, 1]);  opacity alpha(x) = sigmoid(a0 + grid_a(u,v))
  membrane: a band exp(-((sdf - off)/w)^2) of dark value in [0, 0.5] with opacity beta, centred within +-2 px of
            the contour (off = 2 tanh(mem_o)), drawn over halo + interior.
  halo:     a bright band (value in [0.5, 1]) constrained to lie inside the cell, directly adjacent to the membrane:
            centre = off + w + w_halo + gap, gap in [0, 2] px, w_halo in [0.5, 4] px.
Layers are alpha-composited back-to-front (order given by `perm`) over a smooth background, then blurred
with a Gaussian PSF.  (u, v) = rho * (cos theta, sin theta) is the cell's own normalised polar frame.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

from shape import sdf_grid, inv_softplus, polygon_to_params, _cr_derivs

G = 8            # appearance grid resolution per cell
G_EXT = 1.25     # grid covers (u, v) in [-G_EXT, G_EXT]
N_RAD = 4        # radial profile coefficients
BG = 16          # background grid resolution
TAU = 0.7        # edge softness (px)

SHAPE_KEYS = ("loc", "raw")


def init_params(polys_rc, img, region, n_knots=16, s_max=None):
    """Initial parameters from GT polygons (row, col, crop coordinates). If s_max is given, pad to s_max
    shapes with invisible dummies (far away, zero opacity) so every image has the same parameter shapes."""
    locs, raws = zip(*[polygon_to_params(p, n_knots) for p in polys_rc])
    n_real = len(polys_rc)
    S = s_max or n_real
    locs = list(locs) + [np.array([-1000.0, -1000.0], np.float32)] * (S - n_real)
    raws = list(raws) + [inv_softplus(np.full(n_knots, 5.0)).astype(np.float32)] * (S - n_real)
    mean_in = float(img[region].mean())
    dead = np.arange(S) >= n_real
    p = dict(
        loc=jnp.asarray(np.stack(locs)), raw=jnp.asarray(np.stack(raws)),
        c0=jnp.full((S,), float(np.log(mean_in / (1 - mean_in)))), gc=jnp.zeros((S, G, G)), rad_c=jnp.zeros((S, N_RAD)),
        a0=jnp.zeros((S,)), ga=jnp.zeros((S, G, G)),
        mem_c=jnp.zeros((S,)), mem_b=jnp.full((S,), 0.0),
        mem_w=jnp.full((S,), float(inv_softplus(2.0))), mem_o=jnp.zeros((S,)),
        halo_c=jnp.zeros((S,)), halo_b=jnp.full((S,), -2.0),
        halo_w=jnp.zeros((S,)), halo_o=jnp.zeros((S,)),
        bg=jnp.full((BG, BG), float(img[~region].mean()) if (~region).any() else mean_in),
        psf=jnp.asarray(float(inv_softplus(1.0))),
    )
    p["a0"] = jnp.where(dead, -30.0, p["a0"])
    p["mem_b"] = jnp.where(dead, -30.0, p["mem_b"])
    p["halo_b"] = jnp.where(dead, -30.0, p["halo_b"])
    return p


def _grid_sample(grid, u, v):
    s = (G - 1) / (2 * G_EXT)
    return map_coordinates(grid, [(u + G_EXT) * s, (v + G_EXT) * s], order=1, mode="nearest")


def shape_layer(p, pts):
    """Premultiplied colour and alpha of one shape. p: per-shape params (no leading S axis)."""
    s, th, rho = sdf_grid(pts, p["loc"], p["raw"])
    rho_c = jnp.clip(rho, 0.0, G_EXT)
    u, v = rho_c * jnp.cos(th), rho_c * jnp.sin(th)
    radial = sum(p["rad_c"][k] * rho_c ** (k + 1) for k in range(N_RAD))
    c = jax.nn.sigmoid(p["c0"] + _grid_sample(p["gc"], u, v) + radial)
    a = jax.nn.sigmoid(p["a0"] + _grid_sample(p["ga"], u, v))
    a_int = jax.nn.sigmoid(s / TAU) * a
    w = jax.nn.softplus(p["mem_w"]) + 0.5
    off = 2.0 * jnp.tanh(p["mem_o"])
    hw = 0.5 + 3.5 * jax.nn.sigmoid(p["halo_w"])
    h_ctr = off + w + hw + 2.0 * jax.nn.sigmoid(p["halo_o"])       # inside (sdf > 0), adjacent to membrane
    a_halo = jnp.exp(-(((s - h_ctr) / hw) ** 2)) * jax.nn.sigmoid(p["halo_b"])
    col = a_halo * (0.5 + 0.5 * jax.nn.sigmoid(p["halo_c"])) + (1 - a_halo) * a_int * c
    a_int = a_halo + (1 - a_halo) * a_int                     # interior incl. halo
    a_mem = jnp.exp(-(((s - off) / w) ** 2)) * jax.nn.sigmoid(p["mem_b"])
    col = a_mem * 0.5 * jax.nn.sigmoid(p["mem_c"]) + (1 - a_mem) * col
    A = a_mem + (1 - a_mem) * a_int
    return col, A, s


def _gauss_blur(img, sigma, half=5):
    x = jnp.arange(-half, half + 1, dtype=img.dtype)
    k = jnp.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    pad = jnp.pad(img, half, mode="edge")
    tmp = jax.vmap(lambda r: jnp.convolve(r, k, mode="valid"))(pad)
    return jax.vmap(lambda c: jnp.convolve(c, k, mode="valid"), in_axes=1, out_axes=1)(tmp)


PER_SHAPE = ("loc", "raw", "c0", "gc", "rad_c", "a0", "ga", "mem_c", "mem_b", "mem_w", "mem_o",
             "halo_c", "halo_b", "halo_w", "halo_o")


def render(params, perm, pts):
    """perm[0] is the bottom layer, perm[-1] the top. pts: (H, W, 2) pixel coordinates."""
    H, W = pts.shape[:2]
    bg = jax.image.resize(params["bg"], (H, W), "linear")
    # all per-shape layers in parallel (order-independent); only the blend is sequential
    col, A, _ = _all_layers(params, pts)

    def body(out, i):
        return col[i] + (1 - A[i]) * out, None

    out, _ = jax.lax.scan(body, bg, perm)
    return _gauss_blur(out, jax.nn.softplus(params["psf"]) + 0.3)


def _all_layers(params, pts):
    per = {k: params[k] for k in PER_SHAPE}
    return jax.vmap(shape_layer, in_axes=(0, None))(per, pts)


def layers(params, pts):
    """Per-shape (alpha, sdf) maps, for visualisation."""
    _, A, s = _all_layers(params, pts)
    return A, s


N_CONVEX = 64


def concavity(raw):
    """Mean squared negative part of the scale-free curvature numerator of the polar curve r(theta):
    kappa * |c'|^3 / r^2 = 1 + 2 (r'/r)^2 - r''/r, which is < 0 exactly where the outline is concave."""
    th = jnp.arange(N_CONVEX) * (2 * jnp.pi / N_CONVEX)
    r, dr, ddr = jax.vmap(lambda t: _cr_derivs(t, raw))(th)
    c = 1 + 2 * (dr / r) ** 2 - ddr / r
    return jnp.mean(jax.nn.relu(-c) ** 2)


def regulariser(params, init, w_pull=1e-5, w_hf=1e-5, w_grid=1e-3, w_convex=1e-2):
    """Shape prior: a weak pull toward the GT init, plus a penalty on high-frequency wiggles of the radius
    function only (Fourier modes k >= 3, weight (k/3)^4), and a convexity prior (blastomeres are convex). Size (k=0), offset (k=1) and elongation (k=2) are
    free, so the prior does not favour round cells. Appearance prior: smoothness of the grids and background."""
    r = jax.nn.softplus(params["raw"])
    R = jnp.fft.rfft(r, axis=-1) / r.shape[-1]
    k = jnp.arange(R.shape[-1])
    hf = jnp.sum(jnp.where(k >= 3, (k / 3.0) ** 4, 0.0) * jnp.abs(R) ** 2, -1)
    r0 = jax.nn.softplus(init["raw"])
    pull = jnp.mean((r - r0) ** 2) + jnp.mean((params["loc"] - init["loc"]) ** 2)
    tv = lambda g: jnp.mean(jnp.diff(g, axis=-1) ** 2) + jnp.mean(jnp.diff(g, axis=-2) ** 2)
    grid = tv(params["gc"]) + tv(params["ga"]) + 0.1 * jnp.mean(params["gc"] ** 2) + tv(params["bg"])
    conc = jnp.mean(jax.vmap(concavity)(params["raw"]))
    return w_pull * pull + w_hf * jnp.mean(hf) + w_grid * grid + w_convex * conc
