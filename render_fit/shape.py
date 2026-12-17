"""Star-shaped cells: periodic Catmull-Rom radius spline + SDF with implicit-function-theorem gradients.

Adapted from cell-tracking-autoregressive-inverse-rendering/cell_model_organelles.py (radius, find_theta,
sdf). Differences: radii are in pixels (softplus of raw knots), the SDF is positive inside, and find_theta
also returns the IFT gradient w.r.t. the query point (so gradients w.r.t. the cell location are exact).
Coordinates are (row, col) pixel coordinates throughout.
"""
import functools
import jax
import jax.numpy as jnp
import numpy as np

TWO_PI = 2 * jnp.pi


def knot_radii(raw):
    return jax.nn.softplus(raw)


def inv_softplus(r):
    return np.log(np.expm1(np.maximum(r, 1e-3)))


def _catmull_rom(theta, p):
    N = p.shape[0]
    u = (theta % TWO_PI) / TWO_PI * N
    i = jnp.floor(u).astype(jnp.int32)
    f = u - i
    p0, p1, p2, p3 = p[(i - 1) % N], p[i % N], p[(i + 1) % N], p[(i + 2) % N]
    f2 = f * f
    f3 = f2 * f
    return 0.5 * (2 * p1 + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * f3)


def radius(theta, raw):
    """r(theta) in pixels for raw knot params (N,)."""
    return _catmull_rom(theta, knot_radii(raw))


def sqdist(theta, x, raw):
    """Squared distance between point x (relative to cell centre) and the curve point at angle theta."""
    r = radius(theta, raw)
    return (x[0] - r * jnp.cos(theta)) ** 2 + (x[1] - r * jnp.sin(theta)) ** 2


_g1 = jax.grad(sqdist)                 # d/dtheta   (autodiff; used in the IFT backward pass)
_g2 = jax.grad(_g1)                    # d2/dtheta2


def _cr_derivs(theta, raw):
    """r, dr/dtheta, d2r/dtheta2 of the Catmull-Rom radius, in closed form."""
    p = knot_radii(raw)
    N = p.shape[0]
    u = (theta % TWO_PI) / TWO_PI * N
    i = jnp.floor(u).astype(jnp.int32)
    f = u - i
    p0, p1, p2, p3 = p[(i - 1) % N], p[i % N], p[(i + 1) % N], p[(i + 2) % N]
    a1 = -p0 + p2
    a2 = 2 * p0 - 5 * p1 + 4 * p2 - p3
    a3 = -p0 + 3 * p1 - 3 * p2 + p3
    s = N / TWO_PI
    r = 0.5 * (2 * p1 + a1 * f + a2 * f * f + a3 * f * f * f)
    dr = 0.5 * (a1 + 2 * a2 * f + 3 * a3 * f * f) * s
    ddr = 0.5 * (2 * a2 + 6 * a3 * f) * s * s
    return r, dr, ddr


def _newton_terms(theta, x, raw):
    """f, f', f'' of the squared distance, closed form (P = x.e_r, Q = x.e_theta)."""
    r, dr, ddr = _cr_derivs(theta, raw)
    c, s = jnp.cos(theta), jnp.sin(theta)
    P = x[0] * c + x[1] * s
    Q = -x[0] * s + x[1] * c
    f = x[0] ** 2 + x[1] ** 2 - 2 * r * P + r * r
    g1 = -2 * dr * P - 2 * r * Q + 2 * r * dr
    g2 = -2 * ddr * P - 4 * dr * Q + 2 * r * P + 2 * dr * dr + 2 * r * ddr
    return f, g1, g2


N_CAND = 5        # candidates around the polar angle theta0
N_NEWTON = 4


@jax.custom_vjp
def find_theta(x, raw):
    """Angle of the closest curve point to x: Newton from a few starts around the polar angle of x.
    Exact near the boundary (where the SDF value matters); far from it only the sign is used."""
    n = raw.shape[0]
    th0 = jnp.arctan2(x[1], x[0])
    th = th0 + (jnp.arange(N_CAND) - (N_CAND - 1) / 2) * (TWO_PI / (2 * n))
    lim = TWO_PI / (2 * n)
    for _ in range(N_NEWTON):
        _, g1, g2 = _newton_terms(th, x, raw)
        step = jnp.where(g2 > 1e-3, g1 / jnp.maximum(g2, 1e-3), 1e-3 * g1)
        th = th - jnp.clip(step, -lim, lim)
    f, _, _ = _newton_terms(th, x, raw)
    return th[jnp.argmin(f)] % TWO_PI


def _find_theta_fwd(x, raw):
    t = find_theta(x, raw)
    return t, (t, x, raw)


def _find_theta_bwd(res, g):
    # IFT on dF/dtheta(theta*, x, raw) = 0  =>  dtheta/dz = -(d2F/dtheta dz) / (d2F/dtheta2)
    t, x, raw = res
    h = _g2(t, x, raw)
    h = jnp.where(jnp.abs(h) < 1e-6, jnp.sign(h) * 1e-6 + 1e-12, h)
    dx = jax.grad(_g1, argnums=1)(t, x, raw)
    dr = jax.grad(_g1, argnums=2)(t, x, raw)
    return (-dx / h * g, -dr / h * g)


find_theta.defvjp(_find_theta_fwd, _find_theta_bwd)


def sdf_point(p, loc, raw):
    """Signed distance (positive inside) of pixel p to the cell; also returns the polar angle and the
    normalised radius rho = |p-loc| / r(theta0) used for the cell's local appearance frame."""
    x = p - loc
    th0 = jnp.arctan2(x[1], x[0])
    r0 = radius(th0, raw)
    d2c = x[0] ** 2 + x[1] ** 2
    inside = d2c < r0 * r0
    t = find_theta(x, raw)
    d = jnp.sqrt(sqdist(t, x, raw) + 1e-6)
    rho = jnp.sqrt(d2c + 1e-6) / r0
    return jnp.where(inside, d, -d), th0, rho


# (H, W, 2) grid of points -> (H, W) fields
sdf_grid = jax.vmap(jax.vmap(sdf_point, in_axes=(0, None, None)), in_axes=(0, None, None))


# ------------------------------------------------------------------ GT polygon -> knots

def _ray_poly_radii(poly, c, theta):
    """For each angle in theta: largest distance along the ray from c to an edge of poly (row, col).
    Vectorised over (angles x edges): the ray c + s d meets edge p + u e where s = (p x e)/(d x e),
    u = (p x d)/(d x e), valid for s > 0 and 0 <= u <= 1."""
    d = np.stack([np.cos(theta), np.sin(theta)], 1)[:, None]          # (T, 1, 2)
    p = (poly - c)[None]                                               # (1, K, 2)
    e = (np.roll(poly, -1, axis=0) - poly)[None]
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]  # noqa: E731
    den = cross(d, e)
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    s_ = cross(p, e) / den
    u = cross(p, d) / den
    valid = ok & (s_ > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)
    return np.where(valid, s_, 0.0).max(1)


@functools.lru_cache(maxsize=None)
def _cr_basis(n_knots, n_dense):
    """(n_dense, n_knots) matrix: Catmull-Rom radius at n_dense angles is linear in the knot values."""
    th = jnp.linspace(0, 2 * jnp.pi, n_dense, endpoint=False)
    return np.array(jax.vmap(lambda t: jax.jacobian(_catmull_rom, argnums=1)(t, jnp.ones(n_knots)))(th))


def polygon_to_params(poly_rc, n_knots=16, n_dense=256):
    """Fit loc + raw knots to a polygon given as (K, 2) (row, col). Returns (loc, raw)."""
    poly = np.asarray(poly_rc, float)
    # area centroid
    x, y = poly[:, 0], poly[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = cr.sum() / 2
    c = np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * A)
    th = np.linspace(0, 2 * np.pi, n_dense, endpoint=False)
    r = _ray_poly_radii(poly, c, th)
    k, *_ = np.linalg.lstsq(_cr_basis(n_knots, n_dense), r, rcond=None)
    return c.astype(np.float32), inv_softplus(k).astype(np.float32)


def contour(loc, raw, n=200):
    th = jnp.linspace(0, TWO_PI, n)
    r = jax.vmap(radius, in_axes=(0, None))(th, raw)
    return np.stack([loc[0] + r * jnp.cos(th), loc[1] + r * jnp.sin(th)], -1)


def amodal_polys(lab, min_area, n=120, contact=4):
    """Amodal starting outlines from a modal label map (Cellpose). For each label, fit an ellipse (least squares)
    to the part of its outline that does not touch another label: the cell's own visible membrane. The edge
    shared with an overlying neighbour is where the outline is truncated, so it is left out. Falls back to the
    plain outline when too little free outline is left. Returns polygons (row, col)."""
    import numpy as _np
    from matplotlib.path import Path
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import ConvexHull
    from skimage.measure import EllipseModel, find_contours
    yy, xx = _np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
    grid = _np.stack([yy.ravel(), xx.ravel()], 1)
    polys = []
    for i in _np.unique(lab)[1:]:
        m = lab == i
        if m.sum() < min_area:
            continue
        c = max(find_contours(_np.pad(m, 1).astype(float), 0.5), key=len) - 1
        other = (lab != 0) & ~m
        d = distance_transform_edt(~other) if other.any() else _np.full(lab.shape, 1e9)
        ci = _np.clip(_np.round(c).astype(int), 0, _np.array(lab.shape) - 1)
        free = c[d[ci[:, 0], ci[:, 1]] > contact]
        poly = c[ConvexHull(c).vertices]          # fallback: convex hull of the modal mask
        if len(free) > 0.4 * len(c):
            em = EllipseModel()
            if em.estimate(free):
                yc, xc, a, b, th = em.params
                eq = _np.sqrt(m.sum() / _np.pi)
                if 0.7 * eq < min(a, b) and max(a, b) < 2.0 * eq:
                    t = _np.linspace(0, 2 * _np.pi, n, endpoint=False)
                    ell = _np.stack([yc + a * _np.cos(t) * _np.cos(th) - b * _np.sin(t) * _np.sin(th),
                                      xc + a * _np.cos(t) * _np.sin(th) + b * _np.sin(t) * _np.cos(th)], 1)
                    E = Path(ell).contains_points(grid).reshape(lab.shape)
                    # accept only an ellipse that contains the visible (modal) cell and is not much larger
                    if (E & m).sum() >= 0.9 * m.sum() and E.sum() <= 1.6 * m.sum():
                        poly = ell
        polys.append(poly)
    return polys
