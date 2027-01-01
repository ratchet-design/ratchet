"""Small numpy/scipy solvers for the second, independent calculation of each known answer. None of this is used by the
engine: a beam FE, a Rayleigh-Ritz plate, a radial FE (elastic and plastic), a 1D heat FE and a hyperelastic point solve.
Mechanical units are mm, N, MPa, t, s; the heat functions are SI."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, fsolve


def gauss(n, a=-1.0, b=1.0):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


# ---------------------------------------------------------------- beams
class Beam:
    """Straight beam, Hermite elements, dofs (w, slope) per node. GA adds shear flexibility (Timoshenko stiffness),
    tension is the axial force (tension positive), a number or f(x). left/right: fixed | pinned | free."""
    def __init__(self, L, n, EI, mass, GA=None, tension=0.0, left="fixed", right="free", spring=None):
        self.L, self.n, self.EI, self.m = L, n, EI, mass
        h = self.h = L / n
        N = 2 * (n + 1)
        self.K, self.M, self.Kg = np.zeros((N, N)), np.zeros((N, N)), np.zeros((N, N))
        phi = 12 * EI / (GA * h * h) if GA else 0.0
        ke = EI / (h ** 3 * (1 + phi)) * np.array([[12, 6 * h, -12, 6 * h], [6 * h, (4 + phi) * h * h, -6 * h, (2 - phi) * h * h],
                                                  [-12, -6 * h, 12, -6 * h], [6 * h, (2 - phi) * h * h, -6 * h, (4 + phi) * h * h]])
        me = mass * h / 420 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                                        [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
        self.ke = ke
        T = tension if callable(tension) else (lambda x: tension)
        gx, gw = gauss(4, 0.0, 1.0)
        for e in range(n):
            i = slice(2 * e, 2 * e + 4)
            self.K[i, i] += ke
            self.M[i, i] += me
            for s, w in zip(gx, gw):
                d = np.array([(-6 * s + 6 * s * s) / h, 1 - 4 * s + 3 * s * s, (6 * s - 6 * s * s) / h, -2 * s + 3 * s * s])
                self.Kg[i, i] += T((e + s) * h) * w * h * np.outer(d, d)
        fix = []
        for end, node in ((left, 0), (right, n)):
            if end in ("fixed", "pinned"): fix.append(2 * node)
            if end == "fixed": fix.append(2 * node + 1)
        self.free = np.array([i for i in range(N) if i not in fix])

    def _sub(self, A): return A[np.ix_(self.free, self.free)]

    def modes(self):
        """(omega rad/s, mass-normalised shapes on all dofs), ascending."""
        lam, V = eigh(self._sub(self.K + self.Kg), self._sub(self.M))
        S = np.zeros((self.K.shape[0], V.shape[1]))
        S[self.free] = V
        return np.sqrt(np.abs(lam)) * np.sign(lam), S

    def freqs(self, k=6): return self.modes()[0][:k] / (2 * np.pi)

    def node(self, x): return int(round(x / self.h))

    def point(self, x, force=1.0, moment=0.0):
        F = np.zeros(self.K.shape[0])
        F[2 * self.node(x)] += force
        F[2 * self.node(x) + 1] += moment
        return F

    def udl(self, w):
        F = np.zeros(self.K.shape[0])
        h = self.h
        for e in range(self.n): F[2 * e:2 * e + 4] += w * h * np.array([0.5, h / 12, 0.5, -h / 12])
        return F

    def static(self, F):
        u = np.zeros(self.K.shape[0])
        u[self.free] = np.linalg.solve(self._sub(self.K + self.Kg), F[self.free])
        return u

    def moment(self, u, x):
        """Bending moment at x (positive: sagging, i.e. EI times w'') from the element end forces; no load inside elements."""
        e = min(int(x / self.h), self.n - 1)
        f = self.ke @ u[2 * e:2 * e + 4]
        s = x / self.h - e
        return float(-f[1] * (1 - s) + f[3] * s)

    def buckling(self, compression=1.0):
        """Load factors for the axial compression (number or f(x)) on top of this beam's own tension."""
        b = Beam(self.L, self.n, self.EI, self.m, tension=compression)
        mu = eigh(self._sub(b.Kg), self._sub(self.K + self.Kg), eigvals_only=True)
        return np.sort(1 / mu[mu > 1e-12])

    def curvature(self, u, x):
        e = min(int(x / self.h), self.n - 1)
        s, h = x / self.h - e, self.h
        d = np.array([(-6 + 12 * s) / h ** 2, (-4 + 6 * s) / h, (6 - 12 * s) / h ** 2, (-2 + 6 * s) / h])
        return d @ u[2 * e:2 * e + 4]

    def frf(self, f_hz, F, zeta):
        """Complex displacement for the harmonic force F at f_hz, constant modal damping ratio."""
        om, S = self.modes()
        W = 2 * np.pi * f_hz
        q = (S.T @ F) / (om ** 2 - W ** 2 + 2j * zeta * om * W)
        return S @ q

    def base_load(self):
        """Inertia load per unit base acceleration (all supports move together)."""
        r = np.zeros(self.K.shape[0])
        r[0::2] = 1.0
        return -self.M @ r


def steady(f, F, z, k, m):
    """Peak displacement of a mass on a spring under F sin(2 pi f t), once the start has died out (Runge-Kutta)."""
    wn = np.sqrt(k / m)
    W = 2 * np.pi * f
    dt = 2 * np.pi / W / 400
    y = np.zeros(2)
    rhs = lambda t, y: np.array([y[1], (F * np.sin(W * t) - 2 * z * np.sqrt(k * m) * y[1] - k * y[0]) / m])
    peak, t, T = 0.0, 0.0, 2 * np.pi / W
    end = 12 / (z * wn) + 3 * T
    while t < end:
        a = rhs(t, y); b = rhs(t + dt / 2, y + dt / 2 * a); c = rhs(t + dt / 2, y + dt / 2 * b); d = rhs(t + dt, y + dt * c)
        y = y + dt / 6 * (a + 2 * b + 2 * c + d); t += dt
        if t > end - 2 * T: peak = max(peak, abs(y[0]))
    return peak


def psd_log(points, f):
    """Log-log interpolation of [(Hz, value), ...]; zero outside the first and last frequency."""
    p = np.array(points, float)
    f = np.asarray(f, float)
    v = np.exp(np.interp(np.log(np.maximum(f, 1e-30)), np.log(p[:, 0]), np.log(p[:, 1])))
    return np.where((f >= p[0, 0]) & (f <= p[-1, 0]), v, 0.0)


def log_grid(f1, f2, n=40000): return np.exp(np.linspace(np.log(f1), np.log(f2), n))


# ---------------------------------------------------------------- thin plates, Rayleigh-Ritz
def plate_ritz(a, b, D11, D22, D12, D66, mass, edges="SSSS", n=12, Nx=0.0, Ny=0.0):
    """Kirchhoff plate [0,a]x[0,b]. edges = x0, x1, y0, y1 each F (free), S or C. Returns (K, M, Kg, evaluate, load):
    Kg is the geometric stiffness of the membrane forces Nx, Ny (tension positive), evaluate(c, x, y) the deflection,
    load(p) the load vector of a uniform pressure."""
    P = np.polynomial.Polynomial
    kind = {"F": 0, "S": 1, "C": 2}

    def basis(e0, e1):
        w = P([1])
        w *= P([1, 1]) ** kind[e0]   # (1+xi)^k at the start edge
        w *= P([1, -1]) ** kind[e1]  # (1-xi)^k at the end edge
        return [w * np.polynomial.Legendre.basis(i).convert(kind=P) for i in range(n)]

    bx, by = basis(edges[0], edges[1]), basis(edges[2], edges[3])
    g, gw = gauss(2 * n + 6)

    def mats(bs, L):
        v = np.array([p(g) for p in bs])
        d1 = np.array([p.deriv()(g) for p in bs]) * (2 / L)
        d2 = np.array([p.deriv(2)(g) for p in bs]) * (4 / L ** 2)
        W = gw * L / 2
        A = lambda P_, Q_: (P_ * W) @ Q_.T
        return A(v, v), A(d1, d1), A(d2, d2), A(d2, v), (v * W).sum(1)

    X00, X11, X22, X20, Xi = mats(bx, a)
    Y00, Y11, Y22, Y20, Yi = mats(by, b)
    k = np.kron
    K = D11 * k(X22, Y00) + D22 * k(X00, Y22) + D12 * (k(X20, Y20.T) + k(X20.T, Y20)) + 4 * D66 * k(X11, Y11)
    M = mass * k(X00, Y00)
    Kg = Nx * k(X11, Y00) + Ny * k(X00, Y11)

    def evaluate(c, x, y):
        vx = np.array([p(2 * x / a - 1) for p in bx])
        vy = np.array([p(2 * y / b - 1) for p in by])
        return float(np.kron(vx, vy) @ c)

    return K, M, Kg, evaluate, (lambda p: p * k(Xi, Yi))


def sym_modes(K, M):
    """Eigenvalues of K v = lam M v, tolerant of a free body (rigid modes come out near zero)."""
    d = 1 / np.sqrt(np.diag(M))
    lam, V = eigh(K * np.outer(d, d), M * np.outer(d, d))
    return lam, V * d[:, None]


# ---------------------------------------------------------------- axisymmetric and spherical, radial
def _shape3(s):
    return np.array([s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2]), np.array([s - 0.5, -2 * s, s + 0.5])


def radial(a, b, E, nu, kind="plane_strain", p_in=0.0, rho_w2=0.0, alpha=0.0, dT=None, n=120):
    """u(r) of a thick cylinder (plane_strain | plane_stress disc) or sphere. Returns f(r) -> (u, sigma_r, sigma_theta)."""
    if kind == "sphere":
        c = E / ((1 + nu) * (1 - 2 * nu))
        D = c * np.array([[1 - nu, nu, nu], [nu, 1 - nu, nu], [nu, nu, 1 - nu]])
        th, m = E * alpha / (1 - 2 * nu), 2
    else:
        m = 1
        if kind == "plane_strain":
            D = E / ((1 + nu) * (1 - 2 * nu)) * np.array([[1 - nu, nu], [nu, 1 - nu]])
            th = E * alpha / (1 - 2 * nu)
        else:
            D = E / (1 - nu * nu) * np.array([[1, nu], [nu, 1]])
            th = E * alpha / (1 - nu)
    T = dT or (lambda r: 0.0)
    nodes = np.linspace(a, b, 2 * n + 1)
    K, F = np.zeros((len(nodes),) * 2), np.zeros(len(nodes))
    g, gw = gauss(3)

    def Bm(e, s):
        x = nodes[2 * e:2 * e + 3]
        N, dN = _shape3(s)
        r, J = N @ x, dN @ x
        rows = [dN / J] + [N / r] * m
        return np.array(rows), N, r, J

    for e in range(n):
        i = slice(2 * e, 2 * e + 3)
        for s, w in zip(g, gw):
            B, N, r, J = Bm(e, s)
            dV = w * J * r ** m
            K[i, i] += B.T @ D @ B * dV
            F[i] += B.T @ np.full(1 + m, th * T(r)) * dV + N * rho_w2 * r * dV
    F[0] += p_in * a ** m
    u = np.linalg.solve(K, F)

    def at(r):
        e = min(int((r - a) / (b - a) * n), n - 1)
        x = nodes[2 * e:2 * e + 3]
        s = (r - x[1]) / (x[2] - x[1])
        B, N, rr, J = Bm(e, s)
        sig = D @ (B @ u[2 * e:2 * e + 3]) - th * T(r)
        return float(N @ u[2 * e:2 * e + 3]), float(sig[0]), float(sig[1])

    return at


def radial_plastic(a, b, E, nu, sy, history, n=60, steps=40):
    """Plane-strain thick cylinder, J2 perfect plasticity, inner pressure following `history` (MPa values).
    Returns one (u(b), sigma_theta(a), sigma_theta(b)) per history point."""
    G, Kb = E / (2 * (1 + nu)), E / (3 * (1 - 2 * nu))
    nodes = np.linspace(a, b, 2 * n + 1)  # quadratic elements, two Gauss points: no volumetric locking
    gs = [-1 / np.sqrt(3), 1 / np.sqrt(3)]
    ep = np.zeros((n, 2, 3))  # plastic strain r, theta, z per Gauss point
    u, out, p = np.zeros(2 * n + 1), [], 0.0
    one = np.ones(3)
    Idev = np.eye(3) - np.outer(one, one) / 3

    def update(u_):
        K, R = np.zeros((2 * n + 1, 2 * n + 1)), np.zeros(2 * n + 1)
        epn, sig = ep.copy(), np.zeros((n, 2, 3))
        for e in range(n):
            x = nodes[2 * e:2 * e + 3]
            i = slice(2 * e, 2 * e + 3)
            for q, s in enumerate(gs):
                N, dN = _shape3(s)
                r, J = N @ x, dN @ x
                B = np.array([dN / J, N / r, [0, 0, 0]])
                eps = B @ u_[i]
                tr = eps.sum()
                dev = eps - tr / 3 - ep[e, q]
                str_ = 2 * G * dev
                q_ = np.sqrt(1.5 * str_ @ str_)
                D = Kb * np.outer(one, one) + 2 * G * Idev
                if q_ > sy:
                    nv = str_ / np.linalg.norm(str_)
                    dg = (np.linalg.norm(str_) - np.sqrt(2 / 3) * sy) / (2 * G)
                    epn[e, q] = ep[e, q] + dg * nv
                    beta = np.sqrt(2 / 3) * sy / np.linalg.norm(str_)
                    str_ = str_ * beta
                    D = Kb * np.outer(one, one) + 2 * G * beta * (Idev - np.outer(nv, nv))
                sig[e, q] = str_ + Kb * tr
                dV = J * r
                K[i, i] += B.T @ D @ B * dV
                R[i] += B.T @ sig[e, q] * dV
        return K, R, epn, sig

    for target in history:
        for pk in np.linspace(p, target, steps + 1)[1:]:
            F = np.zeros(2 * n + 1)
            F[0] = pk * a
            for _ in range(60):
                K, R, epn, sig = update(u)
                res = F - R
                if np.linalg.norm(res) < 1e-8 * max(1.0, abs(pk * a)): break
                u = u + np.linalg.solve(K, res)
            ep[:] = epn
        p = target
        ends = lambda e, s: float(((sig[e, 0, 1] + sig[e, 1, 1]) / 2) + (sig[e, 1, 1] - sig[e, 0, 1]) / 2 * np.sqrt(3) * s)
        out.append((float(u[-1]), ends(0, -1), ends(n - 1, 1)))
    return out


def bar_stress_history(sigmas, E, sy, H, sub=400):
    """Stress-controlled uniaxial bar with linear kinematic hardening: the strain at each stress of `sigmas`."""
    ep, back, out = 0.0, 0.0, []
    s0 = 0.0
    for s1 in sigmas:
        for s in np.linspace(s0, s1, sub + 1)[1:]:
            f = abs(s - back) - sy
            if f > 0:
                d = f / H * np.sign(s - back)
                ep += d
                back += H * d
        s0 = s1
        out.append(s1 / E + ep)
    return out


class FibreBeam:
    """Rectangle b x h of fibres with linear kinematic hardening; moment control."""
    def __init__(self, b, h, E, sy, H=0.0, n=400):
        self.y = -h / 2 + h * (np.arange(n) + 0.5) / n
        self.dA = b * h / n
        self.E, self.sy, self.H = E, sy, H
        self.ep, self.back = np.zeros(n), np.zeros(n)

    def _trial(self, k):
        st = self.E * (k * self.y - self.ep)
        rel = st - self.back
        dg = np.maximum(np.abs(rel) - self.sy, 0) / (self.E + self.H)
        sg = np.sign(rel)
        return st - self.E * dg * sg, self.ep + dg * sg, self.back + self.H * dg * sg

    def moment(self, k): return float(np.sum(self._trial(k)[0] * self.y) * self.dA)

    def to_moment(self, M, k_max=1.0):
        k = brentq(lambda k_: self.moment(k_) - M, -k_max, k_max, xtol=1e-14)
        _, self.ep, self.back = self._trial(k)
        return k


# ---------------------------------------------------------------- 1D heat
class Heat1D:
    """Linear elements on [x0, x1] (m), kind slab (per m2) | cylinder (per radian and m). Ends: ("T", value or f(t)),
    ("h", h, Tinf) or ("q", 0). SI: k W/mK, rho kg/m3, c J/kgK, h W/m2K."""
    def __init__(self, x0, x1, n, k, rho, c, left, right, kind="slab"):
        self.x = np.linspace(x0, x1, n + 1)
        self.K, self.M = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1))
        self.F = np.zeros(n + 1)
        h = (x1 - x0) / n
        for e in range(n):
            r = (self.x[e] + self.x[e + 1]) / 2 if kind == "cylinder" else 1.0
            i = slice(e, e + 2)
            self.K[i, i] += k * r / h * np.array([[1, -1], [-1, 1]])
            self.M[i, i] += rho * c * r * h / 6 * np.array([[2, 1], [1, 2]])
        self.fix = {}
        for bc, j in ((left, 0), (right, n)):
            r = self.x[j] if kind == "cylinder" else 1.0
            if bc[0] == "h":
                self.K[j, j] += bc[1] * r
                self.F[j] += bc[1] * r * bc[2]
            elif bc[0] == "T": self.fix[j] = bc[1] if callable(bc[1]) else (lambda t, v=bc[1]: v)

    def add_surface(self, h_per_volume, Tinf):
        """Fin side convection: h P / A (W/m3K) along the whole length."""
        n = len(self.x) - 1
        h = self.x[1] - self.x[0]
        for e in range(n):
            self.K[e:e + 2, e:e + 2] += h_per_volume * h / 6 * np.array([[2, 1], [1, 2]])
            self.F[e:e + 2] += h_per_volume * Tinf * h / 2

    def _solve(self, A, b, t):
        T = np.zeros(len(self.x))
        fixed = list(self.fix)
        for j in fixed: T[j] = self.fix[j](t)
        free = [i for i in range(len(self.x)) if i not in self.fix]
        T[free] = np.linalg.solve(A[np.ix_(free, free)], b[free] - A[np.ix_(free, fixed)] @ T[fixed])
        return T

    def steady(self): return self._solve(self.K, self.F, 0.0)

    def transient(self, T0, t_end, steps):
        T = np.full(len(self.x), float(T0))
        dt = t_end / steps
        A = self.M / dt + 0.5 * self.K
        B = self.M / dt - 0.5 * self.K
        for s in range(steps):
            T = self._solve(A, B @ T + self.F, (s + 1) * dt)
        return T

    def at(self, T, x): return float(np.interp(x, self.x, T))


def wall_series(Bi, Fo, x=0.0, terms=60):
    """Plane wall with convection both sides (half thickness 1): theta/theta_i at x (0 = mid plane)."""
    s = 0.0
    for n in range(terms):
        lam = brentq(lambda v: v * np.sin(v) - Bi * np.cos(v), n * np.pi + 1e-12, n * np.pi + np.pi / 2 - 1e-12)
        C = 4 * np.sin(lam) / (2 * lam + np.sin(2 * lam))
        s += C * np.exp(-lam * lam * Fo) * np.cos(lam * x)
    return float(s)


# ---------------------------------------------------------------- rubber at one material point
def rubber_energy(model, p, l):
    """Deviatoric strain energy (MPa) of principal isochoric stretches l."""
    I1 = float(np.sum(l ** 2))
    I2 = float(np.sum(l ** -2))
    if model == "neo_hooke": return p["C10"] * (I1 - 3)
    if model == "mooney_rivlin": return p["C10"] * (I1 - 3) + p["C01"] * (I2 - 3)
    if model == "yeoh": return p["C10"] * (I1 - 3) + p["C20"] * (I1 - 3) ** 2 + p["C30"] * (I1 - 3) ** 3
    if model == "ogden": return float(sum(2 * m / a ** 2 * (np.sum(l ** a) - 3) for m, a in zip(p["mu"], p["alpha"])))
    raise ValueError(model)


def rubber_point(model, p, mode, lam, bulk):
    """Compressible point: nominal stress in direction 1 at stretch lam. mode uniaxial | biaxial | planar."""
    def W(l):
        J = float(np.prod(l))
        return rubber_energy(model, p, l * J ** (-1 / 3)) + 0.5 * bulk * (J - 1) ** 2

    def d(l, i, h=1e-6):
        a, b = l.copy(), l.copy()
        a[i] += h
        b[i] -= h
        return (W(a) - W(b)) / (2 * h)

    if mode == "uniaxial":
        lt = fsolve(lambda v: [d(np.array([lam, v[0], v[0]]), 1)], [lam ** -0.5], xtol=1e-12)[0]
        l = np.array([lam, lt, lt])
    elif mode == "biaxial":
        lt = fsolve(lambda v: [d(np.array([lam, lam, v[0]]), 2)], [lam ** -2], xtol=1e-12)[0]
        l = np.array([lam, lam, lt])
    else:
        lt = fsolve(lambda v: [d(np.array([lam, v[0], 1.0]), 1)], [1 / lam], xtol=1e-12)[0]
        l = np.array([lam, lt, 1.0])
    return float(d(l, 0))


def rubber_case(model, p, mode, bulk, load):
    """formula() and independent() of a 10 mm cube at the nominal stress `load`: the compressible point, and the energy slope of
    an incompressible one."""
    def formula():
        lam = brentq(lambda x: rubber_point(model, p, mode, x, bulk) - load, 1.05, 3.5, xtol=1e-10)
        return {"ux": 10 * (lam - 1)}
    def independent():
        def l(x): return np.array([x, x ** -0.5, x ** -0.5] if mode == "uniaxial" else [x, x, x ** -2] if mode == "biaxial" else [x, 1.0, 1 / x])
        def stress(x):
            d = (rubber_energy(model, p, l(x + 1e-6)) - rubber_energy(model, p, l(x - 1e-6))) / 2e-6
            return d / 2 if mode == "biaxial" else d
        return {"ux": 10 * (brentq(lambda x: stress(x) - load, 1.05, 3.5, xtol=1e-10) - 1)}
    return formula, independent
