"""C3D10 block mesh and id-list text shared by the bench deck writers (5 tets per hex, alternating parity), and the app's CalculiX."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = os.path.join(ROOT, "app") if os.path.isdir(os.path.join(ROOT, "app")) else ROOT  # the app is in <root>/app or is <root> itself
APP_CCX = os.path.join(APP, ".pixi", "envs", "default", *(("Library", "bin", "ccx.exe") if os.name == "nt" else ("bin", "ccx")))


def fmt_set(ids):
    return "".join(", ".join(map(str, ids[i:i + 8])) + "\n" for i in range(0, len(ids), 8))


def build_block_mesh(nx, ny, nz, Lx, Ly, Lz, origin=(0.0, 0.0, 0.0), node_off=0, elem_off=0):
    gx, gy, gz = 2 * nx + 1, 2 * ny + 1, 2 * nz + 1
    ox, oy, oz = origin

    def nid(i, j, k):
        return node_off + (i * gy + j) * gz + k + 1

    dx, dy, dz = Lx / (gx - 1), Ly / (gy - 1), Lz / (gz - 1)
    nodes = []
    for i in range(gx):
        x = ox + dx * i
        for j in range(gy):
            y = oy + dy * j
            base = node_off + (i * gy + j) * gz + 1
            for k in range(gz):
                nodes.append(f"{base + k}, {x:.9g}, {y:.9g}, {oz + dz * k:.9g}\n")

    FACE_CORNERS = [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)]
    elems = []
    faces = {k: [] for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}
    eid = elem_off

    def emit_tet(a, b, c, d):
        nonlocal eid
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        wx, wy, wz = d[0] - a[0], d[1] - a[1], d[2] - a[2]
        det = ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)
        if det < 0:
            b, c = c, b
        eid += 1
        n0 = nid(*a); n1 = nid(*b); n2 = nid(*c); n3 = nid(*d)
        m01 = nid((a[0] + b[0]) >> 1, (a[1] + b[1]) >> 1, (a[2] + b[2]) >> 1)
        m12 = nid((b[0] + c[0]) >> 1, (b[1] + c[1]) >> 1, (b[2] + c[2]) >> 1)
        m20 = nid((c[0] + a[0]) >> 1, (c[1] + a[1]) >> 1, (c[2] + a[2]) >> 1)
        m03 = nid((a[0] + d[0]) >> 1, (a[1] + d[1]) >> 1, (a[2] + d[2]) >> 1)
        m13 = nid((b[0] + d[0]) >> 1, (b[1] + d[1]) >> 1, (b[2] + d[2]) >> 1)
        m23 = nid((c[0] + d[0]) >> 1, (c[1] + d[1]) >> 1, (c[2] + d[2]) >> 1)
        elems.append(f"{eid}, {n0}, {n1}, {n2}, {n3}, {m01}, {m12}, {m20}, {m03}, {m13}, {m23}\n")
        pts = (a, b, c, d)
        for fi, (c0, c1, c2) in enumerate(FACE_CORNERS):
            p0, p1, p2 = pts[c0], pts[c1], pts[c2]
            if p0[0] == 0 and p1[0] == 0 and p2[0] == 0:
                faces["xmin"].append((eid, fi + 1))
            elif p0[0] == gx - 1 and p1[0] == gx - 1 and p2[0] == gx - 1:
                faces["xmax"].append((eid, fi + 1))
            if p0[1] == 0 and p1[1] == 0 and p2[1] == 0:
                faces["ymin"].append((eid, fi + 1))
            elif p0[1] == gy - 1 and p1[1] == gy - 1 and p2[1] == gy - 1:
                faces["ymax"].append((eid, fi + 1))
            if p0[2] == 0 and p1[2] == 0 and p2[2] == 0:
                faces["zmin"].append((eid, fi + 1))
            elif p0[2] == gz - 1 and p1[2] == gz - 1 and p2[2] == gz - 1:
                faces["zmax"].append((eid, fi + 1))

    for ix in range(nx):
        x0, x1 = 2 * ix, 2 * ix + 2
        for iy in range(ny):
            y0, y1 = 2 * iy, 2 * iy + 2
            for iz in range(nz):
                z0, z1 = 2 * iz, 2 * iz + 2
                v0 = (x0, y0, z0); v1 = (x1, y0, z0); v2 = (x1, y1, z0); v3 = (x0, y1, z0)
                v4 = (x0, y0, z1); v5 = (x1, y0, z1); v6 = (x1, y1, z1); v7 = (x0, y1, z1)
                if (ix + iy + iz) & 1 == 0:
                    emit_tet(v0, v1, v2, v5)
                    emit_tet(v0, v2, v3, v7)
                    emit_tet(v0, v4, v5, v7)
                    emit_tet(v2, v5, v6, v7)
                    emit_tet(v0, v2, v5, v7)
                else:
                    emit_tet(v0, v1, v3, v4)
                    emit_tet(v1, v2, v3, v6)
                    emit_tet(v1, v4, v5, v6)
                    emit_tet(v3, v4, v6, v7)
                    emit_tet(v1, v3, v4, v6)

    n_nodes = gx * gy * gz
    n_elems = eid - elem_off
    return "".join(nodes), "".join(elems), nid, gx, gy, gz, faces, n_nodes, n_elems
