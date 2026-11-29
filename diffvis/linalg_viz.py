import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from scipy.linalg import expm, sqrtm, logm, funm

PALETTE_NAMES = ["Classic", "Neon", "Solar", "Ocean", "Mono"]

COLOR_PALETTES = {
    "Classic": {
        "primary": "#1f77b4",
        "secondary": "#ff7f0e",
        "accent": "#2ca02c",
        "ref": "#7f7f7f",
        "bg": "#ffffff",
        "grid": "#d3d3d3",
        "btn_bg": "#e6eef8",
        "btn_hover": "#cfe0f5",
        "text": "#111111",
    },
    "Neon": {
        "primary": "#00f5d4",
        "secondary": "#ff007f",
        "accent": "#fee440",
        "ref": "#9b5de5",
        "bg": "#0d1117",
        "grid": "#2b313c",
        "btn_bg": "#1f2937",
        "btn_hover": "#374151",
        "text": "#f9fafb",
    },
    "Solar": {
        "primary": "#d95f02",
        "secondary": "#1b9e77",
        "accent": "#e7298a",
        "ref": "#7570b3",
        "bg": "#fffaf0",
        "grid": "#e6dcc8",
        "btn_bg": "#f7ebd2",
        "btn_hover": "#eedcb8",
        "text": "#2b1d0e",
    },
    "Ocean": {
        "primary": "#0077b6",
        "secondary": "#00b4d8",
        "accent": "#ff9f1c",
        "ref": "#6c757d",
        "bg": "#f0f8ff",
        "grid": "#cde3f5",
        "btn_bg": "#d8ecfa",
        "btn_hover": "#bce0f7",
        "text": "#0b2545",
    },
    "Mono": {
        "primary": "#111111",
        "secondary": "#555555",
        "accent": "#888888",
        "ref": "#aaaaaa",
        "bg": "#fafafa",
        "grid": "#dcdcdc",
        "btn_bg": "#e5e5e5",
        "btn_hover": "#d0d0d0",
        "text": "#111111",
    },
}


def get_palette(color_mode="Classic"):
    if isinstance(color_mode, dict):
        return color_mode
    for name, pal in COLOR_PALETTES.items():
        if name.lower() == str(color_mode).lower():
            return pal
    return COLOR_PALETTES["Classic"]


def _resolve_palette_name(color_mode="Classic"):
    for name in PALETTE_NAMES:
        if name.lower() == str(color_mode).lower():
            return name
    return "Classic"


def _style_axes_2d(ax, pal, title="", xlim=None, ylim=None):
    ax.set_facecolor(pal["bg"])
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, color=pal["ref"], linewidth=0.9, alpha=0.8)
    ax.axvline(0, color=pal["ref"], linewidth=0.9, alpha=0.8)
    ax.grid(True, linestyle="--", color=pal["grid"], alpha=0.6)
    ax.set_title(title, color=pal["text"])
    ax.tick_params(colors=pal["text"])
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        leg = ax.legend(loc="best")
        for txt in leg.get_texts():
            txt.set_color(pal["text"])


def _style_axes_3d(ax, pal, title="", lim=2.0):
    ax.set_facecolor(pal["bg"])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("X", color=pal["text"])
    ax.set_ylabel("Y", color=pal["text"])
    ax.set_zlabel("Z", color=pal["text"])
    ax.set_title(title, color=pal["text"])
    ax.tick_params(colors=pal["text"])
    handles, labels = ax.get_legend_handles_labels()
    if labels:
        leg = ax.legend(loc="best")
        for txt in leg.get_texts():
            txt.set_color(pal["text"])


def _attach_controls(fig, state, draw_fn):
    """Attach both '2D -> 3D' / '3D -> 2D' and live color-palette cycle buttons."""
    dim_ax = fig.add_axes([0.52, 0.02, 0.21, 0.055])
    col_ax = fig.add_axes([0.75, 0.02, 0.23, 0.055])

    pal = get_palette(state["color_mode"])
    dim_btn = Button(
        dim_ax,
        "3D -> 2D" if state["dim"] == "3d" else "2D -> 3D",
        color=pal["btn_bg"],
        hovercolor=pal["btn_hover"],
    )
    col_btn = Button(
        col_ax,
        f"Color: {state['color_mode']}",
        color=pal["btn_bg"],
        hovercolor=pal["btn_hover"],
    )

    for b in (dim_btn, col_btn):
        b.label.set_color(pal["text"])
        b.label.set_fontsize(8.5)

    def _refresh_view():
        cur_pal = get_palette(state["color_mode"])
        fig.patch.set_facecolor(cur_pal["bg"])
        if state["plot_ax"] is not None:
            state["plot_ax"].remove()
        if state["dim"] == "3d":
            state["plot_ax"] = fig.add_subplot(111, projection="3d")
        else:
            state["plot_ax"] = fig.add_subplot(111)

        draw_fn(fig, state["plot_ax"], state["dim"], cur_pal)

        dim_btn.label.set_text("3D -> 2D" if state["dim"] == "3d" else "2D -> 3D")
        col_btn.label.set_text(f"Color: {state['color_mode']}")

        for b, b_ax in ((dim_btn, dim_ax), (col_btn, col_ax)):
            b.color = cur_pal["btn_bg"]
            b.hovercolor = cur_pal["btn_hover"]
            b_ax.set_facecolor(cur_pal["btn_bg"])
            b.label.set_color(cur_pal["text"])

        fig.canvas.draw_idle()

    def _on_dim_click(event):
        state["dim"] = "3d" if state["dim"] == "2d" else "2d"
        _refresh_view()

    def _on_col_click(event):
        idx = PALETTE_NAMES.index(state["color_mode"])
        state["color_mode"] = PALETTE_NAMES[(idx + 1) % len(PALETTE_NAMES)]
        _refresh_view()

    dim_btn.on_clicked(_on_dim_click)
    col_btn.on_clicked(_on_col_click)

    fig._diffvis_dim_btn = dim_btn
    fig._diffvis_col_btn = col_btn
    fig._diffvis_btn_axes = (dim_ax, col_ax)
    fig._diffvis_state = state
    return dim_btn, col_btn


def rotation_matrix_3d(axis="z", angle_rad=np.pi / 4):
    c, s = np.cos(angle_rad), np.sin(angle_rad)

    if isinstance(axis, str):
        ax = axis.lower()
        if ax == "x":
            return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        if ax == "y":
            return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        if ax == "z":
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        raise ValueError("axis must be 'x', 'y', 'z', or a 3-element vector.")

    u = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(u)
    if norm == 0:
        raise ValueError("Rotation axis vector cannot be the zero vector.")
    ux, uy, uz = u / norm

    K = np.array([
        [0.0, -uz, uy],
        [uz, 0.0, -ux],
        [-uy, ux, 0.0],
    ])
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def plot_vectors(
    vectors,
    origins=None,
    labels=None,
    dim="2d",
    color_mode="Classic",
    title="Vectors",
    toggle_button=True,
    show=True,
):
    init_pal_name = _resolve_palette_name(color_mode)
    raw_vecs = np.asarray(vectors, dtype=float)
    if raw_vecs.ndim == 1:
        raw_vecs = raw_vecs[None, :]
    n = raw_vecs.shape[0]
    raw_origins = np.zeros((n, 3)) if origins is None else np.broadcast_to(np.asarray(origins, dtype=float), (n, 3))

    def _draw(fig, ax, current_dim, pal):
        cycle = [pal["primary"], pal["secondary"], pal["accent"], pal["ref"]]
        ax.clear()
        if current_dim == "3d":
            vecs = raw_vecs if raw_vecs.shape[1] >= 3 else np.column_stack([raw_vecs, np.zeros(n)])
            vecs = vecs[:, :3]
            pts = raw_origins[:, :3]
            for i in range(n):
                lbl = labels[i] if labels and i < len(labels) else f"v{i+1}"
                ax.quiver(
                    pts[i, 0], pts[i, 1], pts[i, 2],
                    vecs[i, 0], vecs[i, 1], vecs[i, 2],
                    color=cycle[i % len(cycle)], linewidth=2,
                    label=f"{lbl} = ({vecs[i,0]:.2g}, {vecs[i,1]:.2g}, {vecs[i,2]:.2g})"
                )
            lim = max(1.5, np.max(np.abs(np.vstack([pts, pts + vecs]))) * 1.2)
            _style_axes_3d(ax, pal, title=title, lim=lim)
        else:
            vecs = raw_vecs[:, :2]
            pts = raw_origins[:, :2]
            for i in range(n):
                lbl = labels[i] if labels and i < len(labels) else f"v{i+1}"
                ax.quiver(
                    pts[i, 0], pts[i, 1], vecs[i, 0], vecs[i, 1],
                    angles="xy", scale_units="xy", scale=1,
                    color=cycle[i % len(cycle)],
                    label=f"{lbl} = ({vecs[i,0]:.2g}, {vecs[i,1]:.2g})"
                )
            all_x = np.concatenate([pts[:, 0], pts[:, 0] + vecs[:, 0], [0.0]])
            all_y = np.concatenate([pts[:, 1], pts[:, 1] + vecs[:, 1], [0.0]])
            pad = max(1.0, 0.2 * max(np.ptp(all_x), np.ptp(all_y)))
            _style_axes_2d(
                ax, pal, title=title,
                xlim=(all_x.min() - pad, all_x.max() + pad),
                ylim=(all_y.min() - pad, all_y.max() + pad),
            )

    init_dim = "3d" if str(dim).lower() == "3d" else "2d"
    pal0 = get_palette(init_pal_name)
    fig = plt.figure(figsize=(7.2, 6.8), facecolor=pal0["bg"])
    ax = fig.add_subplot(111, projection="3d") if init_dim == "3d" else fig.add_subplot(111)
    _draw(fig, ax, init_dim, pal0)

    if toggle_button:
        _attach_controls(fig, {"dim": init_dim, "color_mode": init_pal_name, "plot_ax": ax}, _draw)

    if show:
        plt.show()
    return fig, ax


def plot_eigen_2d(A, dim="2d", color_mode="Classic", title="Eigenvalues & Eigenvectors", toggle_button=True, show=True):
    init_pal_name = _resolve_palette_name(color_mode)
    A = np.asarray(A, dtype=float)
    if A.shape != (2, 2):
        raise ValueError("plot_eigen_2d currently expects a 2x2 matrix.")

    eigvals, eigvecs = np.linalg.eig(A)
    det_A = np.linalg.det(A)
    theta = np.linspace(0, 2 * np.pi, 300)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    ellipse = A @ circle

    def _draw(fig, ax, current_dim, pal):
        eig_colors = [pal["secondary"], pal["accent"]]
        ax.clear()
        if current_dim == "3d":
            z_zeros = np.zeros_like(theta)
            ax.plot(circle[0], circle[1], z_zeros, "--", color=pal["ref"], alpha=0.7, label="Unit circle (z=0)")
            ax.plot(ellipse[0], ellipse[1], z_zeros, color=pal["primary"], linewidth=2, label=f"A(circle), det={det_A:.2f}")
            for idx in range(2):
                lam = eigvals[idx]
                vec = eigvecs[:, idx]
                if np.abs(np.imag(lam)) < 1e-9 and np.all(np.abs(np.imag(vec)) < 1e-9):
                    v_real = np.real(vec)
                    v_real = v_real / max(np.linalg.norm(v_real), 1e-12)
                    lam_real = float(np.real(lam))
                    ax.quiver(0, 0, 0, v_real[0], v_real[1], lam_real, color=eig_colors[idx], linewidth=2, label=f"v{idx+1} (λ={lam_real:.2f})")
                else:
                    ax.plot([], [], [], " ", label=f"Complex λ{idx+1}={lam:.2f}")
            lim = max(2.0, np.max(np.abs(ellipse)) * 1.15, np.max(np.abs(np.real(eigvals))) * 1.2)
            _style_axes_3d(ax, pal, title=title, lim=lim)
        else:
            ax.plot(circle[0], circle[1], "--", color=pal["ref"], alpha=0.7, label="Unit circle")
            ax.plot(ellipse[0], ellipse[1], color=pal["primary"], linewidth=2, label=f"A(circle), det={det_A:.2f}")
            for idx in range(2):
                lam = eigvals[idx]
                vec = eigvecs[:, idx]
                if np.abs(np.imag(lam)) < 1e-9 and np.all(np.abs(np.imag(vec)) < 1e-9):
                    v_real = np.real(vec)
                    v_real = v_real / max(np.linalg.norm(v_real), 1e-12)
                    lam_real = float(np.real(lam))
                    ax.quiver(0, 0, v_real[0], v_real[1], angles="xy", scale_units="xy", scale=1, color=eig_colors[idx], label=f"eigvec {idx+1} (λ={lam_real:.2f})")
                    ax.plot([-3 * v_real[0], 3 * v_real[0]], [-3 * v_real[1], 3 * v_real[1]], ":", color=eig_colors[idx], alpha=0.6)
                else:
                    ax.plot([], [], " ", label=f"Complex λ{idx+1}={lam:.2f}")
            lim = max(2.0, np.max(np.abs(ellipse)) * 1.15)
            _style_axes_2d(ax, pal, title=title, xlim=(-lim, lim), ylim=(-lim, lim))

    init_dim = "3d" if str(dim).lower() == "3d" else "2d"
    pal0 = get_palette(init_pal_name)
    fig = plt.figure(figsize=(7.2, 6.8), facecolor=pal0["bg"])
    ax = fig.add_subplot(111, projection="3d") if init_dim == "3d" else fig.add_subplot(111)
    _draw(fig, ax, init_dim, pal0)

    if toggle_button:
        _attach_controls(fig, {"dim": init_dim, "color_mode": init_pal_name, "plot_ax": ax}, _draw)

    if show:
        plt.show()
    return fig, ax


def plot_rotation_3d(
    vector=[1.0, 0.5, 0.0],
    axis="z",
    angle_deg=60.0,
    dim="3d",
    color_mode="Classic",
    toggle_button=True,
    show=True,
):
    init_pal_name = _resolve_palette_name(color_mode)
    v = np.asarray(vector, dtype=float)
    if v.shape != (3,):
        raise ValueError("vector must have shape (3,).")

    R = rotation_matrix_3d(axis=axis, angle_rad=np.deg2rad(angle_deg))
    v_rot = R @ v

    if isinstance(axis, str):
        axis_map = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
        u = np.array(axis_map[axis.lower()], dtype=float)
    else:
        u = np.asarray(axis, dtype=float)
        u = u / np.linalg.norm(u)

    def _draw(fig, ax, current_dim, pal):
        ax.clear()
        if current_dim == "3d":
            ax.quiver(0, 0, 0, v[0], v[1], v[2], color=pal["primary"], label="Original v", linewidth=2)
            ax.quiver(0, 0, 0, v_rot[0], v_rot[1], v_rot[2], color=pal["secondary"], label=f"Rotated R({angle_deg}°)v", linewidth=2)
            t = np.linspace(-1.2, 1.2, 20)
            ax.plot(u[0] * t, u[1] * t, u[2] * t, linestyle="--", color=pal["accent"], alpha=0.8, label="Rotation axis")
            lim = max(1.2, np.max(np.abs(np.vstack([v, v_rot]))) * 1.25)
            _style_axes_3d(ax, pal, title=f"3D Rotation ({angle_deg}°)", lim=lim)
        else:
            ax.quiver(0, 0, v[0], v[1], angles="xy", scale_units="xy", scale=1, color=pal["primary"], label="Original v (XY)")
            ax.quiver(0, 0, v_rot[0], v_rot[1], angles="xy", scale_units="xy", scale=1, color=pal["secondary"], label=f"Rotated R({angle_deg}°)v (XY)")
            lim = max(1.5, np.max(np.abs(np.vstack([v[:2], v_rot[:2]]))) * 1.25)
            _style_axes_2d(ax, pal, title=f"Rotation XY View ({angle_deg}°)", xlim=(-lim, lim), ylim=(-lim, lim))

    init_dim = "3d" if str(dim).lower() == "3d" else "2d"
    pal0 = get_palette(init_pal_name)
    fig = plt.figure(figsize=(7.2, 6.8), facecolor=pal0["bg"])
    ax = fig.add_subplot(111, projection="3d") if init_dim == "3d" else fig.add_subplot(111)
    _draw(fig, ax, init_dim, pal0)

    if toggle_button:
        _attach_controls(fig, {"dim": init_dim, "color_mode": init_pal_name, "plot_ax": ax}, _draw)

    if show:
        plt.show()
    return fig, ax, R


def eval_matrix_function(A, func="exp"):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    if isinstance(func, str):
        key = func.lower()
        if key == "exp":
            return expm(A)
        if key == "sqrt":
            M, _ = sqrtm(A, disp=False)
            return M
        if key == "log":
            M, _ = logm(A, disp=False)
            return M
        if key == "sin":
            return funm(A, np.sin)
        if key == "cos":
            return funm(A, np.cos)
        raise ValueError("Unsupported matrix function name.")

    if callable(func):
        return funm(A, func)

    raise ValueError("func must be a string name or callable.")


def plot_matrix_function(
    A,
    func="exp",
    dim="2d",
    color_mode="Classic",
    title=None,
    toggle_button=True,
    show=True,
):
    init_pal_name = _resolve_palette_name(color_mode)
    A = np.asarray(A, dtype=float)
    if A.shape != (2, 2):
        raise ValueError("plot_matrix_function currently expects a 2x2 matrix.")

    F_A = eval_matrix_function(A, func=func)
    theta = np.linspace(0, 2 * np.pi, 300)
    circle = np.vstack([np.cos(theta), np.sin(theta)])
    ax_pts = A @ circle
    fx_pts = np.real(F_A @ circle)
    lbl_title = title or f"Matrix Function: f = {func}"

    def _draw(fig, ax, current_dim, pal):
        ax.clear()
        if current_dim == "3d":
            ax.plot(circle[0], circle[1], np.zeros_like(theta), "--", color=pal["ref"], alpha=0.7, label="Unit circle (z=0)")
            ax.plot(ax_pts[0], ax_pts[1], np.ones_like(theta) * 0.5, color=pal["secondary"], linewidth=1.8, label="A · x (z=0.5)")
            ax.plot(fx_pts[0], fx_pts[1], np.ones_like(theta) * 1.0, color=pal["primary"], linewidth=2.2, label=f"f(A) · x ({func}, z=1.0)")
            lim = max(2.0, np.max(np.abs(np.hstack([ax_pts, fx_pts]))) * 1.15)
            _style_axes_3d(ax, pal, title=lbl_title, lim=lim)
        else:
            ax.plot(circle[0], circle[1], "--", color=pal["ref"], alpha=0.7, label="Unit circle")
            ax.plot(ax_pts[0], ax_pts[1], color=pal["secondary"], linewidth=1.8, label="A · x")
            ax.plot(fx_pts[0], fx_pts[1], color=pal["primary"], linewidth=2.2, label=f"f(A) · x ({func})")
            lim = max(2.0, np.max(np.abs(np.hstack([ax_pts, fx_pts]))) * 1.15)
            _style_axes_2d(ax, pal, title=lbl_title, xlim=(-lim, lim), ylim=(-lim, lim))

    init_dim = "3d" if str(dim).lower() == "3d" else "2d"
    pal0 = get_palette(init_pal_name)
    fig = plt.figure(figsize=(7.2, 6.8), facecolor=pal0["bg"])
    ax = fig.add_subplot(111, projection="3d") if init_dim == "3d" else fig.add_subplot(111)
    _draw(fig, ax, init_dim, pal0)

    if toggle_button:
        _attach_controls(fig, {"dim": init_dim, "color_mode": init_pal_name, "plot_ax": ax}, _draw)

    if show:
        plt.show()
    return fig, ax, F_A

