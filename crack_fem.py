"""
Image-based Mode-I crack FEM helper for MSE 406 Report 10.

Uses the same scikit-fem plane-stress workflow as Report 3, adapted to a
single-phase solid containing a crack/notch coded as bright pixels in a PNG.

Boundary conditions and loading default to the legacy OOF2 nanoHUB procedure:
  - microstructure domain: width = height = 5  (OOF2 Create_From_ImageFile)
  - top boundary:    uy = +0.05
  - bottom boundary: uy = -0.05
  - bottom-left:     ux = 0
  - plane stress + force balance

Expected call pattern from the notebook::

    from crack_fem import solve_crack_image, plot_sigma_yy, plot_tip_profiles

    result = solve_crack_image(
        image_path="narrow_crack.png",
        E=200e9,
        nu=0.30,
        mesh_scale=1,                 # student-editable refinement factor
        loading={"uy_top": 0.05, "uy_bottom": -0.05},
    )
    plot_sigma_yy(result)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from skfem import Basis, ElementTriP1, ElementVector, MeshTri, asm, condense, solve
from skfem.models.elasticity import linear_elasticity


PathLike = Union[str, Path]
ArrayLike = np.ndarray

# Legacy OOF2 nanoHUB Report 10 geometry / BC values.
OOF2_DOMAIN_WIDTH = 5.0
OOF2_DOMAIN_HEIGHT = 5.0
OOF2_UY_TOP = 0.05
OOF2_UY_BOTTOM = -0.05


@dataclass
class CrackFEMResult:
    """Container returned by :func:`solve_crack_image`."""

    image_path: Path
    E: float
    nu: float
    mesh_scale: float
    nx: int
    ny: int
    domain_width: float
    domain_height: float
    uy_top: float
    uy_bottom: float
    strain_yy: float
    lambda_: float
    mu: float
    mesh: Any
    basis: Any
    u: ArrayLike
    solid_elements: ArrayLike
    void_elements: ArrayLike
    tip_xy: Tuple[float, float]
    tip_pixel: Tuple[float, float]
    coordinates: ArrayLike          # nodal coordinates, shape (2, n_nodes)
    triangles: ArrayLike            # triangle connectivity, shape (3, n_elements)
    displacement: ArrayLike         # nodal (ux, uy), shape (2, n_nodes)
    sigma_xx: ArrayLike             # element stresses
    sigma_yy: ArrayLike
    sigma_xy: ArrayLike
    max_sigma_yy: float
    max_sigma_yy_xy: Tuple[float, float]
    tip_r: ArrayLike                # distance ahead of tip
    tip_sigma_yy: ArrayLike         # sigma_yy sampled ahead of tip
    nominal_sigma_yy: float         # far-field estimate from top-edge reaction
    solid_fraction: float
    void_factor: float

    def as_dict(self) -> Dict[str, Any]:
        """Lightweight summary useful for tables / printing."""
        return {
            "image_path": str(self.image_path),
            "nx": self.nx,
            "ny": self.ny,
            "mesh_scale": self.mesh_scale,
            "domain_width": self.domain_width,
            "domain_height": self.domain_height,
            "uy_top": self.uy_top,
            "uy_bottom": self.uy_bottom,
            "strain_yy": self.strain_yy,
            "max_sigma_yy": self.max_sigma_yy,
            "max_sigma_yy_xy": self.max_sigma_yy_xy,
            "tip_xy": self.tip_xy,
            "nominal_sigma_yy": self.nominal_sigma_yy,
            "solid_fraction": self.solid_fraction,
            "void_factor": self.void_factor,
        }


def plane_stress_lame(E: float, nu: float) -> Tuple[float, float]:
    """Return plane-stress Lame-like constants used by scikit-fem elasticity."""
    lam = E * nu / (1.0 - nu**2)
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def load_crack_mask(
    image_path: PathLike,
    threshold: float = 128.0,
) -> Tuple[ArrayLike, ArrayLike]:
    """
    Load a crack image and return (rgb_or_gray_array, void_mask).

    Convention used by the supplied Report 10 images:
    - bright / white pixels = crack or notch void
    - dark / black pixels = solid continuum
    """
    path = Path(image_path)
    img = np.array(Image.open(path).convert("RGB"))
    gray = img.astype(float).mean(axis=2)
    void_mask = gray >= threshold
    if not np.any(void_mask):
        raise ValueError(f"No crack/void pixels found in {path.name}.")
    if np.all(void_mask):
        raise ValueError(f"All pixels marked as void in {path.name}.")
    return img, void_mask


def _resolve_loading(
    loading: Optional[Mapping[str, float]],
    domain_height: float,
) -> Tuple[float, float]:
    """
    Return (uy_top, uy_bottom).

    Defaults match the legacy OOF2 procedure. Accepted keys:
    - uy_top and optional uy_bottom
    - strain_yy  -> symmetric opening uy = ±strain_yy * height / 2
    """
    if loading is None:
        return OOF2_UY_TOP, OOF2_UY_BOTTOM

    if "uy_top" in loading:
        uy_top = float(loading["uy_top"])
        uy_bottom = float(loading.get("uy_bottom", -uy_top))
        return uy_top, uy_bottom

    if "strain_yy" in loading:
        strain_yy = float(loading["strain_yy"])
        half_opening = 0.5 * strain_yy * domain_height
        return half_opening, -half_opening

    raise KeyError(
        "loading must contain 'uy_top' or 'strain_yy' "
        f"(received keys: {list(loading)})"
    )


def _classify_elements(
    mesh: MeshTri,
    void_pixels: ArrayLike,
    domain_width: float,
    domain_height: float,
) -> Tuple[ArrayLike, ArrayLike]:
    """Map element centroids onto the image pixel grid."""
    height, width = void_pixels.shape
    centroids = mesh.p[:, mesh.t].mean(axis=1)
    px = np.clip(
        np.rint((centroids[0] / domain_width) * (width - 1)).astype(int),
        0,
        width - 1,
    )
    # Image row 0 is the top edge; FEM y=0 is the bottom edge.
    py = np.clip(
        np.rint((1.0 - centroids[1] / domain_height) * (height - 1)).astype(int),
        0,
        height - 1,
    )
    void_elements = void_pixels[py, px]
    solid_elements = ~void_elements
    if not np.any(solid_elements):
        raise RuntimeError("Mesh classification produced no solid elements.")
    return solid_elements, void_elements


def _find_tip(
    mesh: MeshTri,
    void_elements: ArrayLike,
    domain_width: float,
    domain_height: float,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """
    Estimate the crack/notch tip as the right-most void-element centroid.

    Returns continuum (x, y) in domain coordinates and a normalized
    image-space counterpart (col_frac, row_frac).
    """
    centroids = mesh.p[:, mesh.t].mean(axis=1)
    void_idx = np.flatnonzero(void_elements)
    tip_local = void_idx[np.argmax(centroids[0, void_idx])]
    tip_x = float(centroids[0, tip_local])
    tip_y = float(centroids[1, tip_local])
    tip_pixel = (tip_x / domain_width, 1.0 - tip_y / domain_height)
    return (tip_x, tip_y), tip_pixel


def _element_strains_stresses(
    mesh: MeshTri,
    basis: Basis,
    u: ArrayLike,
    lam: ArrayLike,
    mu: ArrayLike,
) -> Tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike]:
    """Constant-strain stresses for P1 triangles (Report 3 post-processing)."""
    dof_x = basis.nodal_dofs[0]
    dof_y = basis.nodal_dofs[1]
    ux = u[dof_x]
    uy = u[dof_y]

    tri = mesh.t
    x0, x1, x2 = mesh.p[0, tri[0]], mesh.p[0, tri[1]], mesh.p[0, tri[2]]
    y0, y1, y2 = mesh.p[1, tri[0]], mesh.p[1, tri[1]], mesh.p[1, tri[2]]
    det_j = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

    ux0, ux1, ux2 = ux[tri[0]], ux[tri[1]], ux[tri[2]]
    uy0, uy1, uy2 = uy[tri[0]], uy[tri[1]], uy[tri[2]]

    du_dx = (ux0 * (y1 - y2) + ux1 * (y2 - y0) + ux2 * (y0 - y1)) / det_j
    du_dy = (ux0 * (x2 - x1) + ux1 * (x0 - x2) + ux2 * (x1 - x0)) / det_j
    dv_dx = (uy0 * (y1 - y2) + uy1 * (y2 - y0) + uy2 * (y0 - y1)) / det_j
    dv_dy = (uy0 * (x2 - x1) + uy1 * (x0 - x2) + uy2 * (x1 - x0)) / det_j

    eps_xx = du_dx
    eps_yy = dv_dy
    eps_xy = 0.5 * (du_dy + dv_dx)

    sigma_xx = lam * (eps_xx + eps_yy) + 2.0 * mu * eps_xx
    sigma_yy = lam * (eps_xx + eps_yy) + 2.0 * mu * eps_yy
    sigma_xy = 2.0 * mu * eps_xy
    displacement = np.vstack([ux, uy])
    return displacement, sigma_xx, sigma_yy, sigma_xy


def _tip_line_profile(
    mesh: MeshTri,
    solid_elements: ArrayLike,
    sigma_yy: ArrayLike,
    tip_xy: Tuple[float, float],
    y_tol: Optional[float] = None,
) -> Tuple[ArrayLike, ArrayLike]:
    """
    Sample sigma_yy on solid elements lying on the horizontal ray ahead of the tip.
    """
    centroids = mesh.p[:, mesh.t].mean(axis=1)
    tip_x, tip_y = tip_xy
    if y_tol is None:
        ey = np.abs(mesh.p[1, mesh.t] - centroids[1]).max(axis=0)
        y_tol = float(np.median(ey[solid_elements])) * 1.25

    ahead = (
        solid_elements
        & (centroids[0] >= tip_x)
        & (np.abs(centroids[1] - tip_y) <= y_tol)
    )
    if not np.any(ahead):
        solid_idx = np.flatnonzero(solid_elements & (centroids[0] >= tip_x))
        if solid_idx.size == 0:
            return np.array([]), np.array([])
        row_y = centroids[1, solid_idx][np.argmin(np.abs(centroids[1, solid_idx] - tip_y))]
        ahead = solid_elements & (centroids[0] >= tip_x) & np.isclose(centroids[1], row_y)

    x = centroids[0, ahead]
    syy = sigma_yy[ahead]
    order = np.argsort(x)
    r = x[order] - tip_x
    return r, syy[order]


def solve_crack_image(
    image_path: PathLike,
    E: float = 200e9,
    nu: float = 0.30,
    mesh_scale: float = 1.0,
    loading: Optional[Mapping[str, float]] = None,
    void_factor: float = 1.0e-8,
    crack_threshold: float = 128.0,
    base_resolution: int = 125,
    domain_width: float = OOF2_DOMAIN_WIDTH,
    domain_height: float = OOF2_DOMAIN_HEIGHT,
) -> CrackFEMResult:
    """
    Solve plane-stress Mode-I tension for a crack/notch image.

    Parameters
    ----------
    image_path:
        Path to a PNG where bright pixels mark the crack/notch void.
    E, nu:
        Isotropic elastic properties of the solid. Defaults match the OOF2
        isotropic constants (E=200 GPa, nu=0.30).
    mesh_scale:
        Multiplier on the base mesh resolution.
    loading:
        Dict with ``uy_top`` / ``uy_bottom`` (OOF2 style) or ``strain_yy``.
        Default is the OOF2 opening: uy_top=+0.05, uy_bottom=-0.05 on the
        height-5 domain (far-field strain ≈ 0.02).
    void_factor:
        Soft-void stiffness ratio for crack/notch elements. Keeps the global
        matrix nonsingular on fine meshes while approximating a free surface.
        Use a very small value (default 1e-8).
    crack_threshold:
        Grayscale cutoff separating void from solid.
    base_resolution:
        Fixed internal mesh density: number of cells along the image width at
        ``mesh_scale=1``. Students normally leave this at the default (125)
        and only change ``mesh_scale``.
    domain_width, domain_height:
        Continuum domain size. Defaults are the OOF2 microstructure size
        (width=5, height=5).

    Returns
    -------
    CrackFEMResult
    """
    path = Path(image_path)
    img, void_pixels = load_crack_mask(path, threshold=crack_threshold)
    height, width = void_pixels.shape

    domain_width = float(domain_width)
    domain_height = float(domain_height)
    if domain_width <= 0.0 or domain_height <= 0.0:
        raise ValueError("domain_width and domain_height must be positive.")

    nx = max(4, int(round(base_resolution * mesh_scale)))
    ny = max(4, int(round(base_resolution * mesh_scale * height / width)))

    uy_top, uy_bottom = _resolve_loading(loading, domain_height=domain_height)
    strain_yy = (uy_top - uy_bottom) / domain_height

    mesh = MeshTri.init_tensor(
        np.linspace(0.0, domain_width, nx + 1),
        np.linspace(0.0, domain_height, ny + 1),
    )
    element = ElementVector(ElementTriP1())
    basis = Basis(mesh, element)

    solid_elements, void_elements = _classify_elements(
        mesh, void_pixels, domain_width=domain_width, domain_height=domain_height
    )
    tip_xy, tip_pixel = _find_tip(
        mesh, void_elements, domain_width=domain_width, domain_height=domain_height
    )

    lam_solid, mu_solid = plane_stress_lame(E, nu)
    lam_void, mu_void = plane_stress_lame(E * void_factor, nu)

    # Soft-void fill (Report 3-style heterogeneous assembly). This stays
    # well-conditioned on fine meshes; a true hole / solid-only assembly can
    # become singular once the crack topology creates unsupported DOFs.
    solid_ids = np.flatnonzero(solid_elements)
    void_ids = np.flatnonzero(void_elements)
    K = asm(linear_elasticity(lam_solid, mu_solid), basis.with_elements(solid_ids))
    if void_ids.size:
        K = K + asm(
            linear_elasticity(lam_void, mu_void),
            basis.with_elements(void_ids),
        )
    f = np.zeros(basis.N)

    # Mode-I opening: prescribe uy on the top and bottom edges; pin ux at the
    # bottom-left corner (OOF2 "bottom left" condition).
    bottom = basis.get_dofs(lambda x: np.isclose(x[1], 0.0)).nodal
    top = basis.get_dofs(lambda x: np.isclose(x[1], domain_height)).nodal
    bottom_left = basis.get_dofs(
        lambda x: np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0)
    ).nodal

    D = np.unique(np.concatenate([bottom["u^2"], top["u^2"], bottom_left["u^1"]]))
    x_D = np.zeros(basis.N)
    x_D[bottom["u^2"]] = uy_bottom
    x_D[top["u^2"]] = uy_top
    x_D[bottom_left["u^1"]] = 0.0

    u = solve(*condense(K, f, D=D, x=x_D))
    if not np.all(np.isfinite(u)):
        raise RuntimeError(
            f"FEM solve produced non-finite displacements for {path.name} "
            f"(nx={nx}, ny={ny}). Try a slightly smaller mesh_scale or "
            "increase void_factor."
        )

    lam_elements = np.where(solid_elements, lam_solid, lam_void)
    mu_elements = np.where(solid_elements, mu_solid, mu_void)
    displacement, sigma_xx, sigma_yy, sigma_xy = _element_strains_stresses(
        mesh, basis, u, lam_elements, mu_elements
    )
    # Report stresses only in the solid continuum.
    sigma_xx = np.where(solid_elements, sigma_xx, np.nan)
    sigma_yy = np.where(solid_elements, sigma_yy, np.nan)
    sigma_xy = np.where(solid_elements, sigma_xy, np.nan)

    solid_sigma_yy = np.where(solid_elements, sigma_yy, -np.inf)
    max_idx = int(np.argmax(solid_sigma_yy))
    centroids = mesh.p[:, mesh.t].mean(axis=1)
    max_sigma_yy = float(sigma_yy[max_idx])
    max_sigma_yy_xy = (float(centroids[0, max_idx]), float(centroids[1, max_idx]))

    tip_r, tip_sigma_yy = _tip_line_profile(mesh, solid_elements, sigma_yy, tip_xy)

    reaction = K @ u - f
    top_force = float(reaction[top["u^2"]].sum())
    nominal_sigma_yy = top_force / domain_width

    return CrackFEMResult(
        image_path=path,
        E=E,
        nu=nu,
        mesh_scale=float(mesh_scale),
        nx=nx,
        ny=ny,
        domain_width=domain_width,
        domain_height=domain_height,
        uy_top=uy_top,
        uy_bottom=uy_bottom,
        strain_yy=strain_yy,
        lambda_=lam_solid,
        mu=mu_solid,
        mesh=mesh,
        basis=basis,
        u=u,
        solid_elements=solid_elements,
        void_elements=void_elements,
        tip_xy=tip_xy,
        tip_pixel=tip_pixel,
        coordinates=mesh.p.copy(),
        triangles=mesh.t.copy(),
        displacement=displacement,
        sigma_xx=sigma_xx,
        sigma_yy=sigma_yy,
        sigma_xy=sigma_xy,
        max_sigma_yy=max_sigma_yy,
        max_sigma_yy_xy=max_sigma_yy_xy,
        tip_r=tip_r,
        tip_sigma_yy=tip_sigma_yy,
        nominal_sigma_yy=nominal_sigma_yy,
        solid_fraction=float(solid_elements.mean()),
        void_factor=void_factor,
    )


def plot_sigma_yy(
    result: CrackFEMResult,
    ax: Optional[plt.Axes] = None,
    show: bool = True,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> plt.Axes:
    """Plot the element σyy field for a solved crack image."""
    created_fig = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)

    field = np.array(result.sigma_yy, dtype=float)

    pcm = ax.tripcolor(
        result.coordinates[0],
        result.coordinates[1],
        result.triangles.T,
        facecolors=field,
        shading="flat",
        cmap="hot",
        vmin=vmin,
        vmax=vmax,
    )
    ax.plot(result.tip_xy[0], result.tip_xy[1], "c+", markersize=10, mew=1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(rf"$\sigma_{{yy}}$ — {result.image_path.name}")
    plt.colorbar(pcm, ax=ax, label=r"$\sigma_{yy}$ (Pa)")

    if created_fig and show:
        plt.show()
    return ax


def print_result_summary(result: CrackFEMResult, label: Optional[str] = None) -> None:
    """Print the main quantities students need for the Report 10 table/figures."""
    name = label or result.image_path.name
    print(f"{name}")
    print(f"  mesh_scale = {result.mesh_scale:g}")
    print(f"  nx x ny    = {result.nx} x {result.ny}")
    print(f"  max σyy    = {result.max_sigma_yy:.6e} Pa")
    print(f"  tip (x,y)  = ({result.tip_xy[0]:.4f}, {result.tip_xy[1]:.4f})")
    print(f"  tip-profile points = {len(result.tip_r)}")


def structured_stress_grids(
    result: CrackFEMResult,
) -> Tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike]:
    """
    Return full structured grids of position and σyy for student plotting.

    The FEM mesh is built from an ``nx`` by ``ny`` tensor grid. Triangle
    stresses are averaged into that cell grid so students get ordinary 2D
    NumPy arrays. For the square Report 10 images, ``nx == ny`` so the arrays
    have shape ``(nx, nx)``.

    Returns
    -------
    X, Y, sigma_yy, tip_xy
        ``X``, ``Y``, and ``sigma_yy`` each have shape ``(nx, ny)``.
        ``tip_xy`` is a length-2 array ``[x_tip, y_tip]``.
        Void/soft-void cells are ``NaN`` in ``sigma_yy``.
    """
    nx = int(result.nx)
    ny = int(result.ny)
    Lx = float(result.domain_width)
    Ly = float(result.domain_height)

    x_centers = (np.arange(nx, dtype=float) + 0.5) * Lx / nx
    y_centers = (np.arange(ny, dtype=float) + 0.5) * Ly / ny
    X, Y = np.meshgrid(x_centers, y_centers, indexing="ij")

    centroids = result.mesh.p[:, result.mesh.t].mean(axis=1)
    ix = np.clip(np.floor(centroids[0] / Lx * nx).astype(int), 0, nx - 1)
    iy = np.clip(np.floor(centroids[1] / Ly * ny).astype(int), 0, ny - 1)

    syy = np.asarray(result.sigma_yy, dtype=float)
    valid = np.isfinite(syy)
    accum = np.zeros((nx, ny), dtype=float)
    counts = np.zeros((nx, ny), dtype=float)
    np.add.at(accum, (ix[valid], iy[valid]), syy[valid])
    np.add.at(counts, (ix[valid], iy[valid]), 1.0)

    sigma_yy = np.full((nx, ny), np.nan, dtype=float)
    nonzero = counts > 0
    sigma_yy[nonzero] = accum[nonzero] / counts[nonzero]
    tip_xy = np.asarray(result.tip_xy, dtype=float)
    return X, Y, sigma_yy, tip_xy


def plot_tip_profile(
    result: CrackFEMResult,
    ax: Optional[plt.Axes] = None,
    label: Optional[str] = None,
    show: bool = True,
) -> plt.Axes:
    """Plot σyy versus distance ahead of the identified tip."""
    created_fig = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)

    ax.plot(
        result.tip_r,
        result.tip_sigma_yy,
        label=label or result.image_path.stem,
    )
    ax.set_xlabel("Distance ahead of tip, r")
    ax.set_ylabel(r"$\sigma_{yy}$ (Pa)")
    ax.set_title("Stress ahead of the crack/notch tip")
    ax.grid(True, alpha=0.25)
    ax.legend()

    if created_fig and show:
        plt.show()
    return ax


def plot_tip_profiles(
    profiles: Mapping[str, Tuple[ArrayLike, ArrayLike]],
    show: bool = True,
) -> plt.Axes:
    """
    Overlay tip-line stress profiles.

    profiles:
        dict such as ``{"narrow": (r_n, syy_n), "blunt": (r_b, syy_b)}``
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    for label, (r, syy) in profiles.items():
        ax.plot(r, syy, label=label)
    ax.set_xlabel("Distance ahead of crack/notch tip, r")
    ax.set_ylabel(r"$\sigma_{yy}$ (Pa)")
    ax.set_title("Stress ahead of the crack/notch tip")
    ax.grid(True, alpha=0.25)
    ax.legend()
    if show:
        plt.show()
    return ax


def mesh_sensitivity_study(
    image_path: PathLike,
    mesh_levels: Mapping[str, float],
    E: float = 200e9,
    nu: float = 0.30,
    loading: Optional[Mapping[str, float]] = None,
    base_resolution: int = 125,
    void_factor: float = 1.0e-8,
) -> Dict[str, CrackFEMResult]:
    """
    Optional helper: run ``solve_crack_image`` at several ``mesh_scale`` values.

    For homework, prefer changing a single ``mesh_scale`` and re-running one cell
    so each resolution is intentional and easy to record.
    """
    results: Dict[str, CrackFEMResult] = {}
    for name, scale in mesh_levels.items():
        results[name] = solve_crack_image(
            image_path=image_path,
            E=E,
            nu=nu,
            mesh_scale=scale,
            loading=loading,
            base_resolution=base_resolution,
            void_factor=void_factor,
        )
    return results


def summarize_mesh_sensitivity(
    results: Mapping[str, CrackFEMResult],
) -> ArrayLike:
    """
    Build a small table:
    [label, nx, max_sigma_yy, pct_change_from_previous]
    """
    rows = []
    prev = None
    for name, res in results.items():
        if prev is None or prev == 0.0:
            change = np.nan
        else:
            change = 100.0 * (res.max_sigma_yy - prev) / prev
        rows.append((name, res.nx, res.max_sigma_yy, change))
        prev = res.max_sigma_yy
    return np.array(rows, dtype=object)


if __name__ == "__main__":
    demo = solve_crack_image(
        "narrow_crack.png",
        E=200e9,
        nu=0.30,
        mesh_scale=1,
        loading={"uy_top": OOF2_UY_TOP, "uy_bottom": OOF2_UY_BOTTOM},
    )
    print(demo.as_dict())
    print("tip profile points:", len(demo.tip_r))
