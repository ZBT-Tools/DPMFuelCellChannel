import numpy as np
from scipy.optimize import newton
from channel import Channel


def f1_equation(h: float, rpore: float, Vd: float) -> float:
    """
    Stage‑1 volume–height equation for a droplet in a cylindrical pore.

    Solve for h in:
        h^3 + 3·rpore^2·h = 6·Vd/π

    Parameters
    ----------
    h : float
        Trial droplet height (m).
    rpore : float
        Pore radius (m).
    Vd : float
        Droplet volume (m³).

    Returns
    -------
    float
        Residual of the volume–height equation.
    """
    return h**3 + 3 * rpore**2 * h - 6 * Vd / np.pi


def f1_jacobian(h: float, rpore: float) -> float:
    """
    Derivative w.r.t. h of the Stage‑1 volume–height equation.

    d/dh [h^3 + 3·rpore^2·h] = 3·h^2 + 3·rpore^2

    Parameters
    ----------
    h : float
        Droplet height (m).
    rpore : float
        Pore radius (m).

    Returns
    -------
    float
        dF/dh at given h.
    """
    return 3 * h**2 + 3 * rpore**2


def calc_radius(Vd: float, h: float) -> float:
    """
    Compute the radius of curvature R for a spherical cap given volume and height.

    Rearranged from
        Vd = π·h/6·(3·R^2 + h^2)

    Parameters
    ----------
    Vd : float
        Droplet volume (m³).
    h : float
        Droplet height (m).

    Returns
    -------
    float
        Radius of curvature (m).
    """
    return (((3 * Vd) / (np.pi * h**2)) + h) / 3


def cross_section_area(R: float, theta_1c: float) -> float:
    """
    Compute the cross-sectional area of a spherical cap.

    Parameters
    ----------
    R : float
        Radius of curvature of the cap (m).
    theta_1c : float
        Subtended angle of the cap (rad).

    Returns
    -------
    float
        Cross-sectional area A_c = (R^2 / 2) * (theta_1c - sin(theta_1c)).
    """
    return (R**2 / 2) * (theta_1c - np.sin(theta_1c))


def calc_surface_area(R: float, h: float) -> float:
    """
    Compute the surface area of a droplet.

    Parameters
    ----------
    R : float
        Radius of curvature of the cap (m).
    h : float
        Height of the cap (m).

    Returns
    -------
    float
        Surface area A_s = 2 * π * R * h.
    """
    return 2 * np.pi * R * h


# TODO rename to better name
def calc_cross_section_area_90(R: float, theta_app: float) -> float:
    """
    Compute the cross-sectional area of a droplet for the
     apparent angle θ_app ≥ 90°.

    This is the full circle area minus the segment for the complement angle.

    Parameters
    ----------
    R : float
        Radius of curvature of the droplet.
    theta_app : float
        Apparent contact angle (rad), ≥ π/2.

    Returns
    -------
    float
        Adjusted cross-sectional area: π*R^2 - (R^2/2) * (2*(π - θ_app) - sin(2*(π - θ_app))).
    """
    # Area of full circle minus the opposing cap segment
    segment_angle = np.pi - theta_app
    segment_area = (R**2 / 2) * (2 * segment_angle - np.sin(2 * segment_angle))
    return np.pi * R**2 - segment_area

def update_emerging_droplets(
    volume: np.ndarray, # F[:, 0]
    radius_pore: np.ndarray, # F1[:, 8]
    height: np.ndarray, # F1[:, 9]
    apparent_contact_angle : np.ndarray, # F1[:, 24]
    area_cross_section: np.ndarray, # F1[:, 14]
    area_surface: np.ndarray, # F1[:, 13]
    radius_droplet: np.ndarray, # F1[:, 6]
    state: np.ndarray, # F[:, 5]
    channel_height: float,
    ycoord: np.ndarray,
    medial_axis: np.ndarray,
    length_droplet: np.ndarray,
    area_GDL: np.ndarray,
    length_adhesion_contact_line: np.ndarray,
    area_solid_liquid_coverage: np.ndarray,
    F1: np.ndarray,
    D1: np.ndarray,
    H: float,
    theta_GDL: float,
    tol: float = 1e-9,
    maxiter: int = 50,
) -> None:
    


    def solve_height(rp: float, Vd: float, h0: float) -> float:
        # Wrap the newton solver for a single droplet
        # TODO check for vectorization
        return newton(
            func=lambda h: f1_equation(h, rp, Vd),
            x0=h0,
            fprime=lambda h: f1_jacobian(h, rp),
            tol=tol,
            maxiter=maxiter,
        )

    # Vectorized (per‐element) Newton solve
    height_droplets = np.array(
        [solve_height(rp, Vd, h0) for rp, Vd, h0 in zip(radius_pore, volume, height)]
    )

    # Write back converged heights and compute radii
    conctact_radius_droplets = calc_radius(volume, height_droplets)
    # the emerging droplets have different shapes,
    # if the contact radius is smaller than height, then we have small caps
    # otherwise we have tall caps
    idx_flat_caps = np.where(height_droplets - conctact_radius_droplets < 0)[0] # a90
    idx_tall_caps = np.where(height_droplets - conctact_radius_droplets > 0)[0] # b90

    # update properties for tall caps (height of emerging droplets is bigger than the contact radius)
    apparent_contact_angle[idx_tall_caps] = np.real(np.arcsin(radius_pore[idx_tall_caps] / conctact_radius_droplets[idx_tall_caps]))
    area_cross_section[idx_tall_caps] = cross_section_area(conctact_radius_droplets[idx_tall_caps], 2 * apparent_contact_angle[idx_tall_caps])
    area_surface[idx_tall_caps] = calc_surface_area(conctact_radius_droplets[idx_tall_caps], height_droplets[idx_tall_caps])
    radius_droplet[idx_tall_caps] = radius_pore[idx_tall_caps]

    # update properties for flat caps, i.e. contact radius is bigger than the height
    apparent_contact_angle[idx_flat_caps] = np.pi - np.real(np.arcsin(radius_pore[idx_flat_caps] / conctact_radius_droplets[idx_flat_caps]))
    area_cross_section[idx_flat_caps] = calc_cross_section_area_90(conctact_radius_droplets[idx_flat_caps], apparent_contact_angle[idx_flat_caps])
    area_surface[idx_flat_caps] = calc_surface_area(conctact_radius_droplets[idx_flat_caps], height_droplets[idx_flat_caps])
    radius_droplet[idx_flat_caps] = conctact_radius_droplets[idx_flat_caps]

    # update state
    mask = apparent_contact_angle > theta_GDL
    state[mask] = 2 # TODO import from constant module

    ycoord = height_droplets - conctact_radius_droplets
    medial_axis = 0.5 * (channel_height - height_droplets)
    length_droplet = 2 * radius_droplet
    area_GDL = np.pi * radius_droplet**2
    length_adhesion_contact_line = radius_pore
    area_solid_liquid_coverage = np.pi * radius_pore**2


