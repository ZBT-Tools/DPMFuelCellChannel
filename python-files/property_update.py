import numpy as np
from scipy.optimize import newton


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
    F1: np.ndarray,
    D1: np.ndarray,
    H: float,
    theta_GDL: float,
    tol: float = 1e-9,
    maxiter: int = 50,
    height
) -> None:
    
    volumes = F1[:, 0]
    rpore = F1[:, 8]
    heights0 = F1[:, 9]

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
        [solve_height(rp, Vd, h0) for rp, Vd, h0 in zip(rpore, volumes, heights0)]
    )

    # Write back converged heights and compute radii
    conctact_radius_droplets = calc_radius(volumes, height_droplets)
    # TODO naming of the variable
    a90 = height_droplets - conctact_radius_droplets < 0
    b90 = height_droplets - conctact_radius_droplets > 0

    # compute the apparent contact angle
    apparent_contact_angle[b90] = np.real(np.arcsin(radius_pore[b90] / conctact_radius_droplets[b90]))
    cross_section_area[b90] = calc_cross_section_area_90(contact_radius[b90], 2 * apparent_contact_angle[b90])

    surface_area_droplets[b90] = 

def update_emerging_droplets(F1, D1, H, theta_GDL, height_droplets):
    # Equation V = np.pi * h / 6 * (3 *rc**2 + h**2) ... We know rc and V -> h and theta
    # height [:, 9]
    # radius of curvature [:, 7]
    # radius of pore [:, 8]
    # theta_app [:, 24]
    # droplet radius [:, 6] used for coalescence

    # holde = height_droplets # h
    # h1 = height_droplets # h
    # hnew = holde + 10000

    # f1_error = 1e-9
    # F1_1 = lambda rpore, h, Vd: h**3 + 3 * (rpore**2) * h - 6 * Vd / np.pi # Equation stage 1
    # F1_J = lambda rpore, h: 3*h**2 + 3 * rpore**2 # Jacobian for stage 1
    # F1_R = lambda Vd, h: (((3*Vd) / (np.pi * h**2)) + h) / 3 # radius as a function of height
    # F1_Ac = lambda R, theta_1c: (R**2 / 2) * (theta_1c - np.sin(theta_1c)) # cross section area
    # F1_As = lambda R, h: 2 * np.pi * R * h              # surface area
    # F1_Ac_90 = lambda R, theta_app: np.pi * R**2 - ((R**2 / 2) * ((2 * (np.pi - theta_app)) - np.sin(2 * (np.pi - theta_app))))

    # while np.sqrt(np.abs(np.transpose(holde-hnew) @ (holde-hnew))) > 1e-9:
    #     # solving the height equation using the newton method
    #     hnew = h1 - np.linalg.solve(F1_J(F1[:, 8], h1) * np.eye(D1.size), F1_1(F1[:, 8], h1, F1[:, 0]))
    #     holde = h1
    #     h1 = hnew
    # # end of while loop
    # hnew = newton(calc_volume_height_residual, x0=height_droplets, fprime=jacobian_volume_height_residual, tol=1e-9)

    height_droplets = hnew                     # update height
    F1[:, 7] = F1_R(F1[:, 0], height_droplets)  # update radius of curvature


    # Find the indices where the radius is greater than the height
    b90 = np.where(height_droplets - F1[:, 7] < 0)[0]  # Indexing adjusted for 0-based index (MATLAB uses 1-based indexing)
    a90 = np.where(height_droplets - F1[:, 7] > 0)[0]

    # Compute the apparent contact angle
    F1[b90, 24] = np.real(np.arcsin(F1[b90, 8] / F1[b90, 7]))

    # Compute the cross-section area using the function F1_Ac
    F1[b90, 14] = F1_Ac(F1[b90, 7], 2 * F1[b90, 24])

    # Compute the surface area using the function F1_As
    F1[b90, 13] = F1_As(F1[b90, 7], F1[b90, 9])

    # Set the radius of curvature equal to rpore for plotting
    F1[b90, 6] = F1[b90, 8]

    F1[a90, 24] = np.pi - np.real(np.arcsin(F1[a90, 8] / F1[a90, 7]))  # apparent contact angle
    F1[a90, 14] = F1_Ac_90(F1[a90, 7], F1[a90, 24])                    # cross section area
    F1[a90, 13] = F1_As(F1[a90, 7], F1[a90, 9])                        # surface area
    F1[a90, 6] = F1[a90, 7]                                            # radius of curvature used for plotting

    r2find = np.where(F1[:, 24] > theta_GDL)[0]                        # find indices where F1(:,25) > theta_GDL
    F1[r2find, 5] = 2                                                  # set F1(:,6) to 2 at these indices
    # Outcommented line
    # F[:, 3] = height_droplets - F1[:, 6]
    # Update y position (new method, updating radius)
    F1[:, 3] = height_droplets - F1[:, 7]                                     

    # Medial axis y location update
    F1[:, 10] = (H - height_droplets) / 2                                    

    # Length of droplet in z direction
    F1[:, 12] = 2 * F1[:, 6]                                          

    # Surface area GDL coverage
    F1[:, 16] = np.pi * (F1[:, 6])**2                                 

    # Adhesion length
    F1[:, 15] = F1[:, 8]                                              

    # Liquid-solid shear area
    F1[:, 17] = np.pi * F1[:, 8]**2                                    
    # end of the loop

    return F1
