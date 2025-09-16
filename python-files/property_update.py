import numpy as np
from scipy.optimize import newton
from channel import Channel
from Droplet import Droplets
from pores import Pores
from constants import *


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

def calc_radius_isolated_droplets(volume: np.ndarray, theta_GDL: float):
    return  (volume / ((4/3) * np.pi - (np.pi/3) * ((2 + np.cos(np.pi - theta_GDL)) * ((1 - np.cos(np.pi - theta_GDL))**2))))**(1/3)

def calc_area_cross_section_side_wall(R, theta_c_total, x5, x3, x4):
    return ((R**2) / 2) * (theta_c_total - np.sin(theta_c_total)) + (x5 * (x3 + x4) / 2)

def calc_area_surface_side_wall(R, theta_c, x2):
    return  2 * np.pi * R * x2 * (1 - (theta_c - np.sin(theta_c)) / 2)

# TODO refactor
def calc_area_surface_corner(R, alpha, theta_wall):
    return  2 * np.pi * (R**2) * (1 - np.sin(alpha)) * (2 * theta_wall - np.sin(2 * theta_wall)) 

def calc_cross_section_corner(R, x2, alpha_2):
     # need to fix this cross section equation
    # NR: WHY??? Where's the error? Why does it say on the next line to be fixed?
    return (x2**2) / 2 + (R**2) / 2 * (2 * alpha_2 - np.sin(2 * alpha_2))


def update_emerging_droplets(droplets:Droplets, channel:Channel, theta_GDL:float):

    updated_quantities = update_emerging(volume=droplets.volume,
                                         radius_pore=droplets.radius_pore,
                                         height=droplets.height,
                                         apparent_contact_angle=droplets.angle_apparent_contact,
                                         area_cross_section=droplets.area_cross_section,
                                         area_surface=droplets.area_surface,
                                         radius_droplet=droplets.radius,
                                         state=droplets.state,
                                         channel_height=channel.height,
                                         ycoord=droplets.ycoord,
                                         medial_axis=droplets.medial_axis,
                                         length_droplet=droplets.length,
                                         area_GDL=droplets.area_GDL,
                                         length_adhesion_contact_line=droplets.length_adhesion_contact_line,
                                         area_solid_liquid_coverage=droplets.area_solid_liquid_coverage,
                                         theta_GDL=theta_GDL)
    
    droplets.height = updated_quantities["height"]
    droplets.contact_radius = updated_quantities["contact_radius"]
    droplets.angle_apparent_contact = updated_quantities["angle_apparent_contact"]
    droplets.area_cross_section = updated_quantities["angle_apparent_contact"]
    droplets.area_cross_section = updated_quantities["area_cross_section"]
    droplets.radius = updated_quantities["radius"]
    droplets.state = updated_quantities["state"]
    droplets.ycoord = updated_quantities["ycoord"]
    droplets.medial_axis = updated_quantities["medial_axis"]
    droplets.length = updated_quantities["length"]
    droplets.area_GDL = updated_quantities["area_GDL"]
    droplets.length_adhesion_contact_line = updated_quantities["length_adhesion_contact_line"]
    droplets.area_solid_liquid_coverage = updated_quantities["area_solid_liquid_coverage"]

    droplets.refresh()

    return droplets



def update_emerging(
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
    # The case of equality is not covered in this distinction
    idx_flat_caps = np.where(height_droplets - conctact_radius_droplets < 0)[0] # a90
    idx_tall_caps = np.where(height_droplets - conctact_radius_droplets > 0)[0] # b90
    # print(idx_tall_caps)

    # update properties for tall caps (height of emerging droplets is bigger than the contact radius)
    apparent_contact_angle[idx_flat_caps] = np.real(np.arcsin(radius_pore[idx_flat_caps] / conctact_radius_droplets[idx_flat_caps]))
    area_cross_section[idx_flat_caps] = cross_section_area(conctact_radius_droplets[idx_flat_caps], 2 * apparent_contact_angle[idx_flat_caps])
    area_surface[idx_flat_caps] = calc_surface_area(conctact_radius_droplets[idx_flat_caps], height_droplets[idx_flat_caps])
    radius_droplet[idx_flat_caps] = radius_pore[idx_flat_caps]

    # update properties for flat caps, i.e. contact radius is bigger than the height
    apparent_contact_angle[idx_tall_caps] = np.pi - np.real(np.arcsin(radius_pore[idx_tall_caps] / conctact_radius_droplets[idx_tall_caps]))
    area_cross_section[idx_tall_caps] = calc_cross_section_area_90(conctact_radius_droplets[idx_tall_caps], apparent_contact_angle[idx_tall_caps])
    area_surface[idx_tall_caps] = calc_surface_area(conctact_radius_droplets[idx_tall_caps], height_droplets[idx_tall_caps])
    radius_droplet[idx_tall_caps] = conctact_radius_droplets[idx_tall_caps]

    # update state
    mask = apparent_contact_angle > theta_GDL
    state[mask] = TOPOLOGY_ISOLATED

    ycoord = height_droplets - conctact_radius_droplets
    medial_axis = 0.5 * (channel_height - height_droplets)
    length_droplet = 2 * radius_droplet
    area_GDL = np.pi * radius_droplet**2
    length_adhesion_contact_line = np.copy(radius_pore) # hard copy?
    area_solid_liquid_coverage = np.pi * radius_pore**2

    return {"height" : height_droplets,
            "contact_radius"  : conctact_radius_droplets,
            "angle_apparent_contact" : apparent_contact_angle,
            "area_cross_section" : area_cross_section,
            "area_surface" : area_surface,
            "radius" : radius_droplet,
            "state" : state,
            "ycoord" : ycoord,
            "medial_axis" : medial_axis,
            "length" : length_droplet,
            "area_GDL" : area_GDL,
            "length_adhesion_contact_line" : length_adhesion_contact_line,
            "area_solid_liquid_coverage" : area_solid_liquid_coverage
            }

def update_isolated_droplets(droplets:Droplets, channel:Channel, theta_GDL:float):

    updated_quantities = update_isolated(
        theta_GDL=theta_GDL,
        volume=droplets.volume,
        contact_radius=droplets.contact_radius,
        radius_pore=droplets.radius_pore,
        radius=droplets.radius,
        height=droplets.height,
        area_cross_section=droplets.area_cross_section,
        angle_apparent_contact=droplets.angle_apparent_contact,
        area_surface=droplets.area_surface,
        medial_axis=droplets.medial_axis,
        length_droplet=droplets.length,
        area_GDL=droplets.area_GDL,
        length_adhesion_contact_line=droplets.length_adhesion_contact_line,
        area_solid_liquid_coverage=droplets.area_solid_liquid_coverage,
        channel_height=channel.height
    )

    droplets.radius = updated_quantities["radius"]
    droplets.radius_pore = updated_quantities["radius_pore"]
    droplets.height = updated_quantities["height"]
    droplets.area_cross_section = updated_quantities["area_cross_section"]
    droplets.area_surface = updated_quantities["area_surface"]
    droplets.ycoord = updated_quantities["ycoord"]
    droplets.medial_axis = updated_quantities["medial_axis"]
    droplets.length = updated_quantities["length"]
    droplets.area_GDL = updated_quantities["area_GDL"]
    droplets.length_adhesion_contact_line = updated_quantities["length_adhesion_contact_line"]
    droplets.area_solid_liquid_coverage = updated_quantities["area_solid_liquid_coverage"]

    droplets.refresh()

    return droplets


def update_isolated(volume: np.ndarray,
                    theta_GDL: float,
                    contact_radius: np.ndarray,
                    radius_pore: np.ndarray,
                    height: np.ndarray,
                    area_cross_section: np.ndarray,
                    angle_apparent_contact: np.ndarray,
                    channel_height:float,
                    area_surface: np.ndarray,
                    radius: np.ndarray,
                    medial_axis: np.ndarray,
                    length_droplet:np.ndarray,
                    area_GDL: np.ndarray,
                    length_adhesion_contact_line: np.ndarray,
                    area_solid_liquid_coverage:np.ndarray):
    
    # TODO clean up
    # This assignment is not physical and should be checked by experts
    radius_new = calc_radius_isolated_droplets(volume, theta_GDL)
    contact_radius = np.copy(radius_new)
    radius_pore = np.sin(np.pi - theta_GDL) * contact_radius 
    height = contact_radius * (1 - np.cos(theta_GDL))
    area_cross_section = calc_cross_section_area_90(contact_radius, angle_apparent_contact)
    area_surface = calc_surface_area(contact_radius, height)
    radius = np.copy(contact_radius)
    ycoord = height - radius
    medial_axis = 0.5 * (channel_height - height)
    length_droplet = 2 * radius
    area_GDL = np.pi * radius**2
    length_adhesion_contact_line = np.copy(radius_pore)
    area_solid_liquid_coverage = np.pi * radius_pore**2



    if theta_GDL < np.pi * 0.5:
        radius = np.copy(radius_pore)

    return {"radius" : radius,
        "radius_pore" : radius_pore,
        "height" : height,
        "area_cross_section" : area_cross_section,
        "area_surface" : area_surface,
        "ycoord" : ycoord,
        "medial_axis" : medial_axis,
        "length" : length_droplet,
        "area_GDL" : area_GDL,
        "length_adhesion_contact_line" : length_adhesion_contact_line,
        "area_solid_liquid_coverage" : area_solid_liquid_coverage
        }

def update_side_wall_droplets(droplets:Droplets, channel:Channel, theta_GDL:float, theta_wall:float):
    updated_quantities = update_side_wall(theta_GDL=theta_GDL, 
                                          theta_wall=theta_wall,
                                          volume=droplets.volume,
                                          contact_radius=droplets.contact_radius,
                                          radius_pore=droplets.radius_pore,
                                          length_adhesion_contact_line=droplets.length_adhesion_contact_line,
                                          height=droplets.height,
                                          area_cross_section=droplets.area_cross_section,
                                          area_surface=droplets.area_surface,
                                          radius=droplets.radius,
                                          medial_axis=droplets.medial_axis,
                                          length=droplets.length,
                                          area_GDL=droplets.area_GDL,
                                          area_solid_liquid_coverage=droplets.area_solid_liquid_coverage,
                                          xcoord=droplets.xcoord,
                                          ycoord=droplets.ycoord,
                                          channel_width=channel.width,
                                          channel_xmax=channel.xmax,
                                          channel_xmin=channel.xmin,
                                          channel_ymin=channel.ymin)
    
    droplets.contact_radius = updated_quantities["radius_contact"]
    droplets.radius_pore = updated_quantities["radius_pore"]
    droplets.length_adhesion_contact_line = updated_quantities["length_adhesion_contact_line"]
    droplets.height = updated_quantities["height"]
    droplets.area_cross_section = updated_quantities["area_cross_section"]
    droplets.area_surface = updated_quantities["area_surface"]
    droplets.radius = updated_quantities["radius"]
    droplets.medial_axis = updated_quantities["medial_axis"]
    droplets.length = updated_quantities["length"]
    droplets.area_GDL = updated_quantities["area_GDL"]
    droplets.area_solid_liquid_coverage = updated_quantities["area_solid_liquid_coverage"]
    droplets.xcoord = updated_quantities["xcoord"]
    droplets.ycoord = updated_quantities["ycoord"]

    droplets.refresh()

    return droplets

def update_side_wall(theta_wall:float, 
                     theta_GDL:float,
                    volume:np.ndarray,
                    contact_radius:np.ndarray,
                    radius_pore:np.ndarray,
                    length_adhesion_contact_line:np.ndarray,
                    height:np.ndarray,
                    area_cross_section:np.ndarray,
                    area_surface:np.ndarray,
                    radius:np.ndarray,
                    medial_axis:np.ndarray,
                    channel_width:float,
                    length:np.ndarray,
                    area_GDL: np.ndarray,
                    area_solid_liquid_coverage:np.ndarray,
                    xcoord:np.ndarray,
                    ycoord:np.ndarray,
                    channel_xmin: float,
                    channel_xmax: float,
                    channel_ymin: float
                    ):
    # Question: Naming here is according to the paper
    alpha_wall = 0.5 * np.pi - theta_wall
    alpha_GDL = theta_GDL - 0.5 * np.pi
    theta_c = 2 * (np.pi - theta_GDL)

    if theta_GDL < 0.5 * np.pi:
        theta_c = theta_GDL

    theta_c_total = theta_wall + alpha_GDL

    a3 = 2 - (3 * np.sin(alpha_wall)) + np.sin(alpha_wall)**3 # shape factor from Laplace Young Equation ? 
    b3 = 1 - (theta_c - np.sin(theta_c)) / ( 2 * np.pi) #  segment area factor  [area of circular cap segment] / (full circle)
    c3 = np.pi * a3 * b3

    radius_curvature = (3 * volume / c3)**(1/3)

    x1 = radius_curvature * np.sin(alpha_wall)
    x2 = radius_curvature - x1
    x3 = radius_curvature * np.sin(alpha_GDL)
    x4 = np.sqrt(radius_curvature**2 - x1**2)
    x5 = (x3 / np.tan(alpha_GDL) - x1) / (1 - np.cos(theta_wall))
    
    contact_radius = radius_curvature * np.ones(contact_radius.shape[0])
    radius_pore = x4 # ? add ones
    length_adhesion_contact_line = x4 + x3 + contact_radius - x1
    height = x3 + x4
    area_cross_section = calc_area_cross_section_side_wall(radius_curvature, theta_c_total, x5, x3, x4)
    area_surface = calc_area_surface_side_wall(radius_curvature, theta_c, x2)
    radius = np.copy(contact_radius)
    medial_axis = (channel_width - x2) * 0.5
    length = np.copy(contact_radius)

    area_GDL = ((((x3 / np.tan(alpha_GDL)) - x1) / (1 - np.cos(theta_wall)))**2 / 2) * (2 * theta_wall - np.sin(2 * theta_wall))
    area_solid_liquid_coverage = np.pi * x4**2

    # Determine x and y location of droplets
    idx_x3min = np.where(xcoord < channel_width * 0.5)[0]
    idx_x3max = np.where(xcoord > channel_width * 0.5)[0]
    
    # update x positions
    xcoord[idx_x3min] = channel_xmin - x1[idx_x3min]
    xcoord[idx_x3max] = channel_xmax - x1[idx_x3max]
    
    # update y position
    idx_ymin = np.where(ycoord == channel_ymin)[0] # not necessary
    ycoord[idx_ymin] = channel_ymin + x3[idx_ymin]
    ycoord = height - x4

    return {"radius_contact" : contact_radius,
            "radius_pore" : radius_pore,
            "length_adhesion_contact_line" : length_adhesion_contact_line,
            "height" : height,
            "area_cross_section" : area_cross_section,
            "area_surface" : area_surface,
            "radius" : radius,
            "medial_axis" : medial_axis,
            "length" : length,
            "area_GDL" : area_GDL,
            "area_solid_liquid_coverage" : area_solid_liquid_coverage,
            "xcoord" : xcoord,
            "ycoord" : ycoord}


def update_corner_droplets(droplets:Droplets, channel:Channel, theta_wall:float):
    updated_quantities = update_corner(
        theta_wall=theta_wall,
        volume=droplets.volume,
        contact_radius=droplets.contact_radius,
        radius_pore=droplets.radius_pore,
        area_cross_section=droplets.area_cross_section,
        area_GDL=droplets.area_GDL,
        area_solid_liquid_coverage=droplets.area_solid_liquid_coverage,
        area_surface=droplets.area_surface,
        radius=droplets.radius,
        characteristic_length=droplets.characteristic_length,
        medial_axis=droplets.medial_axis,
        length=droplets.length,
        length_adhesion_contact_line=droplets.length_adhesion_contact_line,
        xcoord=droplets.xcoord,
        ycoord=droplets.ycoord,
        channel_width=channel.width,
        channel_xmax=channel.xmax,
        channel_xmin=channel.xmin,
        channel_ymax=channel.ymax
    )

    droplets.radius = updated_quantities["radius"]
    droplets.contact_radius = updated_quantities["contact_radius"]
    droplets.radius_pore = updated_quantities["radius_pore"]
    droplets.area_cross_section = updated_quantities["area_cross_section"]
    droplets.area_surface = updated_quantities["area_surface"]
    droplets.characteristic_length = updated_quantities["characteristic_length"]
    droplets.medial_axis = updated_quantities["medial_axis"]
    droplets.length = updated_quantities["length"]
    droplets.length_adhesion_contact_line = updated_quantities["length_adhesion_contact_line"]
    droplets.area_solid_liquid_coverage = updated_quantities["area_solid_liquid_coverage"]
    droplets.xcoord = updated_quantities["xcoord"]
    droplets.ycoord = updated_quantities["ycoord"]

    droplets.refresh()

    return droplets

def update_corner(theta_wall:float,
                volume:np.ndarray,
                contact_radius:np.ndarray,
                radius_pore:np.ndarray,
                area_cross_section:np.ndarray,
                area_surface:np.ndarray,
                radius:np.ndarray,
                characteristic_length:np.ndarray,
                medial_axis:np.ndarray,
                length:np.ndarray,
                area_GDL:np.ndarray,
                ycoord:np.ndarray,
                xcoord:np.ndarray,
                length_adhesion_contact_line:np.ndarray,
                area_solid_liquid_coverage:np.ndarray,
                channel_width:float,
                channel_ymax:float,
                channel_xmax:float,
                channel_xmin:float):
    alpha = 0.5 * np.pi - theta_wall
    alpha2 = theta_wall - 0.25 * np.pi
    shape_factor =  2 - 3 * np.sin(alpha)+ np.sin(alpha)**3
    b4 = 2 * theta_wall - np.sin(2 * theta_wall) # TODO rename
    c4 = 2 * b4

    new_radius = ( 6 * volume / (shape_factor * b4))**(1/3)
    x1 = new_radius * np.sin(alpha)
    x2 = new_radius - x1


    contact_radius = np.copy(new_radius)
    radius_pore = contact_radius * (1 - np.sin(alpha))
    area_cross_section = calc_cross_section_corner(contact_radius, x2, alpha2)
    area_surface = calc_area_surface_corner(contact_radius, alpha, theta_wall)
    radius = np.copy(new_radius)
    characteristic_length = np.copy(x2)
    medial_axis = (channel_width - x2) * 0.5
    length = 2 * new_radius * np.sin(theta_wall)
    area_GDL = np.zeros_like(area_GDL)
    ycoord = channel_ymax + x1
    length_adhesion_contact_line = 2 * x2
    area_solid_liquid_coverage = 2 * np.pi * (contact_radius**2) * (theta_wall / np.pi)

    idx_xmin = np.where(xcoord < channel_width * 0.5)[0]
    idx_xmax = np.where(xcoord > channel_width * 0.5)[0]

    xcoord[idx_xmin] = channel_xmin - x1[idx_xmin]
    xcoord[idx_xmax] = channel_xmax + x1[idx_xmax]

    return {"radius" : radius,
            "contact_radius" : contact_radius,
            "radius_pore" : radius_pore,
            "area_cross_section" : area_cross_section,
            "area_surface" : area_surface,
            "characteristic_length" : characteristic_length,
            "medial_axis" : medial_axis,
            "length" : length,
            "ycoord" : ycoord,
            "xcoord" : xcoord,
            "length_adhesion_contact_line" : length_adhesion_contact_line,
            "area_solid_liquid_coverage" : area_solid_liquid_coverage}

def update_capillary_bridge_droplets(droplets:Droplets, channel:Channel, theta_wall:float):
    updated_quantities = update_capillary_bridge(
        volume=droplets.volume,
        contact_radius=droplets.contact_radius,
        radius=droplets.radius,
        length=droplets.length,
        area_cross_section=droplets.area_cross_section,
        area_surface=droplets.area_surface,
        medial_axis=droplets.medial_axis,
        area_GDL=droplets.area_GDL,
        xcoord=droplets.xcoord,
        ycoord=droplets.ycoord,
        radius_pore=droplets.radius_pore,
        length_adhesion_contact_line=droplets.length_adhesion_contact_line,
        area_solid_liquid_coverage=droplets.area_solid_liquid_coverage,
        characteristic_length=droplets.characteristic_length,
        height=droplets.height,
        channel_height=channel.height,
        channel_width=channel.width,
        theta_wall=theta_wall
    )

    droplets.radius = updated_quantities["radius"]
    droplets.contact_radius = updated_quantities["contact_radius"]
    droplets.length = updated_quantities["length"]
    droplets.area_cross_section = updated_quantities["area_cross_section"]
    droplets.area_surface = updated_quantities["area_surface"]
    droplets.medial_axis = updated_quantities["medial_axis"]
    droplets.area_GDL = updated_quantities["area_GDL"]
    droplets.xcoord = updated_quantities["xcoord"]
    droplets.ycoord = updated_quantities["ycoord"]
    droplets.radius_pore = updated_quantities["radius_pore"]
    droplets.length_adhesion_contact_line = updated_quantities["length_adhesion_contact_line"]
    droplets.area_solid_liquid_coverage = updated_quantities["area_solid_liquid_coverage"]
    droplets.characteristic_length = updated_quantities["characteristic_length"]
    droplets.height = updated_quantities["height"]

    droplets.refresh()

    return droplets


def update_capillary_bridge(volume:np.ndarray,
                            channel_width: float,
                            channel_height: float,
                            theta_wall:float,
                            contact_radius:np.ndarray,
                            radius:np.ndarray,
                            length:np.ndarray,
                            area_cross_section:np.ndarray,
                            area_surface:np.ndarray,
                            medial_axis:np.ndarray,
                            area_GDL: np.ndarray,
                            xcoord:np.ndarray,
                            ycoord:np.ndarray,
                            radius_pore:np.ndarray,
                            length_adhesion_contact_line:np.ndarray,
                            area_solid_liquid_coverage:np.ndarray,
                            characteristic_length:np.ndarray,
                            height:np.ndarray
                            ):
    z1 = 0.5 * channel_width / np.cos(theta_wall) * (1 - np.cos((np.pi * 0.5) - theta_wall))
    R1 = 0.5 * channel_width / np.cos(theta_wall)

    theta_1 = np.pi - 2 * theta_wall
    theta_2 = 2 * theta_wall

    phi_1 = R1**2 * (theta_1 - np.sin(theta_1)) / (2 * z1 * channel_width)
    phi_2 = (theta_2 - np.sin(theta_2)) / (2 * np.pi)

    # what are these factors???
    a = phi_2 * channel_width * np.pi
    b = -2 * phi_2 * channel_width * np.pi * phi_1 * z1
    c = phi_2 * channel_width * np.pi * phi_1 * z1**2 - volume

    R2 = (b + np.sqrt(b**2 - 4 * a * c)) / (2 * a)
    R3 = R2 - z1
    h = R2 * ( 1 - np.cos(theta_wall))
    h3 = R3 * (1 - np.cos(theta_wall))

    hb = h3 - channel_height
    hb[hb < 0] = 0.0
    cb = 2 * R2 * np.sin(np.arccos(1 - hb / R2))
    cb[cb < 0] = 0.0

    # update droplet properties
    contact_radius = np.copy(R2)
    radius = np.copy(R2)
    length = 2 * R2 * np.sin(theta_wall)
    area_cross_section = h * channel_width
    area_cross_section = np.clip(area_cross_section, a_max=channel_height * channel_height)
    area_surface = np.pi * R2 * phi_2 * channel_width
    medial_axis = 0.5 * (channel_height - h)
    area_GDL = cb * channel_width
    xcoord = 0.5 * channel_width
    ycoord = channel_height + R2 - h
    radius_pore = channel_width + 2 * (R2 *(1 - np.cos(theta_wall)))
    length_adhesion_contact_line = channel_width
    area_solid_liquid_coverage = length * channel_width
    characteristic_length = np.copy(h)
    height = np.copy(h3)

    return {"radius" : radius,
            "contact_radius" : contact_radius,
            "length" : length,
            "area_cross_section" :  area_cross_section,
            "area_surface" : area_surface,
            "medial_axis" : medial_axis,
            "area_GDL" : area_GDL,
            "xcoord" : xcoord,
            "ycoord" : ycoord,
            "radius_pore" : radius_pore,
            "length_adhesion_contact_line" : length_adhesion_contact_line,
            "area_solid_liquid_coverage" : area_solid_liquid_coverage,
            "characteristic_length" : characteristic_length,
            "height" : height}

def update_filmflow_droplets(droplets:Droplets, channel:Channel, theta_wall:float, velocity_inlet:float, viscostiy_gas:float):
    updated_quantities = update_filmflow(
        velocity_inlet=velocity_inlet,
        viscosity_gas=viscostiy_gas,
        tension_water=TENSION_WATER,
        density_air=DENSITY_AIR,
        theta_wall=theta_wall,
        channel_height=channel.height,
        channel_width=channel.width,
        velocity_droplets=droplets.velocity_droplets,
        contact_radius=droplets.contact_radius,
        volume=droplets.volume,
        radius=droplets.radius,
        length=droplets.length,
        area_cross_section=droplets.area_cross_section,
        area_surface=droplets.area_surface,
        medial_axis=droplets.medial_axis,
        xcoord=droplets.xcoord,
        ycoord=droplets.ycoord,
        length_adhesion_contact_line=droplets.length_adhesion_contact_line,
        area_solid_liquid_coverage=droplets.area_solid_liquid_coverage,
        characteristic_length=droplets.characteristic_length,
        height=droplets.height
    )

    droplets.radius = updated_quantities["radius"]
    droplets.contact_radius = updated_quantities["contact_radius"]
    droplets.area_cross_section = updated_quantities["area_cross_section"]
    droplets.height_limit_slug = updated_quantities["height_limit_slug"]
    droplets.length = updated_quantities["length"]
    droplets.area_surface = updated_quantities["area_surface"]
    droplets.medial_axis = updated_quantities["medial_axis"]
    droplets.xcoord = updated_quantities["xcoord"]
    droplets.ycoord = updated_quantities["ycoord"]
    droplets.radius_pore = updated_quantities["radius_pore"]
    droplets.length_adhesion_contact_line = updated_quantities["length_adhesion_contact_line"]
    droplets.area_solid_liquid_coverage  = updated_quantities["area_solid_liquid_coverage"]
    droplets.characteristic_length = updated_quantities["characteristic_length"]
    droplets.height = updated_quantities["height"]

    droplets.refresh()
    
    return droplets

def update_filmflow(velocity_inlet:np.ndarray,
                    viscosity_gas:float, 
                    tension_water:float, 
                    density_air:float,
                    theta_wall:float,
                    channel_width:float,
                    channel_height:float,
                    velocity_droplets:np.ndarray,
                    contact_radius:np.ndarray,
                    volume:np.ndarray,
                    radius:np.ndarray,
                    length:np.ndarray,
                    area_cross_section:np.ndarray,
                    area_surface:np.ndarray,
                    medial_axis:np.ndarray,
                    xcoord:np.ndarray,
                    ycoord:np.ndarray,
                    radius_pore:np.ndarray,
                    area_solid_liquid_coverage:np.ndarray,
                    characteristic_length:np.ndarray,
                    height:np.ndarray
                    ):
    
    relative_velocity = velocity_inlet - velocity_droplets
    capillary_number = relative_velocity * viscosity_gas / tension_water
    inertial_to_capillary_ratio = density_air * relative_velocity**2 / (4 * tension_water * (1 - np.cos(theta_wall)))

    # Coefficients for equation
    a6 = inertial_to_capillary_ratio
    b6 = 1 + (3 * capillary_number * channel_height / (1 - np.cos(theta_wall))) - (2 * capillary_number * channel_height)
    c6 = -(3 * capillary_number * channel_height / (1 - np.cos(theta_wall))) - (2 * channel_height)
    d6 = channel_height**2

    # Anonymous functions for f6 and df6
    f6 = lambda h6: a6 * (h6**3) + b6 * (h6**2) + (c6 * h6) + d6
    df6 = lambda h6: 3 * a6 * (h6**2) + 2 * b6 * h6 + c6

    # Initializations
    h6 = np.zeros_like(velocity_inlet)
    holde6 = h6.copy()
    h16 = h6.copy()
    hnew6 = holde6 + 10000

    iter6 = 0
    w6 = 0.7

    # Newton-Raphson iterations to solve for h6
    while np.sqrt(np.abs(np.dot(holde6 - hnew6, holde6 - hnew6.T))) > 1e-12:
        hnew6 = h16 - np.linalg.solve(w6 * f6(h16) / df6(h16))
        holde6 = h16
        h16 = hnew6
        iter6 += 1

    h16 = np.clip(h16, 0, channel_height)
    height_limit_slug = h16
    area_cross_section = channel_height * channel_width
    
    theta_1 = np.pi - 2 * theta_wall
    theta_2 = 2 * (theta_wall - np.pi / 4)
    R1 = 0.5 * channel_width / np.cos(theta_1)
    x1 = np.tan(np.pi / 4) * height_limit_slug
    x2 = x1 / np.tan(theta_2)
    R2 = contact_radius

    L6 = (volume - (2 * h6 * x1 * channel_width) - ((R2**2) * (theta_2 - np.sin(theta_2)) * channel_width)) / \
        ((h6 * channel_width) - ((R1**2) / 2) * (theta_1 - np.sin(theta_1)))

    L6 = np.clip(L6, a_min = 0)
    L6 += 2 * R2

    Rplot = (L6**2) / (8 * h6) + 0.5 * h6
    y = channel_height + Rplot - h6

    contact_radius = np.copy(R2)
    radius = np.copy(Rplot)
    length = np.copy(L6)
    area_cross_section = np.minimum(h6 * channel_width, channel_width * channel_height)
    area_surface = channel_width * L6
    medial_axis = 0.5 * (channel_height - h6)
    xcoord = 0.5 * channel_width 
    ycoord = np.copy(y)

    radius_pore = channel_width + 2 * (R2 * (1 - np.cos(theta_wall)))
    length_adhesion_contact = np.copy(radius_pore)
    area_solid_liquid_coverage = L6 * channel_width + 2 * h6 * L6
    characteristic_length = channel_width * np.ones_like(characteristic_length)
    height = np.copy(h6)

    return {"area_cross_section" : area_cross_section,
            "height_limit_slug" : height_limit_slug,
            "contact_radius" : contact_radius,
            "radius" : radius,
            "length" : length,
            "area_surface" : area_surface,
            "medial_axis" : medial_axis,
            "xcoord" : xcoord,
            "ycoord" : ycoord,
            "radius_pore" : radius_pore,
            "length_adhesion_contact_line" : length_adhesion_contact,
            "area_solid_liquid_coverage" : area_solid_liquid_coverage,
            "characteristic_length" : characteristic_length,
            "height" : height}

def update_plugflow_droplets(droplets:Droplets, channel:Channel, theta_wall):
    updated_quantities = update_plugflow(
        channel_width=channel.width,
        channel_height=channel.height,
        theta_wall=theta_wall,
        volume=droplets.volume,
        contact_radius=droplets.contact_radius,
        radius=droplets.radius,
        length=droplets.length,
        area_cross_section=droplets.area_cross_section,
        area_solid_liquid_coverage=droplets.area_solid_liquid_coverage,
        area_surface=droplets.area_surface,
        area_GDL=droplets.area_GDL,
        medial_axis=droplets.medial_axis,
        xcoord=droplets.xcoord,
        ycoord=droplets.ycoord,
        length_adhesion_contact_line=droplets.length_adhesion_contact_line,
        characteristic_length=droplets.characteristic_length,
        height=droplets.height
    )

    droplets.radius = updated_quantities["radius"]
    droplets.contact_radius = updated_quantities["contact_radius"]
    droplets.area_cross_section = updated_quantities["area_cross_section"]
    droplets.medial_axis = updated_quantities["medial_axis"]
    droplets.area_GDL = updated_quantities["area_GDL"]
    droplets.xcoord = updated_quantities["xcoord"]
    droplets.ycoord = updated_quantities["ycoord"]
    droplets.radius_pore = updated_quantities["radius_pore"]
    droplets.length_adhesion_contact_line = updated_quantities["length_adhesion_contact_line"]
    droplets.area_solid_liquid_coverage = updated_quantities["area_solid_liquid_coverage"]
    droplets.characteristic_length = updated_quantities["characteristic_length"]
    droplets.height = updated_quantities["height"]

    droplets.refresh()

    return droplets



# on the lowest level of the code it is ok to use variable names like
# phi_1 and then refer to the paper in the docstrings
def update_plugflow(channel_width:float,
                    channel_height:float,
                    theta_wall:float,
                    volume:np.ndarray,
                    contact_radius:np.ndarray,
                    radius:np.ndarray,
                    length:np.ndarray,
                    area_cross_section:np.ndarray,
                    area_surface:np.ndarray,
                    area_GDL: np.ndarray,
                    medial_axis:np.ndarray,
                    xcoord:np.ndarray,
                    ycoord:np.ndarray,
                    radius_pore:np.ndarray,
                    length_adhesion_contact_line:np.ndarray,
                    area_solid_liquid_coverage :np.ndarray,
                    characteristic_length:np.ndarray,
                    height:np.ndarray
                    ):
    z1 = (0.5 * channel_width / np.cos(theta_wall)) * (1 - np.cos(np.pi / 2 - theta_wall))
    R1 = 0.5 * channel_width / np.cos(theta_wall)
    theta_1 = np.pi - 2 * theta_wall
    theta_2 = 2 * theta_wall

    phi_1 = R1**7 * (theta_1 - np.sin(theta_1) / (2 * z1 * channel_width))
    phi_2 = (theta_2 - np.sin(theta_2)) / (2 * np.pi)

    a = phi_2 * channel_width * np.pi
    b = -2 * phi_2 * channel_width * np.pi * phi_1 * z1
    c = phi_2 * channel_width * np.pi * phi_1 * (z1**2) - volume

    # Solve the quadratic equation for R72
    R2 = (b + np.sqrt(b**2 - 4 * a * c)) / (2 * a)
    R3 = R2 - z1
    h = R2 * (1 - np.cos(theta_wall))
    h3 = R3 * (1 - np.cos(theta_wall))

    hb = h3 - channel_height
    hb = np.clip(hb, a_min = 0.0)
    
                     
    L7 = volume / (channel_height * channel_width)
    contact_radius = 0.5 * L7
    radius = 0.5 * L7
    length = np.copy(L7)
    area_cross_section = np.minimum(h3 * channel_width, channel_width * channel_height)
    area_surface = np.pi * R2 * phi_2 * channel_width
    medial_axis = 0.5 * (channel_height - h)
    area_GDL = np.zeros_like(area_GDL)

    xcoord = 0.5 * channel_width 
    ycoord = 0.5 * channel_height

    radius_pore = channel_width + 2 * (R2 * (1 - np.cos(theta_wall)))
    length_adhesion_contact_line = np.copy(radius_pore)
    area_solid_liquid_coverage = length * channel_width

    characteristic_length = np.copy(h)
    height = np.copy(h3)

    return {"radius" : radius,
            "contact_radius" : contact_radius,
            "area_cross_section" : area_cross_section,
            "length" : length,
            "area_surface" : area_surface,
            "medial_axis" : medial_axis,
            "area_GDL" : area_GDL,
            "xcoord" : xcoord,
            "ycoord" : ycoord,
            "radius_pore" : radius_pore,
            "length_adhesion_contact_line" : length_adhesion_contact_line,
            "area_solid_liquid_coverage" : area_solid_liquid_coverage,
            "characteristic_length" : characteristic_length,
            "height" : height}

