"""Helper functions for the localization: gating threshold, expected LRP
detections and the evaluated rooms / LRP layouts.
"""
import json

import numpy as np
from scipy.stats import chi2
from shapely.geometry import Point
from indoor_positioning.config import PLACEMENTS_FILE
from indoor_positioning.placement_sim.lrp_placement import LRP_Placement


def calc_validation_thresh(prob, dim):
    """Threshold on the squared Mahalanobis distance that decides if a
    measurement falls into the ellipsoidal validation region of a target.

    The squared Mahalanobis distance is chi-square distributed with dim
    degrees of freedom, so the threshold is a chi-square quantile. See, e.g.,
    "A review of statistical data association techniques for motion
    correspondence", Eq. 4.

    Parameters
    ----------
    prob : float
        Probability that a measurement falls into the validation region.
    dim : int
        Dimension of the measurement vector.

    Returns
    -------
    maha_validation_thresh : float
        Threshold for the squared Mahalanobis distance.
    """
    return chi2.ppf(prob, dim)


def expected_detections(pos, particle, vision_polys):
    '''Ranges to the visible LRPs at the given AMR positions.

    An LRP is visible if it is inside the radar cone (beamwidth) and the AMR
    position is inside the LRP's vision polygon (no shadowing).

    Parameters
    ----------
    pos : np.ndarray
        AMR (or MCL particle) positions (x, y, z[, phi]), shape (N_pos, 3|4).
    particle : LRP_Placement
        LRP layout in particle.pos (rows x, y, z) and the radar beamwidth.
    vision_polys : list
        Vision polygon of each LRP (shapely Polygon).

    Returns
    -------
    r : np.ndarray
        Ranges to the LRPs, shape (N_pos, N_LRPs); 0 if not visible.
    vis_pos_diff : np.ndarray
        Vectors from the LRPs to the AMR positions, shape (N_pos, N_LRPs, 3);
        0 if not visible.
    '''
    # cone test as in LRP_Placement.lrp_in_cone()
    lrp_pos = particle.pos[:3]

    pos_diff = pos[:, None, :3] - lrp_pos.T[None, :, :]
    r = np.sqrt(np.sum(pos_diff**2, axis=-1))

    # Angle between the cone axis and the LRPs. With a radar pointing straight
    # up, the dot product with the cone axis (0, 0, 1) is just -dz / r.
    cos_theta = -pos_diff[:, :, 2] / r
    theta = np.arccos(cos_theta)

    # LRPs are assumed visible if they are inside the cone spanned by the
    # radar main lobe ...
    vis_LRPs = theta <= particle.beamwidth

    # ... and if the position is inside their vision polygon (no shadowing).
    # ToDo: even though much faster than the 2D raycasting, these loops are
    # slow. Faster: vectorized point-in-polygon checks or a lookup in a
    # pre-computed visibility grid map (required for real time).
    for pos_idx in range(vis_LRPs.shape[0]):
        point = Point(pos[pos_idx, :2])
        for lrp in range(vis_LRPs.shape[1]):
            if vis_LRPs[pos_idx, lrp] and not vision_polys[lrp].contains(point):
                vis_LRPs[pos_idx, lrp] = False

    r = r * vis_LRPs
    vis_pos_diff = pos_diff * vis_LRPs[:, :, None]

    return r, vis_pos_diff


# --- Evaluated rooms and LRP layouts ---
# Rooms: floor polygon (corner coordinates in m) and ceiling height z in m
# (min_z = max_z = z).
ROOMS = {
    'small': dict(z=2.5, coords=[(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (0.0, 4.0),
                                 (0.0, 0.0)]),
    'medium': dict(z=4.0, coords=[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0),
                                  (5.0, 10.0), (5.0, 5.0), (0.0, 5.0),
                                  (0.0, 0.0)]),
    'large': dict(z=5.0, coords=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0),
                                 (10.0, 20.0), (10.0, 10.0), (0.0, 10.0),
                                 (0.0, 0.0)]),
}

def placement_params(room):
    '''Theoretical system model of the papers in a room (see ROOMS): keyword
    arguments of LRP_Placement.'''
    return {
        'min_z': ROOMS[room]['z'],              # room height (m)
        'max_z': ROOMS[room]['z'],
        'amr_z': .336,                          # radar height on the AMR (m)
        'room_coords': ROOMS[room]['coords'],
        'min_dist_wall_LRP': .5,                # LRPs: distance to the ceiling (m)
        'min_dist_wall_amr': .5,                # LRPs: distance to the walls (m)
        'grid_res': .1,                         # grid of the AMR positions (m)
        'beamwidth': 65. / 360 * 2*np.pi,       # half-opening angle of the cone (rad)
        'range_res': .075,                      # range bin of the fingerprints (m)
        'min_vis_LRPs': 4,                      # visible LRPs required everywhere
        'N_LRP_types': 1,                       # only 1 type in RadarLRP papers        
        'min_dist_lrps': .5}                    # minimum distance between LRPs (m)


# LRP layouts: room, LRP x, y positions in m and LRP height z in m. They are
# read from data/lrp_placements.json, which holds the LRP
# positions. the ray tracer (raytracer/main*.m) reads the same file. The LRPs
# hang min_dist_wall_LRP = 0.5 m below the ceiling, at z = 2.0 m (small),
# 3.5 m (medium) and 4.5 m (large). 'demo' is the layout installed in the
# demonstrator.
with open(PLACEMENTS_FILE) as _f:
    LAYOUTS = json.load(_f)


def create_PSO(layout):
    '''Creates the LRP_Placement (room + LRP placement) of one of the
    evaluated LRP layouts.

    Parameters
    ----------
    layout : str
        Key of LAYOUTS, e.g. 'small_f1_opt', 'medium_f2_opt_10' or 'demo'.
        The room follows from the layout.

    Returns
    -------
    pso : LRP_Placement
    '''
    if layout not in LAYOUTS:
        raise ValueError(f'unknown layout {layout!r}, choose from {list(LAYOUTS)}')
    room = ROOMS[LAYOUTS[layout]['room']]
    x, y = LAYOUTS[layout]['x'], LAYOUTS[layout]['y']

    # wall distance 0.1 mm below the 0.5 m of placement_params: the optimized
    # layouts have LRPs exactly at 0.5 m from a wall, i.e. on the boundary of
    # the region of the LRPs, which the check below would reject
    pso = LRP_Placement(**{**placement_params(LAYOUTS[layout]['room']),
                           'min_dist_wall_amr': .4999})

    # random placement with the layout's number of LRPs, then its positions
    pso.random_placement(len(x), phys_models=0)
    pso.pos[0] = np.array(x)
    pso.pos[1] = np.array(y)
    pso.pos[2] = room['z'] - pso.min_dist_wall_LRP

    # an LRP outside the region of the LRPs has no visibility polygon
    outside = [j for j in range(len(x))
               if not pso.room_poly.contains(Point(pso.pos[:2, j]))]
    if outside:
        raise ValueError(f'layout {layout!r}: LRPs {outside} are closer than '
                         f'{pso.min_dist_wall_amr} m to a wall')

    return pso