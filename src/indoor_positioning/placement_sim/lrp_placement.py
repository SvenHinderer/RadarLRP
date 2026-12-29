"""Theoretical system model of an LRP placement: room, visibility of the LRPs
from the AMR positions, fingerprints, objectives and their plots.
"""
from copy import deepcopy as copy

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams["font.family"] = "Times New Roman"
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points
import skimage
from mpl_toolkits.mplot3d.axes3d import Axes3D
import faiss


class LRP_Placement:
    '''Theoretical system model of an LRP placement in a room.

    Random LRP placements, the visibility of the LRPs (cone and LOS) from the
    grid elements (evaluated AMR positions), the fingerprints, the objectives
    f1 (top_k_hamming) and f2 (calc_hdop), the constraints and the plots of
    the maps.
    '''
    # Cache of calculate_shadow_map(): f1 and f2 of one evaluation need the
    # shadow map of the same LRP positions, so the last computed map is kept
    # and returned again instead of being recomputed. Stored as the tuple
    # (object it was computed for, x and y of its LRPs, shadow, vision_polys).
    # Class attribute: one stored map in total instead of one per particle of
    # the PSO, and it is not saved with the particles in the PSO pickle.
    _shadow_memo = None

    def __init__(self, min_z, max_z, amr_z, room_coords, 
                 beamwidth, range_res, grid_res, min_vis_LRPs, min_dist_wall_LRP,
                 min_dist_wall_amr, N_LRP_types, min_dist_lrps, **kwargs):
        '''
        Parameters
        ----------
        min_z : float
            Minimum LRP height (m); equal to max_z here (LRPs at different
            heights are not supported).
        max_z : float
            Room height (m).
        amr_z : float
            Height of the radar on the AMR (m).
        room_coords : sequence or np.ndarray
            (x, y) corners of the room (m), shape (N, 2).
        beamwidth : float
            Half-opening angle of the visibility cone, measured from the
            vertical (rad). LRPs outside the cone are not detected.
        range_res : float
            Range resolution of the radar (m), the width of the range bins.
        grid_res : float
            Size of the grid elements in x and y (m).
        min_vis_LRPs : int
            Minimum number of visible LRPs in each grid element.
        min_dist_wall_LRP : float
            Minimum distance of the LRPs to the ceiling (m).
        min_dist_wall_amr : float
            Minimum distance to the walls (m) of self.room_poly, the region of
            the LRPs.
        N_LRP_types : int
            Number of LRP types; the types get equal shares of the LRPs.
        min_dist_lrps : float
            Minimum distance between LRPs (m).
        '''
        
        # room geometry
        self.min_z = min_z
        self.max_z = max_z
        self.min_dist_wall_LRP = min_dist_wall_LRP
        self.min_dist_wall_amr = min_dist_wall_amr
        self.room_poly_walls = Polygon(room_coords)
        # region of the LRPs: the room shrunk by the minimum wall distance
        self.room_poly = self.room_poly_walls.buffer(distance=-self.min_dist_wall_amr,
                                               resolution=64)
        # 1 nm inside room_poly: target of the projection in room_boundary()
        self.room_poly_inner = self.room_poly.buffer(-1e-9, join_style=2)
      
        self.min_x, self.min_y, self.max_x, self.max_y = self.room_poly_walls.bounds
        
        # radar
        self.beamwidth = beamwidth
        self.range_res = range_res
        self.amr_z = amr_z
            
        # grid of the evaluated AMR positions at the radar height; the center
        # of each grid element is used for the ranges
        self.grid_res = grid_res
        
        # grid over the bounding box of the room
        self.x_grid = np.arange(self.min_x, self.max_x, grid_res) + grid_res/2
        self.y_grid = np.arange(self.min_y, self.max_y, grid_res) + grid_res/2   
        
        self.yy_grid, self.xx_grid, self.zz_grid = np.meshgrid(
            self.y_grid, self.x_grid, np.array((self.amr_z,)), sparse=1)
        
        # sparse meshgrid, including the positions outside the room
        self.amr_pos = (self.xx_grid, self.yy_grid, self.zz_grid)
        
        # cone radius at max_z (used by the cone plot and the shadow map)
        self.max_r = (self.max_z - self.amr_z) * np.tan(self.beamwidth)
        
        # True for the grid elements inside the room (evaluated AMR positions)
        self.room_grid_boolean = np.zeros(shape=(len(self.x_grid), len(self.y_grid)), 
                                         dtype = bool)
        
        # skimage has a fast points-in-polygon implementation
        idx_x, idx_y = self.poly_to_poly_idx(self.room_poly_walls.buffer(-grid_res*.0001))
        rr,cc = skimage.draw.polygon(idx_x, idx_y)
        self.room_grid_boolean[rr,cc] = 1
        
        # True for the grid elements in the region of the LRPs (room_poly)
        self.room_grid_boolean_lrps = np.zeros(shape=(len(self.x_grid), len(self.y_grid)), 
                                         dtype = bool)
        
        idx_x, idx_y = self.poly_to_poly_idx(self.room_poly.buffer(-1e-6*1))
        rr,cc = skimage.draw.polygon(idx_x, idx_y)
        
        self.room_grid_boolean_lrps[rr,cc] = 1
        
        # LRP params
        self.min_vis_LRPs = min_vis_LRPs
        assert(N_LRP_types>=1 and type(N_LRP_types)==int), \
            'N_LRP_types has to be an integer >=1'
        self.N_LRP_types = N_LRP_types      
        self.min_dist_lrps = min_dist_lrps 

    @staticmethod
    def lrp_in_cone(beamwidth, amr_pos, lrp_pos):
        '''Returns the ranges from the grid elements to the LRPs and the
        visibility of the LRPs by the cone check (without LOS).

        An LRP is visible if it lies in the cone spanned by the radar main lobe
        with its vertex at the AMR position, vectorized over all grid elements
        and LRPs. Omnidirectional LRPs and a limited radar main lobe are
        assumed; by reciprocity, the reverse gives the same result.

        Parameters
        ----------
        beamwidth : float
            Half-opening angle of the cone (rad).
        amr_pos : tuple
            Sparse meshgrid of the AMR positions: x of shape (x_grids, 1, 1),
            y of shape (1, y_grids, 1), z of shape (1, 1, 1) (amr_z).
        lrp_pos : np.ndarray
            LRP positions with rows x, y, z (further rows are ignored),
            shape (3, N_LRPs).

        Returns
        -------
        r : np.ndarray
            True 3D ranges (not rounded to range_res), shape
            (x_grids, y_grids, N_LRPs).
        visible_LRPs : np.ndarray
            visible_LRPs[i, k, j] is True if LRP j is inside the cone of grid
            element (i, k), shape (x_grids, y_grids, N_LRPs).
        theta : np.ndarray
            Angle between the vertical and the direction to the LRP (rad),
            shape (x_grids, y_grids, N_LRPs).
        pos_diff_norm : np.ndarray
            Unit vectors from the AMR positions to the LRPs, shape
            (x_grids, y_grids, N_LRPs, 3).
        '''
        
        # vectors from the AMR positions (cone vertices) to the LRPs
        pos_diff_x = lrp_pos[0] - amr_pos[0]
        pos_diff_y = lrp_pos[1] - amr_pos[1]
        pos_diff_z = lrp_pos[2] - amr_pos[2]
        
        # 3D ranges, also used for the fingerprints
        r = np.sqrt((pos_diff_x**2 + pos_diff_y**2 + pos_diff_z**2))
      
        # unit vectors from the AMR positions to the LRPs,
        # shape (x_grids, y_grids, N_LRPs, 3)
        pos_diff = np.stack([np.broadcast_arrays(
            pos_diff_x, pos_diff_y, pos_diff_z)[i] for i in range(3)])
        
        pos_diff_norm = pos_diff / r
        pos_diff_norm = np.transpose(pos_diff_norm, axes=(1,2,3,0))
      
        # z-components, broadcast to (x_grids, y_grids, N_LRPs)
        pos_diff_z = np.broadcast_arrays(pos_diff_x, pos_diff_y, pos_diff_z)[2]
        
        pos_diff_z_norm = pos_diff_z / r
        
        # cos(theta) is the dot product of the unit vector with the vertical
        # cone axis (0, 0, 1), i.e., its z-component (vector projection, see
        # https://en.wikipedia.org/wiki/Vector_projection); a tilted cone
        # would need the full dot product
        cos_theta = pos_diff_z_norm
        theta = np.arccos(cos_theta)
        
        # visible: inside the cone
        visible_LRPs = theta <= beamwidth
        
        return r, visible_LRPs, theta, pos_diff_norm
      
    def visible_lrps(self):
        '''Returns the output of lrp_in_cone() for the placement, with
        visible_LRPs[i, k, j] True only if LRP j is also in LOS of grid
        element (i, k) and the grid element is inside the room.
        '''
        r, vis_LRPs, theta, pos_diff_norm = self.lrp_in_cone(
            self.beamwidth, self.amr_pos, self.pos)
        
        # visible: cone and LOS
        vis_LRPs = np.logical_and(vis_LRPs, self.calculate_shadow_map()[0])
        
        # points outside the room are not visible
        vis_LRPs = np.logical_and(vis_LRPs, self.room_grid_boolean[:,:,None])
        
        return r, vis_LRPs, theta, pos_diff_norm
      
    def poly_to_poly_idx(self, poly):
        '''Returns the indices of the grid elements nearest to the corners of
        poly (m), as needed by skimage.draw.polygon().
        '''
        
        x,y = poly.exterior.xy
        x,y = np.array(x), np.array(y)
          
        x_diff2 = (x[:,None] - self.x_grid[None,:])**2
        y_diff2 = (y[:,None] - self.y_grid[None,:])**2
        y_diff2_min = y_diff2.min(axis=1)
        
        # The nearest grid element is the nearest one in x and in y; in a
        # tie, the one with the lowest x index, then the lowest y index.
        r_min = np.sqrt(x_diff2.min(axis=1) + y_diff2_min)
        min_idx_x = (np.sqrt(x_diff2 + y_diff2_min[:,None]) 
                     == r_min[:,None]).argmax(axis=1)
        x_diff2_min = x_diff2[np.arange(len(x)), min_idx_x]
        min_idx_y = (np.sqrt(x_diff2_min[:,None] + y_diff2) 
                     == r_min[:,None]).argmax(axis=1)
        
        return min_idx_x, min_idx_y
    
    def calculate_shadow_map(self):
        '''Returns the LOS map of all LRPs and their visibility polygons.

        Rays from each LRP to the room corners and auxiliary rays just beside
        them are intersected with the walls; the nearest hit points span the
        visibility polygon. The segment intersection follows the first answer
        of
        https://stackoverflow.com/questions/563198/how-do-you-detect-where-two-line-segments-intersect/565282#565282
        vectorized with numpy broadcasting, which is much faster than loops
        over rays and walls in numpy or shapely (tested).
        More ideas to reduce redundancy:
        https://legends2k.github.io/2d-fov/design.html
        Alternatives: cuspatial for the GPU
        (https://docs.rapids.ai/api/cuspatial/stable/); 
        scikit-geometry
        (https://scikit-geometry.github.io/scikit-geometry/), which calls the
        faster C++ algorithm
        https://doc.cgal.org/latest/Visibility_2/index.html.

        The result of the last call is remembered. A second call with the
        same LRP positions returns it without computing it again.
        Do not write into the returned array or list (e.g., shadow[0, 0] = 0):
        they are the remembered objects themselves, not copies, so the next
        call would return the overwritten values.
        A result is not remembered if an LRP had to be moved by a tiny random
        offset during the computation (see the code), because such a result
        differs from call to call.

        Returns
        -------
        shadow : np.ndarray
            1 where LRP j has LOS, else 0 (all 0 for an LRP outside
            room_poly), shape (x_grids, y_grids, N_LRPs).
        vision_polys : list
            Visibility polygon (shapely) of each LRP, None for an LRP
            outside room_poly.
        '''
        # same placement as in the last call (e.g., f1 and f2 of one
        # evaluation need the same map): reuse its result
        memo = LRP_Placement._shadow_memo
        if memo is not None and memo[0] is self \
                and np.array_equal(memo[1], self.pos[:2]):
            return memo[2], memo[3]

        # ~0.05 deg in rad (arbitrary small angle of the auxiliary rays)
        angles_eps = 0.000872 
        vision_polys = []
        # True if an LRP was moved by a random offset
        moved = False

        shadow = np.zeros((len(self.x_grid), len(self.y_grid),
                           self.pos.shape[-1]))
        
        x_points, y_points = self.room_poly_walls.exterior.xy
        x_points, y_points = np.array(x_points), np.array(y_points)
        
        # the last point of the room polygon repeats the first one
        points = np.stack((x_points, y_points))[:,:-1]    

        lines = np.array([[points[:,i-1], points[:,i]] 
                          for i in range(points.shape[-1])])
        points = points.T
        
        # walls q + u*s and rays p + t*r from the LRP (notation of the Stack
        # Overflow answer)
        q = lines[:,0]
        s = lines[:,1] - q
        
        for lrp in range(self.pos.shape[-1]):
            
            # 2D: x and y of the LRP (a copy, since pos is moved below)
            pos = copy(self.pos[:2, lrp])
                       
            point = Point(pos)
            vision_poly = None
            # LRPs outside room_poly are skipped (no LOS anywhere)
            if self.room_poly.contains(point) or \
                self.room_poly.exterior.contains(point):
                               
                while True:
                    # vectors from the LRP to all room corners
                    vecs = points - pos
                    angles = np.arctan2(vecs[:,1], vecs[:,0])
                    
                    # auxiliary rays next to the corner rays (look behind
                    # corners), angles in [0, 2*pi)

                    aux_angles = np.r_[angles+angles_eps, angles-angles_eps]
                    aux_angles = (aux_angles + 2*np.pi) % (2*np.pi) 

                    # long auxiliary rays with endpoints outside the room (to
                    # surely hit a wall)
                    aux_vecs = 50.*self.max_r*np.c_[np.cos(aux_angles), np.sin(aux_angles)]
                    
                    r = np.r_[vecs, aux_vecs]
                    p = np.tile(pos, (r.shape[0],1))
                    
                    q_minus_p = q[None,:] - p[:, None]
                    r_cross_s = np.cross(r[:, None],s[None,:])
                    q_minus_p_cross_r = np.cross(q_minus_p, 
                                                  np.tile(r, (lines.shape[0],1,1)).transpose((1,0,2)))
                    
                    # Rays collinear with a wall (case 1) are painful to
                    # handle, and their failures (invalid visibility polygons)
                    # are hard to catch, since they may first occur after
                    # hundreds of PSO iterations. Instead, the LRP is moved by
                    # a tiny random offset until no ray is collinear (normally
                    # once).
                    if not np.any(np.logical_and(r_cross_s == 0, q_minus_p_cross_r == 0)):
                        break
                    pos += np.random.uniform(1e-12, 1e-6, 2)
                    moved = True
                          
                q_minus_p_cross_s = np.cross(q_minus_p, np.tile(s, (r.shape[0],1,1)))
                
                hitpoints = np.full((r.shape[0], lines.shape[0], 2), np.inf)              

                # case 3 (r x s != 0); the inf avoids more complex indexing
                # (but is slower)
                r_cross_s_nonzero = copy(r_cross_s)
                r_cross_s_nonzero[r_cross_s==0] = np.inf
                
                t = q_minus_p_cross_s / (r_cross_s_nonzero)
                u = q_minus_p_cross_r / (r_cross_s_nonzero)
                
                # mask out zero cross products (division by zero above)
                t[r_cross_s==0] = -1
                u[r_cross_s==0] = -1
                
                # two steps, since np.logical_and() takes only two arrays
                hit_idxs1 = np.logical_and(t>=0, t<=1)
                hit_idxs2 = np.logical_and(u>=0, u<=1)
                hit_idxs_case3 = np.logical_and(hit_idxs1, hit_idxs2)
                             
                hitpoints[hit_idxs_case3] = (np.tile(p, (lines.shape[0],1,1)).transpose(1,0,2) + \
                    t[:,:,None] * np.tile(r, (lines.shape[0],1,1)).transpose(1,0,2))[hit_idxs_case3]
                    
                # only the nearest intersection of each ray counts; the walls
                # behind it are in shadow
                d_hitpoints_squared = np.sum((hitpoints-pos)**2, axis=2)
                
                d_argmin = np.argmin(d_hitpoints_squared, axis=1)
                
                # nearest hit point of each ray
                hitpoints = np.take_along_axis(hitpoints, d_argmin[:,None,None], axis=1)[:,0]

                mask = np.all(hitpoints==np.inf, axis=-1)
                hitpoints = hitpoints[~mask]
                hitpoints = np.unique(hitpoints, axis=0)
                
                # visibility polygon: hit points sorted counterclockwise
                angles2 = np.arctan2(hitpoints[:,1]-pos[1], hitpoints[:,0]-pos[0])
                angles_idx = np.argsort(angles2)
                hitpoints = hitpoints[angles_idx]
                
                vision_poly = Polygon(hitpoints)
                # drawn on the grid with its corners at the nearest grid
                # elements, so the LOS map is approximate along shadow edges
                idx_x, idx_y = self.poly_to_poly_idx(vision_poly)
                rr, cc = skimage.draw.polygon(idx_x, idx_y)
                shadow[rr,cc,lrp] = 1

            vision_polys.append(vision_poly)

        # a map with a random offset differs from call to call: not reused
        if not moved:
            LRP_Placement._shadow_memo = (self, copy(self.pos[:2]),
                                          shadow, vision_polys)

        return shadow, vision_polys
    
    def place_LRPs(self, N_LRPs, boundary='buffer', replace = False):
        '''Returns N_LRPs random LRP positions, uniformly distributed over the
        grid elements of the region and continuous within them.

        Parameters
        ----------
        N_LRPs : int
            Number of LRPs.
        boundary : str
            Region: 'buffer' for room_poly (LRPs), 'walls' for the whole room
            (used to place the AMCL particles).
        replace : bool
            If True, a grid element can be drawn more than once.

        Returns
        -------
        lrp_placement : np.ndarray
            LRP positions and types with rows x, y, z, type, shape (4, N_LRPs).
        '''
        if boundary == 'buffer':
            valid_idxs = np.where(self.room_grid_boolean_lrps.flatten())[0]
            
        elif boundary == 'walls':
            valid_idxs = np.where(self.room_grid_boolean.flatten())[0]
        
        else:
            raise ValueError('Enter a valid boundary argument')
            
        # grid elements drawn with equal probability
        drawn_idxs = np.random.choice(valid_idxs, size=N_LRPs, replace=replace)
        
        if boundary == 'buffer':
            xidxs, yidxs = np.unravel_index(drawn_idxs, self.room_grid_boolean_lrps.shape)
            
        elif boundary == 'walls':
            xidxs, yidxs = np.unravel_index(drawn_idxs, self.room_grid_boolean.shape)
        
        x_pos = self.x_grid[xidxs]
        y_pos = self.y_grid[yidxs]
        
        # continuous offset in [-grid_res/2, grid_res/2] from the grid element
        # centers
        x_cont = np.random.uniform(-self.grid_res/2, self.grid_res/2, 
                                    len(x_pos))
        y_cont = np.random.uniform(-self.grid_res/2, self.grid_res/2, 
                                    len(y_pos))
        
        x_pos = x_pos + x_cont
        y_pos = y_pos + y_cont

        z_pos = np.random.uniform(low = np.min((self.min_z, self.max_z - 
                                                self.min_dist_wall_LRP)), 
                                  high = self.max_z - self.min_dist_wall_LRP,
                                  size = (N_LRPs))
                    
        # rows x, y, z, type; the types are assigned in turn
        lrp_placement = np.vstack((x_pos, y_pos, z_pos))
        lrp_label = np.arange(0, lrp_placement.shape[-1]) % self.N_LRP_types
        lrp_label = lrp_label[None,:]
        lrp_placement = np.r_[lrp_placement, lrp_label]      
        
        return lrp_placement 
 
    def random_placement(self, N_LRPs, phys_models = True,
                         max_boundary_opt_tries = 30):
        '''Draws random placements with N_LRPs LRPs until one is feasible and
        stores it in self.pos.

        Feasible: enough LRPs are visible from all grid elements and the LRPs
        keep their minimum distance. Raises a ValueError if no feasible
        placement is found in 100000 draws.

        Parameters
        ----------
        N_LRPs : int
            Number of LRPs in the room.
        phys_models : bool
            If False, the feasibility is not checked.
        max_boundary_opt_tries : int
            Maximum number of iterations of the boundary condition routine
            (gravitational and magnetic model) that repairs an infeasible
            draw. With 1, no draw is repaired: an infeasible draw is discarded
            and drawn again, which gives the feasible random placements of the
            random baseline.
        '''
        self.min_dist_lrps_violation = True
        
        max_placement_tries = 100000
        for placement_tries in range(max_placement_tries):

            self.pos = self.place_LRPs(N_LRPs)
       
            # the boundary condition routine repairs infeasible draws: feasible
            # placements are found faster, also with a low number of LRPs
            for _ in range(max_boundary_opt_tries):
                if phys_models:
                    feasible = self.boundary_step()
                else:
                    self.min_dist_lrps_violation = False
                    self.min_lrp_violation = False
                    feasible = not self.room_boundary()
                if feasible:
                    break
            if feasible:
                break
                
        # no feasible placement found
        if self.min_lrp_violation:
            raise ValueError('Couldn\'t find a placement that fulfills the specified'+
                      ' minimum number of '+str(self.min_vis_LRPs)+' visible LRPs from all points. '+
                      'Please try again '+ 'with a higher number of LRPs')
        if self.min_dist_lrps_violation:
            raise ValueError('Couldn\'t find a placement that fulfills the specified'+
                      ' minimum distance of '+str(self.min_dist_lrps)+' m between LRPs. '+
                      'Please try again '+ 'with a lower number of LRPs.')    
         
        # Room violations need no check, since room_boundary() repairs them in
        # the last step. Feasible: self.pos with rows x, y, z, type, shape
        # (4, N_LRPs).

    def plot_cones(self, close_plots=False):
        '''Plots the cone of one grid element in 3D with the detected
        (visible) and undetected LRPs.

        Parameters
        ----------
        close_plots : bool
            If True, close all open plots before plotting.
        '''
    
        if close_plots:
            plt.close('all')
    
        assert hasattr(self, 'pos'), \
            'Initialize a LRP placement first!'
    
        visible_LRPs = self.visible_lrps()[1]
    
        # grid element of the cone, as in the paper figure; in a room with a
        # smaller grid, the middle of the grid
        n_x, n_y = visible_LRPs.shape[:2]
        max_idx = (40, 40) if min(n_x, n_y) > 40 else (n_x // 2, n_y // 2)
    
        # setup plot
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
    
        x_scale = 1
        y_scale = 1
        z_scale = .7
    
        scale = np.diag([x_scale, y_scale, z_scale, 1.0])
        scale = scale * (1.0 / scale.max())
        scale[3, 3] = 1.0
    
        def short_proj():
            return np.dot(Axes3D.get_proj(ax), scale)
    
        ax.get_proj = short_proj
    
        ax.set_box_aspect([1, 1, 0.5])
    
        # cone transparency
        surface_alpha = 0.4
    
        # cone geometry
        radi = self.max_r
        height = self.max_z - self.amr_z
    
        # cone vertex: the selected grid element
        x0_max = self.xx_grid[max_idx[0]][0][0]
        y0_max = self.yy_grid[0][max_idx[1]][0]
        z0_max = self.amr_z
    
        # polar coordinates
        theta = np.linspace(0, 2*np.pi, 100)
        r = np.linspace(0, radi, 100)
    
        T, R = np.meshgrid(theta, r)
    
        # cone surface
        X_max = R * np.cos(T) + x0_max
        Y_max = R * np.sin(T) + y0_max
    
        Z_max = (
            np.sqrt(
                (X_max - x0_max)**2 +
                (Y_max - y0_max)**2
            ) / (radi / height)
        ) + z0_max
    
        # plot cone
        if self.beamwidth < np.pi/2:
    
            ax.plot_surface(
                X_max,
                Y_max,
                Z_max,
                cmap=plt.cm.Blues,
                alpha=surface_alpha,
                linewidth=0,
                antialiased=True
            )
    
            ax.set_xlim(self.min_x-1, self.max_x+1)
            ax.set_ylim(self.min_y-1, self.max_y+1)
    
        # tick labels: only every fifth
        for index, label in enumerate(ax.xaxis.get_ticklabels()):
            if index != 0 and index % 5 != 0:
                label.set_visible(False)
    
        for index, label in enumerate(ax.yaxis.get_ticklabels()):
            if index != 0 and index % 5 != 0:
                label.set_visible(False)
    
        # visible LRPs
        vis_LRPs_max = np.where(
            visible_LRPs[max_idx[0], max_idx[1]]
        )
    
        # detected LRPs
        ax.scatter(
            xs=self.pos[0][vis_LRPs_max],
            ys=self.pos[1][vis_LRPs_max],
            zs=self.pos[2][vis_LRPs_max],
            color='darkgreen',
            marker='o',
            label='detected LRPs'
        )
    
        # rays to the detected LRPs
        ax.quiver(
            x0_max,
            y0_max,
            z0_max,
            self.pos[0][vis_LRPs_max] - x0_max,
            self.pos[1][vis_LRPs_max] - y0_max,
            self.pos[2][vis_LRPs_max] - z0_max,
            color='darkgreen'
        )
    
        # cone angle alpha (yz-plane, negative y direction)
        if self.beamwidth < np.pi/2:
    
            # half-angle between the vertical axis and the cone surface
            cone_angle = np.arctan2(radi, height)
    
            # vertical reference line: full cone height
            ax.plot(
                [x0_max, x0_max],
                [y0_max, y0_max],
                [z0_max, z0_max + height],
                color='black',
                linewidth=2.0
            )
    
            # slanted reference line: full cone radius in negative y
            ax.plot(
                [x0_max, x0_max],
                [y0_max, y0_max - radi],
                [z0_max, z0_max + height],
                color='black',
                linewidth=2.0
            )
    
            # circular arc centered at the cone vertex
            arc_radius = 0.2 * min(radi, height)
            theta_arc = np.linspace(0, cone_angle, 100)
    
            x_arc = np.full_like(theta_arc, x0_max)
            y_arc = y0_max - arc_radius * np.sin(theta_arc)
            z_arc = z0_max + arc_radius * np.cos(theta_arc)
    
            ax.plot(
                x_arc,
                y_arc,
                z_arc,
                color='black',
                linewidth=2.5
            )
    
            # alpha label along the angle bisector
            label_radius = 1.3 * arc_radius
    
            ax.text(
                x0_max,
                y0_max - label_radius * np.sin(cone_angle / 2),
                z0_max + label_radius * np.cos(cone_angle / 2),
                r'$\alpha$',
                fontsize=24,
                color='black',
                ha='center',
                va='center',
                bbox=dict(
                    facecolor='white',
                    edgecolor='none',
                    alpha=0.9,
                    pad=3
                )
            )
    
        # undetected LRPs
        vis_LRPs = vis_LRPs_max[0]
    
        remaining_idx = np.delete(
            np.arange(self.pos.shape[1]),
            vis_LRPs
        )
    
        fs = 14
    
        ax.scatter(
            xs=self.pos[0][remaining_idx],
            ys=self.pos[1][remaining_idx],
            zs=self.pos[2][remaining_idx],
            color='darkred',
            label='undetected LRPs',
            marker='o'
        )
    
        # room walls (at the AMR height)
        ax.plot(
            self.room_poly_walls.exterior.xy[0],
            self.room_poly_walls.exterior.xy[1],
            np.full(
                len(self.room_poly_walls.exterior.xy[0]),
                self.amr_z
            ),
            color='black'
        )
    
        # room floor
        z = np.zeros(
            len(self.room_poly_walls.exterior.xy[0])
        )
    
        ax.plot(
            self.room_poly_walls.exterior.xy[0],
            self.room_poly_walls.exterior.xy[1],
            z,
            color='black',
            linewidth=0.5
        )
    
        # axis settings
        ax.tick_params(axis='both', labelsize=fs)
    
        ax.set_xticks(
            np.arange(self.min_x, self.max_x+2, 2)
        )
    
        ax.set_yticks(
            np.arange(self.min_y, self.max_y+2, 2)
        )
    
        ax.set_zticks(
            np.arange(0, self.max_z, 2)
        )
    
        ax.set_xlabel('X (m)', fontsize=fs)
        ax.set_ylabel('Y (m)', fontsize=fs)
        ax.set_zlabel('Z (m)', fontsize=fs)
    
        plt.tight_layout()

        
    # adapted code from
    # https://stackoverflow.com/questions/59602529/best-algorithm-to-find-a-region-of-the-same-values
    def region_growing(self, x, y, array, value):
        '''Returns the connected region of grid elements around (x, y) with
        the same value (8-neighborhood, inside the room).

        Parameters
        ----------
        x : int
            x index of the seed grid element.
        y : int
            y index of the seed grid element.
        array : np.ndarray
            2D int array, shape (x_grids, y_grids).
        value : int
            The value at array[x, y].

        Returns
        -------
        region : list
            (x, y) grid indices of the region.
        '''
        region = [(x,y),]
        seeds = [(x,y),]
        visited = {(x,y):True}
        x_grids, y_grids = array.shape
        while seeds:

            seed = seeds.pop()
            x, y = seed[0], seed[1]
            
            for k in range(max(x-1,0), min(x+2, x_grids)):
                for l in range(max(y-1,0), min(y+2, y_grids)):
                    point = (k,l)
                    if point in visited:
                        continue
                    visited[point] = True
                    if array[k,l] == value and self.room_grid_boolean[k,l]:
                        region.append(point)
                        seeds.append(point)
        return region
    
    def objectives(self):
        '''Objectives of the placement: f1, the 95th percentile of the f1 map
        (top_k_hamming), and f2, the mean HDOP inside the room.'''
        f1 = np.percentile(self.top_k_hamming(), 95)
        f2 = np.mean(self.calc_hdop()[self.room_grid_boolean])
        return f1, f2

    def top_k_hamming(self):
        '''Returns the f1 map: for each grid element inside the room, the
        reciprocal of the mean Hamming distance of its binary fingerprint to
        the 20 most similar fingerprints of the other grid elements.

        The binary fingerprint includes all visible LRPs: each range falls
        into a range bin of width range_res from min_r to max_r, like the FFT
        bins of a range profile. LRPs in the same bin count once, which models
        the ambiguity realistically (unlike a histogram), and binary
        fingerprints are fast to compare. Only the most similar fingerprints
        count, since this is faster and the worst case matters most for
        localization. The objective f1 is the 95th percentile of the map.

        Returns
        -------
        hamming_means : np.ndarray
            f1 map, shape (K,), for the K grid elements inside the room in the
            order of compute_xr().
        '''
    
        # range bins of the binary fingerprint: from min_r, the height of the
        # LRPs above the radar, to max_r at the cone edge
        x,r = self.compute_xr()
        min_r = self.max_z - self.min_dist_wall_LRP - self.amr_z
        max_r = (self.max_z - self.min_dist_wall_LRP - self.amr_z) / np.cos(self.beamwidth)
        bins = np.arange(min_r, max_r + self.range_res,  self.range_res)
           
        # faiss needs uint8, not boolean
        binary_hist = np.zeros((len(r), len(bins)), dtype = np.uint8)
        bins_idx = np.digitize(r, bins)
        
        # binary fingerprint of each grid element
        rows = np.repeat(np.arange(r.shape[0]), r.shape[1])
        binary_hist[rows, bins_idx.ravel()] = 1
        # drop bin 0: everything below min_r, incl. the zero ranges of the
        # invisible LRPs
        binary_hist = binary_hist[:,1:]
        
        # one bit per range bin, zero-padded to full 8-byte words, which faiss
        # compares fastest
        codes = np.packbits(binary_hist, axis = 1)
        codes = np.pad(codes, ((0, 0), (0, -codes.shape[1] % 8)))

        # faiss binary index; its dimension is in bits, not bytes
        index = faiss.IndexBinaryFlat(codes.shape[1]*8)
        # all queries in one batch
        index.query_batch_size = len(codes)
        index.add(codes)

        # exact search of the 21 nearest neighbors: the fingerprint itself and
        # the 20 most similar ones
        top_k = 21
        distances, indices = index.search(codes, top_k)
        # the first distance is 0 (the fingerprint itself or an identical one)
        distances = distances[:,1:]
        
        # mean over the 20 most similar fingerprints
        hamming_means = np.mean(distances, axis=-1)
        
        # a lower Hamming distance is worse: 1/distance is minimized (easier
        # to plot than -distance; the PSO is scale invariant)
        hamming_means = 1 / hamming_means
        
        return hamming_means
    
    
    
    def boundary_step(self):
        '''One iteration of the boundary condition routine; returns True if
        the placement was feasible before it (then no LRP is moved).
        '''
        # gravitational model (hard-coded random scaling): pulls LRPs towards
        # the regions with too few visible LRPs
        gravitational_pull = self.gravitational_model(np.random.uniform(.2, .5))
        
        # magnetic model (hard-coded random scaling): pushes the LRPs apart
        # to keep their minimum distance
        mag_vectors = self.magnetic_model(np.random.uniform(.5, 5.))
        
        if self.min_lrp_violation:
            self.pos[:2] += gravitational_pull
        if self.min_dist_lrps_violation:
            self.pos[:2] += mag_vectors
            
        room_violation = self.room_boundary()
        
        return not (self.min_lrp_violation or self.min_dist_lrps_violation
                    or room_violation)
    
    def room_boundary(self):
        '''Moves the LRPs outside the region of the LRPs (self.room_poly) to a
        point just inside its boundary.

        Returns
        -------
        room_violation : bool
            True if an LRP was outside.
        '''
        room_violation = False
        for lrp in range(self.pos.shape[1]):
            point = Point(self.pos[:2, lrp])
            
            if not (self.room_poly.contains(point) or \
                 self.room_poly.exterior.contains(point)):
                room_violation = True
                # nearest point 1 nm inside the boundary of room_poly: a
                # point on the boundary itself can fail the test above (float
                # precision), and such an LRP is invisible in the shadow map
                nearest_poly_point = nearest_points(self.room_poly_inner, point)[0]
                x, y = nearest_poly_point.x, nearest_poly_point.y
                
                # a tiny step further inside, in proportion to the overshoot:
                # LRPs that left near the same corner get different positions
                # (the magnet model cannot separate coincident LRPs)
                eps = 1e-8
                self.pos[0, lrp] = (1. + eps)*x - eps*self.pos[0, lrp]
                self.pos[1, lrp] = (1. + eps)*y - eps*self.pos[1, lrp]
        
        return room_violation
        
    def gravitational_model(self, scaling = .1):
        '''Returns the pull of the LRPs towards the regions with too few
        visible LRPs; sets self.min_lrp_violation.

        The regions with fewer than min_vis_LRPs visible LRPs are clustered
        (cluster_nvis_lrps()). Each LRP is pulled towards the nearest cluster
        center with the velocity scaling * (center - LRP) / r, where r is the
        distance to the center. Differences to gravitation
        F = G m1 m2 / r^2: the cluster sizes (masses) are ignored, only the
        nearest center pulls, and the difference vector is divided by r
        instead of r^2 (with r^2, distant LRPs barely move and close LRPs
        move too fast).

        Parameters
        ----------
        scaling : float
            Magnitude of the pull (the gravitational constant G).

        Returns
        -------
        gravitational_pull : np.ndarray
            Velocity of each LRP, shape (2, N_LRPs); without violation, zeros
            of shape (0, 2, N_LRPs).
        '''
        eps = 1e-8
            
        # cluster centers of the regions with too few visible LRPs
        cluster_centers = np.array(self.cluster_nvis_lrps())
        
        if len(cluster_centers) == 0:
            self.min_lrp_violation = False
            return np.zeros((0,) + self.pos[:2].shape)
        
        self.min_lrp_violation = True
        
        # distances of the LRPs to the cluster centers, shape
        # (N_clusters, 1, N_LRPs)
        r = (np.sum((self.pos[None, :2] - cluster_centers[:, :, None])**2, 
                      axis=1)**.5 + eps)[:, None, :]
        
        gravitational_pull = scaling * \
            (cluster_centers[:, :, None] - self.pos[None, :2]) / r
                           
        # pull towards the nearest center only
        closest_centers = np.argmin(r, axis = 0)
        
        return np.take_along_axis(gravitational_pull, closest_centers[None], 
                                  axis = 0)[0]

    def magnetic_model(self, scaling = .01, max_v = 2.):
        '''Returns the push of the LRPs away from each other that keeps their
        minimum distance; sets self.min_dist_lrps_violation.

        The LRPs repel each other like magnets of the same polarity, with
        three differences to the physical model: only LRPs closer than 3 m
        interact, the difference vectors are scaled with 1/r^2 (to be
        balanced with the gravitational model), and the velocity is bounded
        to max_v. Run for enough iterations, the model distributes the LRPs
        evenly over the room.

        Parameters
        ----------
        scaling : float
            Scale of the push.
        max_v : float
            Maximum absolute velocity.

        Returns
        -------
        mag_vectors : np.ndarray
            Velocity of each LRP, shape (2, N_LRPs); without violation, zeros
            of shape (2, N_LRPs, N_LRPs).
        '''
        eps = 1e-12
        mag_violation = True
        
        # difference vectors pos_i - pos_j, shape (2, N_LRPs, N_LRPs)
        directions = (self.pos[:2, :, None] -  self.pos[:2, None, :])
        
        ranges = np.sqrt(np.sum(directions**2, axis = 0))
        
        # only LRPs closer than 3 m interact (far more than a minimum distance
        # such as 0.5 m)
        ranges[ranges >= 3.] = np.inf
        
        # violation: a pair closer than min_dist_lrps (the N zero distances of
        # the LRPs to themselves do not count)
        if np.sum(ranges < self.min_dist_lrps) <= self.pos.shape[-1]:
            mag_violation = False
            mag_vectors = np.zeros(directions.shape)
        else:         
            # difference vectors / r^2
            mag_vectors = directions / (ranges**2. + eps)
            mag_vectors = np.nan_to_num(mag_vectors)
            mag_vectors = scaling * np.mean(mag_vectors,  axis = 2)

            abs_vel = np.sqrt(np.sum(mag_vectors**2, axis = 0))
            abs_vel_idx = abs_vel >  max_v
            # bounding to max_v
            mag_vectors[:, abs_vel_idx] = mag_vectors[:, abs_vel_idx] *  max_v / \
                (abs_vel[abs_vel_idx] + eps)
                    
        self.min_dist_lrps_violation = mag_violation
        
        return mag_vectors
    
    def calc_hdop(self):
        '''Returns the HDOP map (f2 map), shape (x_grids, y_grids).

        It is zero outside the room; if the FIM of a grid element is
        singular, it is inf everywhere. The objective f2 is the mean HDOP
        inside the room.
        '''

        r, vis_LRPs, theta, pos_diff_norm = self.visible_lrps()
        
        # 2D AMR position: horizontal components of the unit vectors
        pos_diff_norm = pos_diff_norm[:,:,:,:2] 
        
        pos_diff_norm = np.multiply(pos_diff_norm, vis_LRPs[:,:,:, None])
    
        # FIM = H^T H / range_res^2, so HDOP = sqrt(tr(CRB)) / range_res; it is
        # singular (rank < 2) with fewer than 2 visible LRPs
        fisher_info =  np.matmul(
            np.transpose(pos_diff_norm, (0,1,3,2)), pos_diff_norm) / self.range_res**2
        
        fisher_info = fisher_info[self.room_grid_boolean]
        
        hdop = np.zeros(vis_LRPs.shape[:2]) 
        if np.any(np.linalg.matrix_rank(fisher_info)<2):
            hdop[:] = np.inf
        else:
            crb = np.linalg.inv(fisher_info)
            hdop_valid = np.sqrt(crb[:,0,0] + crb[:,1,1]) / self.range_res
            
            hdop[(np.where(self.room_grid_boolean)[0],) + (np.where(self.room_grid_boolean)[1],)] \
                = hdop_valid
            
        return hdop
    
    def plot_hdop(self, min_val = 0, max_val=3, tick_step = 5, cbarsteps =7):
        '''Plots the f2 map of calc_hdop().'''
        hdop = self.calc_hdop()
        # zero outside the room: shown white, the color below min_val
        hdop[hdop==0] = -1
        self.plot_map(hdop, 'HDOP map', 'HDOP', min_val, max_val, tick_step,
                      cbarsteps)

    def plot_hamming(self, min_val = 0, max_val=3, tick_step = 5, cbarsteps = 7):
        '''Plots the f1 map of top_k_hamming().'''

        # zero outside the room; top_k_hamming() returns the grid elements
        # inside the room in the order of room_grid_boolean (row-major)
        hamming_map = np.zeros(self.room_grid_boolean.shape)
        hamming_map[self.room_grid_boolean] = self.top_k_hamming()
        self.plot_map(hamming_map, 'Hamming distance map', 'Hamming', min_val,
                      max_val, tick_step, cbarsteps)

    def plot_map(self, values, title, label, min_val, max_val, tick_step,
                 cbarsteps):
        '''Plots a map over the grid (f1 or f2 map) with the walls and LRPs.'''
        fs = 60
        plt.rc('axes', linewidth=2)
        fig, ax = plt.subplots(figsize=(12,9))
        ax.set_title(title, fontsize=fs, fontweight = 'bold', pad=35)
        ax.tick_params(width=2, length=12, pad=15)
        plt.tick_params(axis='both', labelsize=fs)
        ax.set_xlabel('X (m)',  fontsize=fs, labelpad=15)
        ax.set_ylabel('Y (m)',  fontsize=fs, labelpad=15)

        # turbo with white at the bottom, for the grid elements outside the
        # room
        cmap = LinearSegmentedColormap.from_list(
            '', ['white', *plt.cm.turbo(np.linspace(0, 1, 256))])

        im = ax.pcolormesh(self.x_grid, self.y_grid, values.T, cmap = cmap,
                           vmin=min_val, vmax=max_val)
        cb1 = plt.colorbar(im, ax=ax, fraction = .0485, pad = 0.1,
                           boundaries = np.linspace(min_val,max_val,100),
                           ticks = np.linspace(min_val, max_val, cbarsteps),
                           cmap = cmap)
        cb1.set_label(label, size=fs-10, labelpad = 20)
        cb1.ax.tick_params(labelsize=fs, width=2, length=12, pad=15)

        ax.plot(self.room_poly.exterior.xy[0], 
                self.room_poly.exterior.xy[1], color = 'black', linewidth = 6.)
        ax.plot(self.room_poly_walls.exterior.xy[0], 
                self.room_poly_walls.exterior.xy[1], color = 'black', linewidth = 6.)
        
        ax.set_xticks(ticks = np.arange(0, self.max_x+1, tick_step))
        ax.set_yticks(ticks = np.arange(0, self.max_y+1, tick_step))
        ax.scatter(x=self.pos[0], y=self.pos[1], color='black', linewidths = 10)
        ax.axis("equal")
        plt.tight_layout()
        
    def cluster_nvis_lrps(self):
        '''Clusters the regions with fewer than min_vis_LRPs visible LRPs and
        returns their centers.

        A region is a connected set of grid elements with the same number of
        visible LRPs.

        Returns
        -------
        cluster_centers : list
            (x, y) center of each region (m).
        '''
         
        visible_lrps_num = np.sum(self.visible_lrps()[1], axis = -1)
        
        # grid elements outside the room never violate
        visible_lrps_num[np.logical_not(self.room_grid_boolean)] = 100
        
        cluster_centers = []
      
        # grid elements with too few visible LRPs that are in no region yet
        todo = visible_lrps_num < self.min_vis_LRPs
        while todo.any():
            # the first of them (row-major order)
            x, y = np.unravel_index(np.argmax(todo), todo.shape)
            
            # connected grid elements with the same number of visible LRPs
            region = self.region_growing(x, y, visible_lrps_num, 
                                         visible_lrps_num[x, y])
            rows, cols = np.array(region).T
            todo[rows, cols] = False
            
            # center of the region (m)
            region = np.stack((self.x_grid[rows], self.y_grid[cols]))
            cluster_centers.append(np.mean(region, axis=1))

        return cluster_centers
    
    def compute_xr(self):
        '''Returns the grid elements inside the room and their ideal ranges
        to all LRPs.

        Returns
        -------
        x_samples : np.ndarray
            (x, y) of the grid elements inside the room (m), shape (K, 2), in
            the order of np.where(self.room_grid_boolean).
        r_samples : np.ndarray
            True ranges (not rounded) to all LRPs, 0 if an LRP is not
            visible, shape (K, N_LRPs).
        '''
        
        r, vis_LRPs = self.visible_lrps()[:2]
        
        # invisible LRPs have range 0; the ranges are not rounded
        # (top_k_hamming() sorts them into range bins)
        vis_ranges = r * vis_LRPs
        
        valid_x_idxs, valid_y_idxs = np.where(self.room_grid_boolean)
        
        x_samples = np.c_[self.x_grid[valid_x_idxs], self.y_grid[valid_y_idxs]]
        r_samples = vis_ranges[valid_x_idxs, valid_y_idxs]
        
        return x_samples, r_samples


    def plot_detectability_map(self, max_lrps = None, cbar_tick_step = 1,
                               tick_step = 5):
        """Plots the number of detectable LRPs at each AMR position together
        with the LRP positions.

        Parameters
        ----------
        max_lrps : int
            Upper end of the color scale. Default: the number of LRPs.
        cbar_tick_step : int
            Step of the colorbar ticks.
        tick_step : int
            Step of the x- and y-ticks (m).

        Returns
        -------
        fig, im, lrp_pos_plot :
            The figure, the color mesh and the scatter plot of the LRPs.
        """
        # number of detectable LRPs at each AMR position (0 outside the room)
        _, r_samples = self.compute_xr()
        detect_map = np.zeros(self.room_grid_boolean.shape)
        detect_map[self.room_grid_boolean] = np.sum(r_samples != 0, axis = 1)

        if max_lrps is None:
            max_lrps = r_samples.shape[1]

        fs = 60
        plt.rc('axes', linewidth=2)
        fig, ax = plt.subplots(figsize=(12,9))
        ax.set_title('Detectability map', fontsize=fs, fontweight = 'normal', pad = 20)
        ax.set_aspect('equal', adjustable='box')

        plt.tick_params(axis='both', labelsize=fs)
        ax.set_xlabel('X (m)',  fontsize=fs)
        ax.set_ylabel('Y (m)',  fontsize=fs)
        ax.set_xticks(ticks = np.arange(0, self.max_x+1, tick_step))
        ax.set_yticks(ticks = np.arange(0, self.max_y+1, tick_step))

        cmap = LinearSegmentedColormap.from_list('', ['white',
                                                      *plt.cm.turbo(np.arange(1, 256, 3))])
        im = ax.pcolormesh(self.x_grid, self.y_grid, detect_map.T, cmap = cmap,
                           vmin=0, vmax=max_lrps)
        bounds = np.arange(-.5, max_lrps + 1.5, 1)
        cb1 = plt.colorbar(im, ax=ax, fraction = .0485, pad = 0.05,
                           boundaries = bounds,
                           ticks = np.arange(0, max_lrps + 1, cbar_tick_step))
        cb1.set_label('No. of detectable refs', size=fs-10, labelpad = 20)
        cb1.ax.tick_params(labelsize=fs, pad=20)

        ax.plot(self.room_poly.exterior.xy[0],
                self.room_poly.exterior.xy[1], color = 'black', linewidth = 6.)
        ax.plot(self.room_poly_walls.exterior.xy[0],
                self.room_poly_walls.exterior.xy[1], color = 'black', linewidth = 6.)

        lrp_pos_plot = ax.scatter(x=self.pos[0], y=self.pos[1],
                                  color='black', linewidths = 10)
        ax.tick_params(axis='both', pad=20)
        ax.axis("equal")
        plt.tight_layout()

        return fig, im, lrp_pos_plot


if __name__ == '__main__':
    # Example: a random LRP placement in the small room of the papers, its
    # objectives and their maps.
    room_coords = [(0.0, 0.0), (3.0, 0.0), (3.0, 4.0), (0.0, 4.0), (0.0, 0.0)]
    room_height = 2.5                        # m

    placement = LRP_Placement(
        min_z = room_height, max_z = room_height,
        amr_z = .336,                        # radar height on the AMR (m)
        room_coords = room_coords,
        beamwidth = 65. / 360 * 2*np.pi,     # half-opening angle of the cone (rad)
        range_res = 0.075,                   # range bin of the fingerprints (m)
        grid_res = 0.1,                      # grid of the AMR positions (m)
        min_vis_LRPs = 4,                    # visible LRPs required everywhere
        min_dist_wall_LRP = .5,              # LRPs: distance to the ceiling (m)
        min_dist_wall_amr = .5,              # LRPs: distance to the walls (m)
        N_LRP_types = 1,
        min_dist_lrps = .5)                  # minimum distance between LRPs (m)
    placement.random_placement(6)
    # the LRP positions can also be set directly: placement.pos, an array
    # with the rows x, y, z, type

    f1, f2 = placement.objectives()
    print(f'{placement.pos.shape[1]} LRPs: f1 = {f1:.4f}, f2 = {f2:.4f}')

    placement.plot_hamming(min_val = 0.1, max_val = .5, tick_step = 1, cbarsteps = 5)
    placement.plot_hdop(min_val = 0.8, max_val = 1.8, tick_step = 1, cbarsteps = 5)
    placement.plot_detectability_map(tick_step = 1)
    plt.show()
