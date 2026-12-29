"""Particle Swarm Optimization (PSO) for the LRP placement.

MOVNDPSO is the multi-objective PSO with a variable number of LRPs of the
paper (RadarLRP - Part II). paper_params() returns the settings of the
optimization runs and of the random baselines of the paper, the __main__ block
starts one.
"""
import argparse
import os
import sys
import time
import pickle
# copying to not overwrite objects (e.g. particle positions in particles)
from copy import deepcopy as copy

import numpy as np
import scipy.optimize
from tqdm import tqdm

import matplotlib as mpl
import matplotlib.pyplot as plt
mpl.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams["font.family"] = "Times New Roman"
mpl.rcParams['mathtext.rm'] = "Times New Roman"
mpl.rcParams['mathtext.it'] = "Times New Roman:italic"
mpl.rcParams['mathtext.bf'] = "Times New Roman:bold"

from indoor_positioning.amcl.helpers import placement_params
from indoor_positioning.compat import load_pickle
from indoor_positioning.config import DATA_DIR
from indoor_positioning.placement_opt.archives import EpsilonArchive, \
    LeaderArchive, PbestArchive
from indoor_positioning.placement_sim.lrp_placement import LRP_Placement


class Particle(LRP_Placement):
    """A particle of the swarm, i.e., an LRP placement.

    LRP_Placement provides the LRP positions and their initialization, the
    fingerprints and thereby the objectives, and the plots.
    """
    def __init__(self, killswitch_counter = 30, **kwargs):
        '''
        Parameters
        ----------
        killswitch_counter : int
            All LRPs are mutated after this many iterations without a new
            pbest solution.
        **kwargs : dict
            Parameters of LRP_Placement.
        '''
        super().__init__(**kwargs)
        
        # pbest leader of the velocity update: LRP positions and types
        self.pbest = {'pos': None}
        
        self.vel = None
        
        # mutation counter: all LRPs are mutated after killswitch_counter
        # iterations without a new pbest solution
        self.killswitch_counter = killswitch_counter
        self.killswitch_count = 0
          
def best_solution(archive, objective_idx):
    '''Number of LRPs and objective values of the solution of an archive with
    the best value of one objective (the highest number of LRPs in a tie).'''
    eps_dims = np.sort(np.fromiter(archive.keys(), dtype=int))
    best_dim = eps_dims[-1]
    best_val = np.min(archive[best_dim]['val'][:,objective_idx])
    for dim in eps_dims:
        if np.min(archive[dim]['val'][:,objective_idx]) <= best_val:
            best_dim = dim
            best_val = np.min(archive[dim]['val'][:,objective_idx])
    best_idx = np.argmin(archive[best_dim]['val'][:,objective_idx])
    return best_dim, archive[best_dim]['val'][best_idx]


class MOVNDPSO():
    '''Multi-objective PSO with a variable number of LRPs, the optimizer of
    the paper: the multi-objective ideas of OMOPSO ("Improving PSO-Based
    Multi-objective Optimization Using Crowding, Mutation and ∈-Dominance")
    combined with the variable number of LRPs (VND) of VNDPSO, roughly based
    on DOI: 10.1080/0305215X.2017.1316845.

    The pbest set, the gbest set and the epsilon-archive hold solutions per
    number of LRPs.
    '''
    def __init__(self, n_particles, n_init_lrps, n_init_lrps_max,
                 max_abs_vel, iterations, boundary_timer, puni, scale,
                 objectives, pp0, ppb, pgb, pdo, epsilon, N_gbest, max_LRPs,
                 pup, prand, init_repair = True, seed = None, **kwargs):

        '''
        Parameters
        ----------
        n_particles : int
            Number of particles.
        n_init_lrps : int
            Lowest number of LRPs of a particle at the initialization; the
            number is drawn uniformly from n_init_lrps, ..., n_init_lrps_max.
        n_init_lrps_max : int
            Highest number of LRPs at the initialization.
        max_abs_vel : float
            Maximum absolute velocity of an LRP (distance per update).
        iterations : int
            Maximum number of PSO iterations.
        boundary_timer : int
            Maximum number of iterations of the boundary condition routine.
        puni : float
            Mutation probability of an LRP (decaying for 'non_uniform'), see
            mutation().
        scale : float
            Std of the random x and y velocities of new LRPs (mean 0). Some
            frameworks (e.g. jmetal) start with zero velocities (scale = 0),
            which reduces the exploration.
        objectives : list(str)
            Objectives, see eval_objective_fct().
        pp0 : float
            Probability to keep the number of LRPs.
        ppb : float
            Probability to mutate to the number of LRPs of pbest.
        pgb : float
            Probability to mutate to the number of LRPs of gbest.
        pdo : float
            Probability of a downmutation by 1 or 2 LRPs.
        epsilon : list
            Epsilon of each objective for the epsilon-archive.
        N_gbest : int
            Maximum number of gbest solutions per number of LRPs.
        max_LRPs : int
            Maximum number of LRPs of a particle (R_max), the limit of
            upmutations; not lower than n_init_lrps_max.
        pup : float
            Probability of an upmutation by 1 or 2 LRPs.
        prand : float
            Probability to mutate to a random number of LRPs of the gbest set.
        init_repair : boolean
            If False, infeasible random placements at the initialization are
            drawn again instead of repaired by the boundary condition routine
            (random baseline).
        seed : int
            Seed of numpy's random number generator, which draws all random
            numbers of the run. None: not set.
        **kwargs : dict
            Parameters of Particle (LRP_Placement).
        '''
        self.max_LRPs = max_LRPs
        self.pup = pup
        self.prand = prand

        # gbest set: non-dominated solutions per number of LRPs
        self.leader_archive = LeaderArchive(size = N_gbest)

        # epsilon-archive: the result of the optimization
        self.epsilon_archive = EpsilonArchive(epsilon)

        self.pp0 = pp0
        self.ppb = ppb
        self.pgb = pgb
        self.pdo = pdo

        self.seed = seed
        if seed is not None:
            np.random.seed(seed)

        start = time.time()
        
        # iterations done and stop flag, kept so that a saved run can continue
        self.iteration = 0
        self.stopped = False

        self.n_particles = n_particles
        self.n_init_lrps = n_init_lrps
        self.n_init_lrps_max = n_init_lrps_max
        assert n_init_lrps_max >= n_init_lrps, \
            'n_init_lrps_max has to be >= n_init_lrps'
        self.init_repair = init_repair
        self.max_abs_vel = max_abs_vel
        self.iterations = iterations
        self.boundary_timer = boundary_timer
        self.puni = puni
        self.scale = scale
        self.objectives = objectives
               
        # gbest leader of the velocity update, as Particle.pbest
        self.gbest = {'pos': None}
        
        self.particles = self.initialize_particles(n_lrps = self.n_init_lrps, 
                                                   **kwargs)
        
        # parameters of the velocity update, drawn at random to avoid
        # fine-tuning by hand as in [Sierra, M. R. and C. A. Coello Coello
        # (2005), “Improving PSO-based Multi-Objective Optimization using
        # Crowding, Mutation and ε-Dominance”, Evolutionary Multi-Criterion
        # Optimization, pp. 505-519]
        
        # inertia bounds
        self.w_low = .1
        self.w_high = .5
        
        # cognitive and social factors (C1 and C2 drawn from the same range)
        self.c_low = 1.5
        self.c_high = 2.
        
        # random factors (r1 and r2 also both drawn from the same range)
        self.r_low = 0.
        self.r_high = 1.
        
        # PSO iterations without improvement (stop condition)
        self.counter = 0

        # run time (s) of the initialization and of all iterations done,
        # summed over the calls of a continued run
        self.run_time = time.time() - start
    
    
    def update_particles(self, verbose = True, checkpoint = None):
        '''Runs the PSO optimization loop.

        The loop continues from self.iteration and ends after self.iterations
        iterations in total or at a stop condition, so a run saved by
        checkpoint continues with load_pso(..., restore_rng = True) as if it
        had not been interrupted.

        Parameters
        ----------
        verbose : bool
            If True, print the progress after each iteration.
        checkpoint : callable
            Called with the PSO instance after each iteration, e.g. to save
            it. None: no call.
        '''
        print('\nStart Optimizing')
        
        while self.iteration < self.iterations and not self.stopped:
            
            # iteration index, counted over all calls
            i = self.iteration
            start = time.time()

            # True if a gbest solution was dominated in this iteration (set in
            # update_pbest_gbest())
            self.improved = False
            
            for j in range(self.n_particles):
                particle = self.particles[j]
                                 
                # leader selection from the leader sets
                self.select_pbest_leader(particle)
                self.select_gbest_leader(particle)
                self.update_particle_velocity(particle)           
                self.update_particle_position(particle)
                # evaluation and update of the leader sets
                self.update_pbest_gbest(particle)
                # LRP-count mutation
                self.num_lrp_mutation(particle)
                
                # three sub-swarms: no mutation (maximum exploitation),
                # uniform mutation (more exploration) and non-uniform
                # mutation (more exploitation)
                if j < self.n_particles / 3:
                    self.mutation(particle, iteration = i, 
                                  mutation_type = 'no mutation')
                
                elif self.n_particles / 3 <= j < 2 * self.n_particles / 3:
                    self.mutation(particle, iteration = i, 
                                  mutation_type = 'uniform')
                else:
                    self.mutation(particle, iteration = i, 
                                  mutation_type = 'non_uniform')
            
            end = time.time()
            
            self.iteration += 1
                       
            # stop counter: iterations in which no solution dominated a
            # solution of the gbest set
            if self.improved:
                self.counter = 0
            else:
                self.counter += 1
                
            # solution with the best first objective
            best_dim, best_vals = best_solution(
                self.epsilon_archive.archive, 0)
            best_val = best_vals[0]

            if verbose:
                print('\niteration',i+1,'/',self.iterations )
                print('counter: ', self.counter)
                print('best dim: ', best_dim)
                print('best val: ', np.around(best_val, decimals = 6))
                print('iteration time:',np.around(np.mean(end-start),decimals=2),'s')
                    
            # ideal solution: stop (only valid for objectives in [0, inf))
            if best_val == 0.:
                self.stopped = True
            
            # converged: 50 iterations without improvement
            if self.counter == 50:
                self.stopped = True

            self.run_time += time.time() - start
                
            if checkpoint is not None:
                checkpoint(self)
                       
    def update_particle_velocity(self, particle):
        """Updates the particle velocity.

        Parameters
        ----------
        particle : Particle
            The particle to update.
        """
        w = np.random.uniform(low = self.w_low, high = self.w_high)
        
        c1 = np.random.uniform(low = self.c_low, high = self.c_high)
        c2 = np.random.uniform(low = self.c_low, high = self.c_high)
        
        r1 = np.random.uniform(low = self.r_low, high = self.r_high)
        r2 = np.random.uniform(low = self.r_low, high = self.r_high)
        
        # OMOPSO velocity update, extended to a variable number of LRPs
        particle.vel = w * particle.vel 
        
        # cognitive component (towards pbest), social component (towards gbest)
        particle.vel += c1 * r1 * self.leader_difference(
            particle, particle.pbest['pos'])
        particle.vel += c2 * r2 * self.leader_difference(
            particle, self.gbest['pos'])

        self.velocity_bounding(particle)
    
    def leader_difference(self, particle, leader_pos):
        '''Returns the differences between the LRPs of a leader (pbest or
        gbest) and the LRPs of the particle, shape (4, N_LRPs of the particle).

        Parameters
        ----------
        particle : Particle
            The particle whose velocity is computed.
        leader_pos : np.ndarray
            LRP positions and types of the leader, shape (4, N_LRPs of the
            leader).
        '''
        n_0 = particle.pos.shape[1]
        n_leader = leader_pos.shape[1]
        
        if n_leader < n_0:
            # the leader is filled up with random, artificial LRPs to the
            # number of LRPs of the particle
            leader_pos_arti = particle.place_LRPs(n_0 - n_leader)
            
            # labels of all LRPs
            lrp_label = (np.arange(0, n_0) % particle.N_LRP_types)[None,:]
            leader_pos = np.r_[np.c_[leader_pos[:3], leader_pos_arti[:3]],
                               lrp_label]
            
        # permutation-invariant velocity update: the LRPs of the leader are
        # matched to the LRPs of the particle
        leader_pos = self.get_matched_leader(particle, leader_pos)
            
        # a leader with more LRPs: only the assigned ones
        return leader_pos[:,:n_0] - particle.pos
    
    def get_matched_leader(self, particle, leader_pos):
        '''Returns the leader position (pbest or gbest) with its LRPs permuted
        so that each LRP of the particle moves towards a distinct, close LRP
        of the leader (assignment with the minimal mean distance).

        Parameters
        ----------
        particle : Particle
            The particle whose velocity is computed.
        leader_pos : np.ndarray
            LRP positions and types of the leader, shape (4, N_LRPs).

        Returns
        -------
        matched_pos : np.ndarray
            Permuted copy of leader_pos.
        '''
        # ToDo: remove the redundancy introduced with the mlat leader

        # with 'hdop' the LRPs are matched at random over all LRPs (mlat
        # leader) or per LRP type (fingerprinting leader: an LRP should not
        # follow an LRP of another type, which would give worse fingerprints);
        # without 'hdop' always per LRP type
        use_mlat_leader = ('hdop' in self.objectives
                           and np.random.choice((0, 1)))
        n_types = 1 if use_mlat_leader else particle.N_LRP_types

        for i in range(n_types):
                
            if n_types != 1:
                # LRPs of type i in the particle
                particle_pos = particle.pos[:3, particle.pos[3] == i]
            else:
                particle_pos = particle.pos[:3]
            
            matched_pos = copy(leader_pos)
            if n_types != 1:        
                leader_idxs = leader_pos[3] == i
            else:
                leader_idxs = np.ones(leader_pos.shape[1], dtype=bool)
            leader_pos_i = matched_pos[:3, leader_idxs]
  
            # distances between the leader LRPs (rows) and the particle LRPs
            r = np.sqrt(np.mean((leader_pos_i[:,:, None] - 
                                 particle_pos[:,None,:])**2, axis=0))
            
            # permutation with the minimal mean distance between assigned LRPs
            hungarian_perm = scipy.optimize.linear_sum_assignment(r.T)

            # Only LRPs of the same type are assigned to each other. This
            # suffices for the one LRP type of the RadarLRP papers; with more
            # types, optimal assignments would also need permutations of the
            # types, which are skipped.

            # leader with more LRPs than the particle: the columns beyond the
            # assigned LRPs are filled with leader LRP 0 (dropped in the
            # velocity update)
            n_leaders = np.sum(leader_idxs)
            n_assignments = len(hungarian_perm[1])
            
            perm = hungarian_perm[1]
            if n_assignments < n_leaders:
                perm = np.r_[hungarian_perm[1], 
                                          np.zeros(n_leaders - n_assignments, dtype=int)]           

            matched_pos[:3, leader_idxs] = \
                leader_pos_i[:, perm[:len(leader_idxs)]]
        
        return matched_pos
        
    def velocity_bounding(self, particle):
        '''Bounds the absolute velocity of each LRP by self.max_abs_vel.

        Parameters
        ----------
        particle : Particle
            The particle whose velocity is bounded.
        '''
        # the magnitude is bounded, not each component, so that the direction
        # is kept: the parameters are LRP coordinates with real velocities
        abs_vel = np.sqrt(np.sum(particle.vel**2, axis=0))
        abs_vel_idx = abs_vel > self.max_abs_vel
        
        particle.vel[:, abs_vel_idx] = particle.vel[:, abs_vel_idx] \
                * self.max_abs_vel / abs_vel[abs_vel_idx]
        
    def update_particle_position(self, particle):
        '''Moves the particle and applies the boundary condition routine.

        Parameters
        ----------
        particle : Particle
            The particle to update.
        '''
        particle.pos += particle.vel
        
        self.boundary_handling(particle)
           
    def boundary_handling(self, particle):
        '''Boundary condition routine: moves the LRPs with the gravitation and
        magnet models until the placement is feasible or self.boundary_timer
        iterations are done.

        Parameters
        ----------
        particle : Particle
            The particle to check and repair.
        '''
        feasible = False
        for _ in range(self.boundary_timer):
            feasible = particle.boundary_step()
            if feasible:
                break
            
        # the routine failed
        if not feasible:
            
            # upmutation if the particle has fewer LRPs than the lowest
            # number of LRPs in the gbest set, to avoid a long search with
            # too few LRPs for a feasible placement
            
            # lowest number of LRPs in the gbest set (it holds only feasible
            # solutions with finite objectives)
            dim = min(self.leader_archive.archive)

            # upmutation by 1 or 2 LRPs, at most self.max_LRPs
            if particle.pos.shape[-1] < dim:
                n_lrps = particle.pos.shape[-1] + np.random.randint(1,3)
                n_lrps = np.min((n_lrps, self.max_LRPs))
            
                add = n_lrps - particle.pos.shape[-1]
                self.upmutation(particle, add)   

            # the violation flags are from before the last moves and the
            # upmutation: check the placement that is evaluated
            particle.room_boundary()
            particle.gravitational_model(0.)
            particle.magnetic_model(0.)

    def mutation(self, particle, iteration, mutation_type = 'uniform'):
        '''Mutation: re-initializes LRPs of the particle at random positions
        with random velocities.

        The probability that an LRP is re-initialized is self.puni for
        mutation_type 'uniform', decays exponentially with the iterations for
        'non_uniform', and is zero otherwise. All LRPs are re-initialized
        after particle.killswitch_counter iterations without a new pbest
        solution.

        Parameters
        ----------
        particle : Particle
            The particle to mutate.
        iteration : int
            The PSO iteration.
        mutation_type : str
            'uniform', 'non_uniform' or 'no mutation'.
        '''
        
        n_lrps = particle.pos.shape[-1]
        
        if mutation_type == 'uniform':
            mutation_mask = np.random.binomial(1, self.puni, size = n_lrps)
            
        elif mutation_type == 'non_uniform':
            # exponential decay (hand-tuned)
            p_mutation = self.puni * .99 ** iteration
            mutation_mask = np.random.binomial(1, p_mutation, size = n_lrps)
             
        else:
            mutation_mask = np.array([0.])
        
        if particle.killswitch_count == particle.killswitch_counter:
            mutation_mask = np.ones(n_lrps)
            particle.killswitch_count = 0         
            
        # a loop suffices: mostly 0 or 1 LRPs are mutated
        for lrp in mutation_mask.nonzero()[0]:
            
            lrp_pos = particle.place_LRPs(1)
                      
            # the LRP type (particle.pos[3]) is kept
            particle.pos[:3, lrp] = lrp_pos[:3,0]
            
            # random velocity of the new LRP
            particle.vel[0:2, lrp] = np.random.normal(
                loc = 0., scale = self.scale, size = 2)

    
    def initialize_particles(self, n_lrps, **kwargs):
        '''Initializes the swarm and the leaders.

        Parameters
        ----------
        n_lrps : int
            Lowest number of LRPs of a particle; the number is drawn uniformly
            from n_lrps, ..., self.n_init_lrps_max.
        **kwargs : dict
            Parameters of Particle.

        Returns
        -------
        particles : tuple
            The particles.
        '''
        particles = tuple()
        
        print("Initializing Particles")
        for i in tqdm(range(self.n_particles)):
            
            particle = Particle(**kwargs)
            
            # random placement; number of LRPs: uniformly from n_lrps, ...,
            # n_init_lrps_max
            n_lrps_rand = np.random.randint(n_lrps, self.n_init_lrps_max + 1)
            particle.random_placement(
                n_lrps_rand,
                max_boundary_opt_tries = 30 if self.init_repair else 1)

            # initial velocity
            particle.vel = np.zeros(shape = particle.pos.shape)
            particle.vel[0:2] = np.random.normal(
                loc = 0., scale = self.scale, 
                size = particle.pos[0:2].shape)
            
            # pbest set: one pbest solution per number of LRPs
            particle.pbest_archive = PbestArchive()
            particle.val = self.eval_objective_fct(particle, self.objectives) 
            particle.pbest_archive.add(particle)
            
            # gbest set (leader archive)
            non_dominated = self.leader_archive.add(particle)
            
            # entered the gbest set: try the epsilon-archive
            if non_dominated:
                self.epsilon_archive.add(particle)
                    
            particles = (*particles, particle)
        
        return particles
              
    @staticmethod
    def save_pso(pso, data_dir, file_name):
        '''Saves a MOVNDPSO instance as <data_dir>/<file_name>.pickle.

        The state of numpy's random number generator is saved with it
        (pso.rng_state), so that the run can be continued, see load_pso().
        The file is written under a temporary name and then renamed, so an
        interrupted save keeps the previous file.

        Parameters
        ----------
        pso : MOVNDPSO
            The instance to save.
        data_dir : str
            Path of the data folder.
        file_name : str
            File name without extension.
        '''
        file_extension = 'pickle'
        file_path = os.path.join(data_dir, file_name + os.extsep +
                                  file_extension)
        pso.rng_state = np.random.get_state()
        
        tmp_path = file_path + os.extsep + 'tmp'
        with open(tmp_path, 'wb') as f:
            pickle.dump(pso, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, file_path)
            
    @staticmethod
    def load_pso(data_dir, file_name, restore_rng = False):
        '''Loads a MOVNDPSO instance saved by save_pso().

        Parameters
        ----------
        data_dir : str
            Path of the data folder.
        file_name : str
            File name without extension.
        restore_rng : bool
            If True, set numpy's random number generator to the saved state,
            so that update_particles() continues the run as if uninterrupted.
            Only needed to continue a run.

        Returns
        -------
        pso : MOVNDPSO
            The loaded instance.
        '''
        file_extension = 'pickle'
        file_path = os.path.join(data_dir, file_name + os.extsep +
                                  file_extension)
        # also reads files with the classes stored as __main__.<class> (see
        # compat.py)
        pso = load_pickle(file_path, main_module=__name__)
        
        if restore_rng:
            rng_state = getattr(pso, 'rng_state', None)
            if rng_state is None:
                raise ValueError(
                    file_path + ' was saved without the state of the random '
                    'number generator, so the run cannot be continued from it.')
            np.random.set_state(rng_state)
        return pso

    def downmutation(self, particle, n_drops):
        '''Downmutation: removes n_drops LRPs from the particle, one after
        the other.

        Each time, the LRP closest to the centroid of the connected grid
        elements with the most visible LRPs is removed, which avoids coverage
        violations.

        Parameters
        ----------
        particle : Particle
            The particle whose LRPs are removed.
        n_drops : int
            Number of LRPs to remove.
        '''
        # at least one LRP remains
        if particle.pos.shape[-1] > n_drops:

            for _ in range(n_drops):

                # an LRP of the type of the last LRP is dropped, which avoids
                # LRP type conflicts
                i = particle.pos[3][-1]

                # LRPs of type i
                ids = particle.pos[3] == i

                vis_LRPs_num = np.sum(particle.visible_lrps()[1], axis = -1)

                # grid element with the most visible LRPs
                x, y = np.unravel_index(np.argmax(vis_LRPs_num),
                                            vis_LRPs_num.shape)
                value = vis_LRPs_num[x, y]

                # connected grid elements with this number of visible LRPs
                region = particle.region_growing(x, y, vis_LRPs_num, value)

                # grid indices to positions (m)
                rows, cols = zip(*region)
                region = np.stack((particle.x_grid[np.array(rows)],
                                    particle.y_grid[np.array(cols)]))

                region_center = np.mean(region, axis = 1)

                # distances of the LRPs of type i to the region center
                dist = np.sqrt(np.sum((particle.pos[:2][:,ids] -
                                        region_center[:, None])**2, axis=0))

                # the closest LRP of type i is dropped
                drop_mask = np.full(shape = particle.pos.shape[-1],
                                    fill_value = True)
                drop_mask[np.flatnonzero(ids)[np.argmin(dist)]] = False

                # arrays of the shape after the drop
                particle_pos_copy = copy(particle.pos[:, :-1])
                particle_vel_copy = copy(particle.vel[:, :-1])

                # the remaining LRPs of each type fill the slots of that type
                for i in range(particle.N_LRP_types):

                    particle_pos_masked = particle.pos[:, drop_mask]
                    particle_vel_masked = particle.vel[:, drop_mask]

                    particle_pos_copy[:, particle_pos_copy[3] == i] = \
                        particle_pos_masked[:,particle_pos_masked[3] == i]

                    particle_vel_copy[:, particle_pos_copy[3] == i] = \
                        particle_vel_masked[:,particle_pos_masked[3] == i]

                particle.pos = particle_pos_copy
                particle.vel = particle_vel_copy

    def upmutation(self, particle, add):
        '''Upmutation: adds `add` LRPs at random positions with random
        velocities.

        Parameters
        ----------
        particle : Particle
            The particle to add LRPs to.
        add : int
            Number of LRPs to add.
        '''
        # number of LRPs after the upmutation
        n_lrps = particle.pos.shape[-1] + add
              
        lrps_up = particle.place_LRPs(add)
             
        lrp_placement = np.c_[particle.pos[:3], lrps_up[:3]]
        
        # LRP types
        lrp_label = np.arange(0, n_lrps) % particle.N_LRP_types
        lrp_label = lrp_label[None,:]
        
        particle.pos = np.r_[lrp_placement, lrp_label]
        
        # random velocities of the new LRPs
        vel = np.zeros(shape = (particle.pos.shape[0], add))
            
        vel[0:2] = np.random.normal(loc = 0., scale = self.scale,
                                    size = vel[0:2].shape)
        
        particle.vel = np.c_[particle.vel, vel]

    def num_lrp_mutation(self, particle):
        '''LRP-count mutation: one event is drawn with the probabilities pp0,
        ppb, pgb, pdo, pup, prand ('no', 'pb', 'gb', 'do', 'up', 'rand' in the
        paper), and the number of LRPs is changed by upmutation or
        downmutation.

        Parameters
        ----------
        particle : Particle
            The particle to mutate.
        '''
        mutation_ops = ('current', 'pbest', 'gbest', 'down', 'up', 'rand')
        
        mutation_probs = (self.pp0, self.ppb, self.pgb, self.pdo, self.pup,
                          self.prand)
        
        mutation_op = np.random.choice(a = mutation_ops, size=1,
                                       replace = 1, p = mutation_probs)
        
        if mutation_op == 'current':
            pass
            
        else: 
            
            # numbers of LRPs in the gbest set (only feasible solutions, at
            # least one after the initialization)
            gbest_dims = np.sort(np.fromiter(
                self.leader_archive.archive.keys(), dtype=int))
            
            # pb: lowest number of LRPs in the pbest set (lower cost)
            if mutation_op == 'pbest':
                
                pbest_dims = np.sort(np.fromiter(
                    particle.pbest_archive.archive.keys(), dtype=int))
                
                # empty pbest set (no feasible placement found yet): no change
                if pbest_dims.size > 0:
                    n_lrps = pbest_dims[0]
                else:
                    n_lrps = particle.pos.shape[-1]
                    
            # gb: lowest number of LRPs in the gbest set
            elif mutation_op == 'gbest':
                
                n_lrps = gbest_dims[0]
                    
            # do: 1 or 2 LRPs fewer, but not below the lowest number of LRPs in
            # the gbest set minus 1
            elif mutation_op == 'down':
                
                n_lrps = particle.pos.shape[-1] - np.random.randint(1,3)
                
                n_lrps = np.max((n_lrps, gbest_dims[0] - 1))
                n_lrps = np.min((n_lrps, particle.pos.shape[-1]))
                
            # up: 1 or 2 LRPs more, at most self.max_LRPs
            elif mutation_op == 'up':
                n_lrps = particle.pos.shape[-1] + np.random.randint(1,3)
                n_lrps = np.min((n_lrps, self.max_LRPs))
                n_lrps = np.max((n_lrps, particle.pos.shape[-1]))
             
            # rand: a random number of LRPs of the gbest set
            elif mutation_op == 'rand':
                
                n_lrps = np.random.choice(gbest_dims)
  
            if n_lrps == particle.pos.shape[-1]:
                pass
                   
            elif n_lrps < particle.pos.shape[-1]:
                diff = particle.pos.shape[-1] - n_lrps
                self.downmutation(particle, diff)
                
            elif n_lrps > particle.pos.shape[-1]:
                add = n_lrps - particle.pos.shape[-1]
                self.upmutation(particle, add)    
              
    def update_pbest_gbest(self, particle):
        
        '''Evaluates the particle and updates the leader sets.

        A solution that enters the pbest set tries the gbest set; one that
        enters the gbest set tries the epsilon-archive.

        Parameters
        ----------
        particle : Particle
            The evaluated particle.
        '''
        particle.val = self.eval_objective_fct(particle, self.objectives) 
        non_dominated, equiv_solution = particle.pbest_archive.add(particle)

        # mutation counter: iterations without a new pbest solution
        if (not non_dominated) or equiv_solution:
            particle.killswitch_count += 1    
        else:
            particle.killswitch_count = 0
        
        if non_dominated:
            non_dominated = self.leader_archive.add(particle)

            # stop condition: a gbest solution was dominated
            self.improved = self.improved \
                or self.leader_archive.dominated_leader

        if non_dominated:
            self.epsilon_archive.add(particle)


    def eval_objective_fct(self, particle, objectives):
        '''Objective values of the particle; np.inf for an infeasible
        placement.

        The number of LRPs is optimized implicitly and is no objective.

        Parameters
        ----------
        particle : Particle
            The particle to evaluate.
        objectives : list
            Objectives to evaluate: 'hamming' (f1), 'hdop' (f2) or both.

        Returns
        -------
        objective_vals : dict
            {objective: value}.
        '''
        # LOS map of the placement, which f1 and f2 reuse. The call keeps the
        # random numbers of the runs of the paper: if an LRP is collinear with
        # a wall, each computed map draws a random offset.
        particle.calculate_shadow_map()

        # coverage or minimum distance violated (flags of the boundary
        # condition routine): all objectives np.inf
        if particle.min_lrp_violation or particle.min_dist_lrps_violation:
            return {objective: np.inf for objective in objectives}

        objective_vals = {}
        for objective in objectives:

            if objective == 'hdop':
                # mean inside the room (the map of calc_hdop() covers the
                # bounding box and is zero outside the room)
                hdop = particle.calc_hdop()
                objective_vals[objective] = np.mean(
                    hdop[particle.room_grid_boolean])

            elif objective == 'hamming':
                hamming = particle.top_k_hamming()
                objective_vals[objective] = np.percentile(hamming,95)
        return objective_vals
     
    def select_gbest_leader(self, particle):
        '''Selects the gbest leader as in OMOPSO: binary tournament of two
        random gbest solutions by crowding distance.

        The gbest solutions with the number of LRPs of the particle are used,
        or those with the closest number of LRPs if there are none. The
        leader is stored in self.gbest['pos'].

        Parameters
        ----------
        particle : Particle
            The particle for which a leader is selected.
        '''
        dim = particle.pos.shape[1]

        archive_dims = np.fromiter(
            self.leader_archive.archive.keys(), dtype = int)

        if dim not in archive_dims:
            dim = self.closest_n_lrps(dim, archive_dims)

        if self.leader_archive.archive[dim]['pos'].shape[0] == 1:
            leader_pos = copy(self.leader_archive.archive[dim]['pos'][0])

        else:
            n_leaders = self.leader_archive.archive[dim]['pos'].shape[0]
            selected_leaders = np.random.choice(n_leaders, 2, replace=False)

            # binary tournament: the larger crowding distance wins
            winner = np.argmax(
                self.leader_archive.archive[dim]['crowding'][selected_leaders])
            selected_leader = selected_leaders[winner]

            leader_pos = copy(
                self.leader_archive.archive[dim]['pos'][selected_leader])

        self.gbest['pos'] = leader_pos
        
    def select_pbest_leader(self, particle):
        '''Selects the pbest leader: the solution of the particle's pbest set
        with its number of LRPs, or with the closest number of LRPs if there
        is none. The leader is stored in particle.pbest['pos'].

        Parameters
        ----------
        particle : Particle
            The particle for which a leader is selected.
        '''
        dim = particle.pos.shape[1]

        archive_dims = np.fromiter(
            particle.pbest_archive.archive.keys(), dtype = int)

        # empty pbest set (no feasible placement yet): the particle is its own
        # leader, so the cognitive component is zero
        if archive_dims.size == 0:
            particle.pbest['pos'] = copy(particle.pos)
            return

        if dim not in archive_dims:
            dim = self.closest_n_lrps(dim, archive_dims)

        leader_pos = copy(particle.pbest_archive.archive[dim]['pos'])

        particle.pbest['pos'] = leader_pos

    @staticmethod
    def closest_n_lrps(n_lrps, available):
        '''Returns the entry of available that is closest to n_lrps (the lower
        one in a tie); used if a leader set has no solution with n_lrps LRPs.

        Parameters
        ----------
        n_lrps : int
            Number of LRPs of the particle.
        available : array of int
            Numbers of LRPs in a leader set.

        Returns
        -------
        closest : int
        '''
        available = np.sort(np.asarray(available, dtype = int))
        return int(available[np.argmin(np.abs(available - n_lrps))])

    def plot_epsilon_archive(self, min_hamming=0., max_hamming=1., hamming_step = .05,
                             min_hdop=0., max_hdop = 2., hdop_step=.2):
        '''3D plot of the epsilon-archive: the objectives f1 and f2 of all
        non-dominated solutions over their number of LRPs.

        Black dots are the non-dominated solutions, the green and the red cross
        mark the solution with the best f1 and the best f2 of the archive.
        The parameters set the ticks of the f1 axis (hamming) and of the f2
        axis (hdop).
        '''
        fs = 20
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        archive = self.epsilon_archive.archive

        best_dim2, (best_val_f12, best_val_f22) = best_solution(archive, 1)
        ax.scatter(best_val_f12, best_val_f22, best_dim2, color='red', marker='x', linewidths = 5)

        best_dim, (best_val_f1, best_val_f2) = best_solution(archive, 0)
        ax.scatter(best_val_f1, best_val_f2, best_dim, color='green', marker='x', linewidths = 5)
        
        for n_lrps in archive.keys():
            for solution_idx in range(archive[n_lrps]['val'].shape[0]):
                
                obj1 = archive[n_lrps]['val'][solution_idx, 0]
                obj2 = archive[n_lrps]['val'][solution_idx, 1]
        
                if (n_lrps == best_dim and obj1 == best_val_f1 and obj2 == best_val_f2):
                    pass
                elif (n_lrps == best_dim2 and obj1 == best_val_f12 and obj2 == best_val_f22):
                    pass
                else:
                    ax.scatter(obj1, obj2, n_lrps, color='black', marker='.', linewidths = 5)
                    
        ax.set_xlabel('\n'+r'$f_1$',fontsize=fs)
        ax.set_ylabel('\n'+r'$f_2$',fontsize=fs)
        ax.set_zlabel('Nr. LRPs',fontsize=fs)
        plt.setp(ax.get_xticklabels()[::2], visible=False)
        ax.tick_params(axis='both', labelsize=fs)
        
        min_z = min(archive.keys())
        max_z = max(archive.keys())
        ax.set_zticks(np.arange(min_z, max_z+1, 2))
        
        ax.set_xticks(np.arange(min_hamming, max_hamming, hamming_step))
        ax.set_yticks(np.arange(min_hdop , max_hdop, hdop_step))
        ax.view_init(elev=30, azim=40)
        return fig, ax


# Optimization runs and random baselines of Part II (Experiment 1). Per room:
# maximum number of LRPs R_max, range V of the initial number of LRPs
# (R_max - V, ..., R_max), maximum number of PSO iterations and seed.
PAPER_RUNS = {
    'small':  {'R_max': 9,  'V': 5,  'iterations': 500, 'seed': 42},
    'medium': {'R_max': 18, 'V': 10, 'iterations': 500, 'seed': 42},
    'large':  {'R_max': 31, 'V': 15, 'iterations': 500, 'seed': 42},
}


def paper_params(room, n_lrps = None):
    '''Parameters of MOVNDPSO as used in the paper.

    Parameters
    ----------
    room : str
        'small', 'medium' or 'large' (ROOMS in amcl/helpers.py).
    n_lrps : int
        None: the optimization run of the room. Otherwise the random baseline
        with n_lrps LRPs: 500 feasible random placements (infeasible draws
        are discarded) that are not optimized; the epsilon-archive holds the
        non-dominated ones.

    Returns
    -------
    params : dict
        Keyword arguments of MOVNDPSO.
    '''
    run = PAPER_RUNS[room]

    # room and theoretical system model (LRP_Placement)
    lrp_placement_params = placement_params(room)

    pso_params = {
        'n_particles': 500,
        'iterations': run['iterations'],
        'seed': run['seed'],
        # number of LRPs at the initialization: R_max - V, ..., R_max
        'n_init_lrps': run['R_max'] - run['V'],
        'n_init_lrps_max': run['R_max'],
        'max_abs_vel': 2.,
        'boundary_timer': 30,                   # iterations of the boundary condition routine
        'puni': .02,                            # mutation probability
        # iterations without a new pbest before all LRPs of a particle are mutated
        'killswitch_counter': 100,
        'scale': .3,                            # std of the initial velocities (m/step)
        'objectives': ['hamming', 'hdop']}      # f1, f2

    # probabilities of the LRP-count mutations no, pb, gb, do, up, rand (sum 1)
    vndpso_params = {'pp0': .95, 'ppb': .01, 'pgb': .01, 'pdo': .01}
    movndpso_params = {'pup': .01, 'prand': .01,
                       'epsilon': [1e-6, 1e-6],   # epsilon of the epsilon archive
                       'N_gbest': 50,             # gbest solutions per number of LRPs
                       # maximum number of LRPs of a particle (upmutation)
                       'max_LRPs': run['R_max']}

    params = {**lrp_placement_params, **pso_params, **vndpso_params,
              **movndpso_params}

    if n_lrps is not None:
        # random baseline: infeasible draws are not repaired, no iterations
        params.update({'n_init_lrps': n_lrps, 'n_init_lrps_max': n_lrps,
                       'max_LRPs': n_lrps, 'init_repair': False,
                       'iterations': 0})
    return params


if __name__ == '__main__':
    # optimization run of the paper (new or continued) or random baseline;
    # the import from the package keeps __main__ out of the saved file
    from indoor_positioning.placement_opt.pso import (
        MOVNDPSO, PAPER_RUNS, paper_params)

    room = 'small'      # 'small', 'medium' or 'large'
    n_lrps = None       # None: optimization, int: random baseline with n_lrps LRPs
    # other settings than those of the paper (None: as in the paper)
    seed = None
    p_count = None      # probability of each LRP-count mutation pb, gb, do, up, rand
    killswitch = None   # iterations without a new pbest before all LRPs are mutated

    # or from the command line, e.g. python pso.py large --seed 43
    cli = argparse.ArgumentParser()
    cli.add_argument('room', nargs = '?', default = room, choices = PAPER_RUNS)
    cli.add_argument('--seed', type = int, default = seed)
    cli.add_argument('--p_count', type = float, default = p_count)
    cli.add_argument('--killswitch', type = int, default = killswitch)
    # in a Jupyter kernel, sys.argv holds the arguments of the kernel
    own_argv = sys.argv[0].endswith('pso.py')
    args = cli.parse_args(sys.argv[1:] if own_argv else [])
    room, seed, p_count, killswitch = (args.room, args.seed, args.p_count,
                                       args.killswitch)

    # result: data/pso/<name>.pickle (paper: <room>, <room>_dummy<n_lrps>);
    # other settings are appended to the name
    name = room if n_lrps is None else f'{room}_dummy{n_lrps}'

    params = paper_params(room, n_lrps)
    if p_count is not None:
        params.update({'pp0': 1 - 5 * p_count, 'ppb': p_count, 'pgb': p_count,
                       'pdo': p_count, 'pup': p_count, 'prand': p_count})
        name += f'_pcount{p_count}'
    if killswitch is not None:
        params['killswitch_counter'] = killswitch
        name += f'_kill{killswitch}'
    if seed not in (None, params['seed']):
        params['seed'] = seed
        name += f'_seed{seed}'

    data_dir = os.path.join(DATA_DIR, 'pso')
    os.makedirs(data_dir, exist_ok = True)
    file_path = os.path.join(data_dir, name + os.extsep + 'pickle')

    if not os.path.exists(file_path):
        # new run: initialization of the particles
        movndpso = MOVNDPSO(**params)
        MOVNDPSO.save_pso(movndpso, data_dir, name)
    elif n_lrps is None:
        # continue the saved run (files without rng_state stay untouched)
        try:
            movndpso = MOVNDPSO.load_pso(data_dir, name, restore_rng = True)
        except ValueError as error:
            raise SystemExit(f'{error} Move it away or choose another name '
                             'to start a new run.')
        print(f'Continuing {file_path} after iteration {movndpso.iteration} '
              f'of {movndpso.iterations}')
    else:
        raise SystemExit(f'{file_path} exists and is not overwritten. Move it '
                         'away or choose another name to draw a new baseline.')

    if n_lrps is None:
        movndpso.update_particles(
            checkpoint = lambda pso: MOVNDPSO.save_pso(pso, data_dir, name))
        print(f'\nThe run is complete after {movndpso.iteration} iterations.')
    print(f'Run time: {movndpso.run_time / 3600:.2f} h')

    # objectives of the non-dominated solutions per number of LRPs
    archive = movndpso.epsilon_archive.archive
    for n in sorted(archive):
        vals = archive[n]['val']
        print(f'{n:2d} LRPs: {len(vals):3d} solutions, best f1 = {vals[:,0].min():.4f}, '
              f'best f2 = {vals[:,1].min():.4f}')

    movndpso.plot_epsilon_archive()
    plt.show()
