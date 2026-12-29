"""Leader archives of the multi-objective PSO: gbest set, epsilon-archive and
pbest set.

"""
import numpy as np
from copy import deepcopy as copy

class LeaderArchive():
    '''The gbest set: the non-dominated solutions per number of LRPs.

    Opposed to OMOPSO, the archive is updated after each particle and not
    after the whole swarm, so new leaders are available at once.
    '''
    def __init__(self, size):
        '''
        Parameters
        ----------
        size : int
            Maximum number of leaders per number of LRPs.
        '''
        self.size = size
               
        # {number of LRPs: {'pos': placements, 'val': objective values,
        # 'crowding': crowding distances}} of the gbest solutions
        self.archive = {}
        
        # True if the last added solution dominated a stored one (stop
        # condition of the PSO)
        self.dominated_leader = False

    def add(self, particle):
        
        '''Adds the solution of a particle if it is non-dominated.

        The stored solutions with the same number of LRPs that it dominates
        are removed. If the archive is full, the solution with the lowest
        crowding distance is removed.

        Parameters
        ----------
        particle : Particle
            The particle to check.

        Returns
        -------
        non_dominated : bool
            True if the solution is non-dominated.
        '''
        non_dominated = False
        self.dominated_leader = False

        # a copy, since the particle moves on
        pos = copy(particle.pos)
        
        dim = pos.shape[-1]
        objectives = np.fromiter(particle.val.values(), dtype = np.float32)
        
        # non-finite objectives are rejected. Note: a placement that fulfills
        # the visibility constraint can still have an infinite HDOP (singular
        # FIM of a grid element).
        if np.all(np.isfinite(objectives)):  
            
            # first solution with this number of LRPs: non-dominated by definition,
            # infinite crowding distance (boundary point)
        
            if dim not in self.archive:
                self.archive[dim] = {'pos': pos[None, :],
                                            'val': objectives[None,:],
                                            'crowding': np.array([np.inf])}
                non_dominated = True
                
            else:
                
                leader_objectives = self.archive[dim]['val']

                # dominated: a leader is at least as good in all objectives and
                # better in one (rows: leaders, columns: objectives)
                dominated_by_leader = np.logical_and(
                        np.all(leader_objectives <= objectives, axis=1),
                        np.any(leader_objectives < objectives, axis=1))
                if not np.any(dominated_by_leader):

                    non_dominated = True

                # the leaders that the new solution dominates are deleted
                objective_improv_mask = objectives < leader_objectives
                objective_sequal_mask = objectives <= leader_objectives
                dominated_solutions_mask = np.logical_and(
                        np.all(objective_sequal_mask, axis=1),
                        np.any(objective_improv_mask, axis=1))

                if np.any(dominated_solutions_mask):

                    non_dominated = True
                    self.dominated_leader = True

                    # the crowding distances are recomputed below
                    non_dominated_solutions_mask = np.invert(dominated_solutions_mask)
                    self.archive[dim]['pos'] = \
                        self.archive[dim]['pos'][non_dominated_solutions_mask]
                    self.archive[dim]['val'] = \
                        self.archive[dim]['val'][non_dominated_solutions_mask]

                if non_dominated:
                    
                    # the set is empty if the new solution dominated all leaders
                    if self.archive[dim]['pos'].size == 0:
                        
                        self.archive[dim] = {'pos': pos[None, :],
                                                    'val': objectives[None,:],
                                                    'crowding': np.array([np.inf])}
                    else:
                        self.archive[dim]['pos'] = \
                            np.vstack((self.archive[dim]['pos'], 
                                        pos[None,:]))
                        self.archive[dim]['val'] = \
                            np.vstack((self.archive[dim]['val'], 
                                        objectives[None,:]))                       
                        
                        # two leaders are both boundary points: infinite crowding distance
                        if self.archive[dim]['val'].shape[0] == 2:
                            self.archive[dim]['crowding'] = \
                                np.array([np.inf, np.inf])
             
                            
                        else:

                            crowding_distances = \
                                self.calc_crowding_distances(
                                    self.archive[dim]['val'])
                                
                            self.archive[dim]['crowding'] = \
                                           crowding_distances
             
                # archive full: delete the solution with the lowest crowding
                # distance (only one solution is added at a time)
                if self.archive[dim]['crowding'].size > self.size:
                    
                    delete_idx = np.argmin(self.archive[dim]['crowding'])
                    
                    self.archive[dim]['pos'] = np.delete(
                        self.archive[dim]['pos'], delete_idx, axis = 0)
                    self.archive[dim]['val'] = np.delete(
                        self.archive[dim]['val'], delete_idx, axis = 0)
                    # the neighbors of the deleted solution get new distances
                    self.archive[dim]['crowding'] = \
                        self.calc_crowding_distances(self.archive[dim]['val'])
         
        return non_dominated
    
    def calc_crowding_distances(self, leader_objectives):
        '''Crowding distances of the leaders as defined in "A Fast and Elitist
        Multiobjective Genetic Algorithm: NSGA-II".

        Parameters
        ----------
        leader_objectives : np.ndarray
            Objective values of the leaders, shape (N_leaders, N_objectives).

        Returns
        -------
        crowding_distances : np.ndarray
            Crowding distances of the leaders, shape (N_leaders).
        '''
        crowding_distances = np.zeros((leader_objectives.shape[0]))
        
        # sorted indices of the leaders by objective
        leader_objectives_sorted_idx = np.argsort(leader_objectives, 
                                                  axis = 0)
        leader_objectives_sorted = np.take_along_axis(leader_objectives,
                                                      leader_objectives_sorted_idx,
                                                      axis = 0)
        
        leader_objectives_max = np.max(leader_objectives, axis = 0)
        leader_objectives_min = np.min(leader_objectives, axis = 0)
        
        # set boundary points to inf to always select them
        crowding_distances[leader_objectives_sorted_idx[0]] = np.inf
        crowding_distances[leader_objectives_sorted_idx[-1]] = np.inf
        
        for objective in range(leader_objectives.shape[1]):            
            
            normalizing_const = leader_objectives_max[objective] - \
                leader_objectives_min[objective]   
            
            # inner leaders in the order of this objective: add the distance
            # between the two neighbors, normalized by the value range of the
            # objective (one side length of the rectangle they span)
            for leader in range(1, leader_objectives.shape[0]-1):
                
                crowding_distances[
                    leader_objectives_sorted_idx[leader, objective]] += (
                    leader_objectives_sorted[leader+1, objective] - 
                    leader_objectives_sorted[leader-1, objective]) / \
                            (normalizing_const + 1e-12)
            
        return crowding_distances

class EpsilonArchive():
    '''The epsilon-archive: the solutions that are reported after the
    optimization.

    Epsilon-dominance is defined in "Improving PSO-Based Multi-objective
    Optimization Using Crowding, Mutation and ∈-Dominance".
    '''
    def __init__(self, epsilon):
        '''
        Parameters
        ----------
        epsilon : list
            The epsilon value of each objective.
        '''
        # epsilon limits the number of stored solutions; one hand-tuned value
        # per objective, since the objectives can have different scales
        self.epsilon = np.array(epsilon, dtype = float)
        assert(np.all(self.epsilon > 0)), 'epsilons have to be greater than zero'
        
        # same structure as LeaderArchive.archive, without 'crowding'
        self.archive = {}

    def add(self, particle):
        '''Adds the solution of a particle if no stored solution
        epsilon-dominates it, and removes the stored solutions that it
        epsilon-dominates.

        Parameters
        ----------
        particle : Particle
            The particle to add.
        '''
        non_dominated = False
        
        # a copy, since the particle moves on
        pos = copy(particle.pos)
        
        dim = pos.shape[-1]
        objectives = np.fromiter(particle.val.values(), dtype = np.float32)
               
        # first solution with this number of LRPs: non-dominated by definition
        if dim not in self.archive:
            self.archive[dim] = {'pos': pos[None, :],
                                        'val': objectives[None,:]}
            
        else:
            leader_objectives = self.archive[dim]['val']
            
            # a epsilon-dominates b if a/(1+epsilon) <= b in all objectives and
            # < b in at least one (rows: stored solutions, columns: objectives)
            
            # a solution equal to a stored one is therefore not added again
            leader_objectives_eps = leader_objectives/(1+self.epsilon)
            dominated_by_leader = np.logical_and(
                    np.all(leader_objectives_eps <= objectives, axis=1),
                    np.any(leader_objectives_eps < objectives, axis=1))
            
            if not np.any(dominated_by_leader):
                
                non_dominated = True
                
                # the stored solutions that the new solution epsilon-dominates are
                # deleted
                objective_improv_mask = objectives/(1+self.epsilon) < leader_objectives
                objective_sequal_mask = objectives/(1+self.epsilon) <= leader_objectives     
                dominated_solutions_mask = np.logical_and(
                        np.all(objective_sequal_mask, axis=1),
                        np.any(objective_improv_mask, axis=1))
                
                if np.any(dominated_solutions_mask):
                    
                    non_dominated_solutions_mask = np.invert(dominated_solutions_mask)
                    
                    self.archive[dim]['pos'] = \
                        self.archive[dim]['pos'][non_dominated_solutions_mask]
                    self.archive[dim]['val'] = \
                        self.archive[dim]['val'][non_dominated_solutions_mask]

            if non_dominated:
                
                # the set is empty if the new solution dominated all stored ones
                if self.archive[dim]['pos'].size == 0:
                    
                    self.archive[dim] = {'pos': pos[None, :],
                                                'val': objectives[None,:]}
                else:
                    self.archive[dim]['pos'] = \
                        np.vstack((self.archive[dim]['pos'], 
                                    pos[None,:]))
                    self.archive[dim]['val'] = \
                        np.vstack((self.archive[dim]['val'], 
                                    objectives[None,:]))                       
    
class PbestArchive():
    '''The pbest set of a particle: one solution per number of LRPs that the
    particle has visited (as in OMOPSO, a single pbest solution instead of a
    leader set).
    '''
    def __init__(self):
        
        # {number of LRPs: {'pos': placement, 'val': objective values}}
        self.archive = {}

    def add(self, particle):
        
        '''Stores the solution of a particle if it is feasible, has finite
        objective values and is not dominated by the stored pbest solution
        with the same number of LRPs.

        Parameters
        ----------
        particle : Particle
            The particle to add.

        Returns
        -------
        non_dominated : bool
            True if the solution is non-dominated (it is then stored).
        equiv_solution : bool
            True if it has the same objective values as the solution it
            replaced (then it is no new pbest solution).
        '''
                    
        non_dominated = False
        equiv_solution = False
        dim = particle.pos.shape[-1]
        
        if (particle.min_lrp_violation or particle.min_dist_lrps_violation) \
                or not np.all(np.isfinite([*particle.val.values()])):
            pass
        else:

            # a copy, since the particle moves on
            pos = copy(particle.pos)
            
            objectives = np.fromiter(particle.val.values(), dtype = np.float32)
            
            # first solution with this number of LRPs: a new pbest solution
            if dim not in self.archive:
                non_dominated = True
                self.archive[dim] = {'pos': pos, 'val': objectives}
                
            else:
                leader_objectives = self.archive[dim]['val']
                
                # non-dominated: better than the stored solution in an objective
                objective_improv_mask = objectives < leader_objectives
                if np.any(objective_improv_mask):
                    non_dominated = True
                    self.archive[dim] = {'pos': pos, 'val': objectives}
               
                # equal objective values: also non-dominated
                objective_equal_mask = objectives == leader_objectives
                if np.all(objective_equal_mask):             
                    non_dominated = True
                    equiv_solution = True
                    self.archive[dim] = {'pos': pos, 'val': objectives}
                
                # no check for domination needed: non-domination is sufficient to
                # update pbest

        return non_dominated, equiv_solution
