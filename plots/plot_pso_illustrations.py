"""Illustrates the velocity update and boundary conditions in Part II.

The velocity plots show how matching the LRPs of a particle to those of
its leader changes the direction of motion (fig:vel_update). The
detectability maps show how coverage changes during the boundary
condition routine (fig:boundary_conditions_routine). Part II illustrates
the underlying forces separately in fig:boundary_conditions.

Each run starts with new random placements. Set room and save at the
bottom to choose the room and save the figures in plots/output/.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize

from indoor_positioning.config import OUTPUT_DIR
from indoor_positioning.placement_opt.pso import paper_params
from indoor_positioning.placement_sim.lrp_placement import LRP_Placement


def plot_velocity_update(placement, n_lrps=20):
    """Shows how each LRP in a particle (black) moves toward its leader (green).

    The standard update pairs LRPs by index. The permutation-invariant
    update uses the Hungarian algorithm to minimize the total distance
    between paired LRPs, as in MOVNDPSO.get_matched_leader.
    """
    particle_pos = placement.place_LRPs(n_lrps)[:2]
    leader_pos = placement.place_LRPs(n_lrps)[:2]

    # Rows of r represent the leader's LRPs and columns represent the
    # particle's LRPs. Transpose r to get matches in particle order.
    r = np.sqrt(np.mean((leader_pos[:, :, None] -
                         particle_pos[:, None, :])**2, axis=0))
    perm = scipy.optimize.linear_sum_assignment(r.T)[1]
    leader_pos_perm = leader_pos[:, perm]

    fs = 50
    plt.rc('axes', linewidth=2)
    figs = []
    for title, target, color in (
            ('Standard vel. update', leader_pos, 'red'),
            ('Perm. inv. vel. update', leader_pos_perm, 'darkcyan')):
        fig, ax = plt.subplots(figsize=(10, 9))
        plt.title(title, fontsize=fs, fontweight='normal', pad=20)
        plt.quiver(particle_pos[0], particle_pos[1],
                   target[0] - particle_pos[0], target[1] - particle_pos[1],
                   color=color, angles='xy', scale_units='xy', scale=1)
        ax.plot(placement.room_poly.exterior.xy[0],
                placement.room_poly.exterior.xy[1], color='black', linewidth=6.)
        ax.plot(placement.room_poly_walls.exterior.xy[0],
                placement.room_poly_walls.exterior.xy[1], color='black', linewidth=6.)
        ax.scatter(x=leader_pos[0], y=leader_pos[1], color='green', linewidths=8)
        ax.scatter(x=particle_pos[0], y=particle_pos[1], color='black', linewidths=8)

        plt.tick_params(axis='both', labelsize=fs)
        ax.set_xlabel('X (m)', fontsize=fs)
        ax.set_ylabel('Y (m)', fontsize=fs)
        ax.set_xticks(ticks=np.arange(0, placement.max_x+1, 5))
        ax.set_yticks(ticks=np.arange(0, placement.max_y+1, 5))
        ax.tick_params(axis='both', pad=20)
        ax.axis("equal")
        plt.tight_layout()
        figs.append(fig)
    return figs


def plot_boundary_routine(placement, n_lrps=16):
    """Shows how a random placement changes as the optimizer enforces constraints.

    The gravitational model pulls LRPs toward areas where too few are
    detectable. The magnetic model pushes nearby LRPs apart. Each step
    also brings any LRPs outside the allowed region back inside.

    Returns the maps and the first iteration that meets both coverage and
    spacing requirements. The iteration is zero if the initial placement
    already works, or None if the loop reaches its limit without success.
    """
    plot_iterations, max_iterations = (0, 5, 14), 30
    placement.pos = placement.place_LRPs(n_lrps)
    figs, feasible_after = [], None

    for i in range(max_iterations + 1):
        # A scale of zero checks both constraints without moving the LRPs.
        placement.gravitational_model(0.)
        placement.magnetic_model(0.)
        feasible = not (placement.min_lrp_violation or
                        placement.min_dist_lrps_violation)

        if i in plot_iterations or (feasible and feasible_after is None and i > 0):
            fig = placement.plot_detectability_map(max_lrps=16, cbar_tick_step=4)[0]
            fig.axes[0].set_title(f'Detectability map, iteration {i}',
                                  fontsize=60, pad=20)
            figs.append(fig)
        if feasible:
            feasible_after = i
            break

        placement.boundary_step()

    return figs, feasible_after


if __name__ == '__main__':

    room = 'large'              # 'small', 'medium' or 'large'
    save = False                # Set to True to save PDFs in plots/output/.

    placement = LRP_Placement(**paper_params(room))

    figs = plot_velocity_update(placement, n_lrps=20)
    names = ['vel_standard', 'vel_hungarian']

    routine_figs, feasible_after = plot_boundary_routine(placement, n_lrps=16)
    print('boundary condition routine: feasible after',
          feasible_after, 'iterations')
    figs += routine_figs
    names += [f'boundary_{i}' for i in range(len(routine_figs))]

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for fig, name in zip(figs, names):
            fig.savefig(os.path.join(OUTPUT_DIR, name + '.pdf'))
    plt.show()
