from matplotlib import rcParams

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
from pipe_lens.utils import convert_parameters
from pipe_lens.acoustic_lens import AcousticLens
from pipe_lens.pipeline import Pipeline
from pipe_lens.transducer import Transducer
from pipe_lens.simulator.ray_physics.ray_physics import LossModel
from pipe_lens.types import Solid, Fluid
from pipe_lens.simulator.bulkwave_physics import far_field_directivity, directivity_longitudinal_wave

# Constants:
LATEX_LINEWIDTH = 6.3091141732 # LaTeX linewidth
cm = 1 / 2.54
FIGSIZE = (9 * cm, 6 * cm)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS_PATH = PROJECT_ROOT / "figures" / "fig8"
if not FIGS_PATH.exists():
    FIGS_PATH.mkdir(parents=True)
DATA_PATH = PROJECT_ROOT / "data" / "experiment_1"
COMPUTE_SIM_RESULTS = True
COMPUTE_EXP_RESULTS = True
SAVE_FIGS = True


if __name__ == "__main__":
    #%% USER INPUT:

    # Materials related:
    aluminium = Solid(cp=6332.94, cs=3128.18, density=2730)#, attenuation_coeff=[(14.4 * 1.1513e-7, 0)]) # attenuation not measured.
    # Transducer related:
    pitch = .5e-3
    num_elem = 64
    element_gap = .1e-3
    central_freq = 5e6
    bw = .4
    bwr = -6
    pulse_type = "gaussian"

    # Pipe related:
    outer_radius = 70e-3
    wall_thickness = 18.5e-3
    center = (0., 0.)

    # Acoustic-lens related:
    wedge_material = aluminium
    d = 2 * 85e-3

    alpha_max = np.radians(50)
    alpha_0 = 0


    # Delay-law related:
    focus_alpha_step = np.radians(.5)
    focus_alpha_max= np.radians(45)
    focus_alpha_min = np.radians(-45)
    focus_radius = 50e-3 # not necessary if plane_wave is selected.

    # Define reflector positions for the PSF evaluation:
    reflector_radius = 60e-3
    reflector_angular_position = np.radians(np.array([0, 10, 20, 30, 40]))
    num_reflectors = len(reflector_angular_position)

    # Configure simulation:
    loss_model = LossModel(transmission=True, transmission_diffraction=True, reception_diffraction=True, attenuation=True)

    # Create transducer:
    transducer = Transducer(pitch, num_elem, element_gap, central_freq, bw, bwr, pulse_type, center=(0., 0))

    #%% Compute directivity terms:

    alpha_span = np.linspace(-np.pi/2, np.pi/2, 100)

    lambda_w = aluminium.cp / transducer.fc

    Dp = np.abs(far_field_directivity(alpha_span, transducer.element_width, lambda_w))

    DL = np.abs(directivity_longitudinal_wave(alpha_span, aluminium.cp, aluminium.cs))

    #%%

    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)

    alpha_deg = np.rad2deg(alpha_span)

    # Primary axis: probe directivity
    line1, = ax.plot(
        alpha_deg,
        Dp,
        color='k',
        lw=2,
        ls='-',
        label=r"$D_p(\alpha, 2\pi \cdot f_c)$"
    )

    ax.set_xlabel(r"$\alpha$ / (degrees)")
    ax.set_ylabel(r"$D_p(\alpha, 2\pi \cdot f_c)$")

    ax.set_xticks(np.arange(-90, 91, 30))
    ax.set_xlim(-100, 100)
    ax.grid(ls='--', alpha=0.4)

    # Secondary axis: lens directivity
    ax2 = ax.twinx()
    ax2.tick_params(axis='y', colors='r')

    line2, = ax2.plot(
        alpha_deg,
        DL,
        color='r',
        lw=2,
        ls='--',
        label=r"$D_L(\alpha)$"
    )

    ax2.set_ylabel(r"$D_L(\alpha)$")

    # Combined legend
    ax.legend(
        handles=[line1, line2],
        loc='lower center',
        frameon=True,
        framealpha=0.9
    )

    # plt.show()
    plt.savefig(FIGS_PATH / 'directivity_comparisson.pdf')
