"""
Reproduce Figure 2 from Podlaski & Machens (2024):
"Approximating Nonlinear Functions With Latent Boundaries in Low-Rank
Excitatory-Inhibitory Spiking Networks", Neural Computation 36, 803-857.

Figure 2 shows how a rank-1 inhibitory population of LIF neurons forms a
stable, attracting boundary in input-output space. The code is organized as
a narrative that mirrors the paper's progression through Section 2.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------------------
# Color palette shared across panels (b), (c), (d)
# ---------------------------------------------------------------------------
NEURON_COLORS_10 = plt.cm.tab10(np.linspace(0, 1, 10))


# ===================================================================
# STEP 1 — One neuron, one line
# ===================================================================
#
# A single LIF neuron has membrane potential (Eq. 2.10):
#
#     V = F * x + E * y
#
# where x is the filtered external input and y is the latent readout
# (the recurrent contribution from the population).  The neuron spikes
# when V reaches its threshold T, i.e. when
#
#     F * x + E * y = T.
#
# Geometrically this is a *line* in the (x, y)-plane.  Everything on
# one side (V < T) is subthreshold; the other side (V >= T) is
# suprathreshold.  The vector (F, E) is normal to the line and points
# into the suprathreshold half-plane.
#
# Between spikes the readout decays toward zero (Eq. 2.15: dy/dt = -y),
# which pushes y upward (since y <= 0 for inhibitory neurons).  When the
# neuron spikes it resets y by adding D < 0, knocking y back down.
# This creates a self-correcting cycle that keeps y near the threshold
# line — the line acts as a stable attractor.
# ===================================================================

def define_single_neuron():
    """Return parameters for the single-neuron illustration (Panel a)."""
    feedforward_weight = 1.0   # F_1
    encoding_weight = 0.8      # E_1  (>0, Eq. 2.12)
    threshold = -0.5           # T_1
    decoder_weight = -0.3      # D_1  (<0, Eq. 2.13)
    return feedforward_weight, encoding_weight, threshold, decoder_weight


def plot_single_neuron_threshold(ax):
    """Panel (a): a single neuron's threshold line and the dynamics around it."""
    F1, E1, T1, D1 = define_single_neuron()

    x_range = np.linspace(-2.0, 1.5, 300)

    # Eq. 2.10: threshold line  F1*x + E1*y = T1  →  y = (T1 - F1*x) / E1
    threshold_line_y = (T1 - F1 * x_range) / E1

    # Suprathreshold region: V >= T, i.e. y >= (T-Fx)/E  (shade blue)
    ax.fill_between(x_range, threshold_line_y, 2.0,
                    color="cornflowerblue", alpha=0.25, label="suprathreshold")
    ax.plot(x_range, threshold_line_y, color="royalblue", lw=2,
            label=r"threshold $F_1 x + E_1 y = T_1$")

    # Gray arrows: leak dynamics (Eq. 2.15 between spikes: dy/dt = -y).
    # Since y < 0 in the subthreshold region, -y > 0 → y moves upward
    # toward the boundary.
    arrow_xs = np.linspace(-1.5, 1.0, 5)
    for ax_val in arrow_xs:
        y_on_line = (T1 - F1 * ax_val) / E1
        y_start = y_on_line - 0.55
        ax.annotate("", xy=(ax_val, y_start + 0.3),
                    xytext=(ax_val, y_start),
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))

    # Blue arrow: spike reset.  When the neuron fires at a point on the
    # boundary, y jumps by D1 (< 0), moving it downward.
    x_spike = 0.0
    y_spike = (T1 - F1 * x_spike) / E1
    y_reset = y_spike + D1
    ax.annotate("", xy=(x_spike, y_reset),
                xytext=(x_spike, y_spike),
                arrowprops=dict(arrowstyle="-|>", color="royalblue",
                                lw=2, mutation_scale=12))
    ax.plot([x_spike, x_spike], [y_spike, y_reset],
            ls=":", color="royalblue", lw=1)
    ax.plot(x_spike, y_reset, "o", color="royalblue", ms=4)

    # Normal vector (F1, E1) drawn from the midpoint of the visible line
    mid_x = -0.25
    mid_y = (T1 - F1 * mid_x) / E1
    norm_len = 0.35
    norm = np.array([F1, E1])
    norm = norm / np.linalg.norm(norm) * norm_len
    ax.annotate("", xy=(mid_x + norm[0], mid_y + norm[1]),
                xytext=(mid_x, mid_y),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5))
    ax.text(mid_x + norm[0] + 0.08, mid_y + norm[1] + 0.02,
            r"$(F_1,\,E_1)$", fontsize=8)

    ax.set_xlim(-2.0, 1.5)
    ax.set_ylim(-2.2, 1.0)
    ax.set_xlabel(r"$x$ (filtered input)")
    ax.set_ylabel(r"$y$ (latent readout)")
    ax.text(-1.6, 0.6, "suprathreshold\n" r"$V_1 \geq T_1$",
            fontsize=7, color="royalblue")
    ax.text(-1.6, -1.9, "subthreshold\n" r"$V_1 < T_1$",
            fontsize=7, color="gray")
    ax.text(0.15, y_reset - 0.15, r"$y + D_1$", fontsize=7,
            color="royalblue")


# ===================================================================
# STEP 2 — Build a population: tune N neurons to tile a target curve
# ===================================================================
#
# A single neuron gives one line.  If we have N neurons, each with its
# own threshold line F_i*x + E_i*y = T_i, the *population boundary* is
# the pointwise minimum of all the individual lines (Eq. 2.17):
#
#     y_boundary(x) = min_i  (T_i - F_i * x) / E_i
#
# Because each term is affine in x, the minimum is a concave,
# piecewise-linear function.
#
# To approximate a smooth concave target  y = -f_cvx(x),  we place
# tangent lines at chosen contact points a_i.  The tangent to
# y = -x^2 - 1/2  at x = a_i is:
#
#     y = (a_i^2 - 1/2) - 2*a_i * x
#
# which gives  F_i = 2*a_i,  E_i = 1,  T_i = a_i^2 - 1/2.
# Each neuron "owns" the segment of x where its tangent is the lowest
# (i.e. the active boundary).
# ===================================================================

def tune_population_to_target(tangent_points):
    """
    Given tangent points a_i on the target curve y = -x^2 - 1/2,
    return neuron parameters whose threshold lines are the tangent lines.
    """
    a = np.asarray(tangent_points, dtype=float)
    # Eq. 2.10 with the tangent-line derivation
    feedforward_weights = 2.0 * a              # F_i = d/dx(x^2+1/2) at a_i
    encoding_weights = np.ones_like(a)         # E_i = 1  (Eq. 2.12)
    thresholds = a ** 2 - 0.5                  # T_i = tangent intercept
    return feedforward_weights, encoding_weights, thresholds


# ===================================================================
# STEP 3 — Assign decoders (readout weights)
# ===================================================================
#
# Each neuron's spike adds D_i to the readout y (Eq. 2.15).  Because
# the population is inhibitory, D_i <= 0 (Eq. 2.13).  The magnitude
# |D_i| controls how far below the boundary y is knocked after a spike
# — this sets the output precision at the part of the input range that
# neuron covers.  Smaller |D_i| = finer precision but higher firing
# rate needed to keep up with the leak.
# ===================================================================

def assign_decoders(n_neurons, min_magnitude=0.05, max_magnitude=0.15):
    """
    Return decoder weights D_i <= 0, with magnitudes varying across neurons
    so the precision band in Panel (c) has visible width variation.
    """
    magnitudes = np.linspace(min_magnitude, max_magnitude, n_neurons)
    decoder_weights = -magnitudes  # Eq. 2.13: D_j <= 0
    return decoder_weights


# ===================================================================
# STEP 4 — Compute the population boundary and precision band
# ===================================================================
#
# The composite boundary is the envelope of all N threshold lines
# (Eq. 2.17):
#
#     y_boundary(x) = min_i (T_i - F_i*x) / E_i
#
# Because spiking is discrete, the readout y cannot sit exactly on the
# boundary.  It oscillates in a band (Eq. 2.18):
#
#     y ∈ [ -f_cvx(x) + D(x) ,  -f_cvx(x) ]
#
# where D(x) is the decoder weight of whichever neuron is active at
# input x.  The width of this band, |D(x)|, is the output precision.
# Smaller decoders → tighter band → but higher spike rate, creating a
# fundamental rate–precision tradeoff.
# ===================================================================

def compute_boundary(x_grid, feedforward_weights, encoding_weights, thresholds):
    """
    Eq. 2.17: y_boundary = min_i (T_i - F_i * x) / E_i

    Returns
    -------
    boundary_y : array, shape (len(x_grid),)
    active_neuron_index : array of int, which neuron owns the boundary at each x
    """
    F = feedforward_weights[:, None]  # (N, 1)
    E = encoding_weights[:, None]
    T = thresholds[:, None]

    # Each row i gives the y-value of neuron i's threshold at every x
    all_lines = (T - F * x_grid[None, :]) / E  # (N, len(x_grid))

    active_neuron_index = np.argmin(all_lines, axis=0)
    boundary_y = np.min(all_lines, axis=0)
    return boundary_y, active_neuron_index


def compute_precision_band(boundary_y, active_neuron_index, decoder_weights):
    """
    Eq. 2.18: lower edge of the output band = boundary_y + D(x).
    """
    D_at_x = decoder_weights[active_neuron_index]
    precision_lower = boundary_y + D_at_x
    return precision_lower


# ===================================================================
# STEP 5 — Simulate the spiking dynamics
# ===================================================================
#
# Now we let the network actually run.  The readout y obeys two rules
# (Eq. 2.15):
#
#   1. Between spikes:  dy/dt = -y   (leak toward zero).
#      Since y <= 0, the leak pushes y *upward* toward the boundary.
#
#   2. When neuron i reaches threshold (F_i*x + E_i*y >= T_i):
#      y ← y + D_i   (a negative jump, knocking y back down).
#
# This creates a self-correcting oscillation: the leak brings y up to
# the boundary, a spike resets it below, and the cycle repeats.  The
# readout therefore tracks the boundary with a precision set by |D_i|.
#
# For a slowly varying input x(t), different neurons take turns firing
# as x sweeps across each neuron's "owned" segment — producing a
# sequential spike raster where only one neuron is active at a time.
# ===================================================================

def simulate_spiking_network(time_array, input_signal,
                             feedforward_weights, encoding_weights,
                             thresholds, decoder_weights):
    """
    Simulate the rank-1 inhibitory spiking network (Eq. 2.15).

    Parameters
    ----------
    time_array : 1-D array of time points (uniformly spaced).
    input_signal : 1-D array, filtered input x(t) at each time point.
    feedforward_weights, encoding_weights, thresholds : neuron params (1-D).
    decoder_weights : 1-D array, D_i <= 0.

    Returns
    -------
    readout : 1-D array, y(t).
    spike_times : list of arrays, one per neuron.
    """
    dt = time_array[1] - time_array[0]
    n_steps = len(time_array)
    n_neurons = len(feedforward_weights)

    readout = np.zeros(n_steps)
    spike_times = [[] for _ in range(n_neurons)]

    y = 0.0
    decay = np.exp(-dt)  # exact solution of dy/dt = -y over one step

    for k in range(1, n_steps):
        # Eq. 2.15, between spikes: y(t+dt) = y(t) * exp(-dt)
        y *= decay

        x_now = input_signal[k]

        # Eq. 2.10: check each neuron's voltage V_i = F_i*x + E_i*y
        voltages = feedforward_weights * x_now + encoding_weights * y

        # Find the neuron most above threshold (greedy: spike the one
        # that is furthest past threshold first).
        above = voltages - thresholds
        idx = np.argmax(above)
        if above[idx] >= 0:
            # Eq. 2.15, spike: y ← y + D_i
            y += decoder_weights[idx]
            spike_times[idx].append(time_array[k])

        readout[k] = y

    spike_times = [np.array(st) for st in spike_times]
    return readout, spike_times


# ===================================================================
# STEP 6 — Generalize to two-dimensional input
# ===================================================================
#
# Everything above was for a scalar input x.  The framework extends
# directly to vector inputs x = (x_1, x_2, ..., x_M).  Each neuron's
# threshold (Eq. 2.16)
#
#     V_i = F_i^T x + E_i * y  ≤  T_i
#
# now defines a *hyperplane* in (x, y) ∈ R^{M+1}.  With M = 2 the
# threshold is a plane in 3-D.  The population boundary is still a
# pointwise minimum (Eq. 2.17 generalized):
#
#     y = min_i (T_i - F_i^T x) / E_i
#
# Because each term is affine, the minimum is a piecewise-planar
# concave surface — geometrically, the upper boundary of a convex
# polytope.  Here we tile the paraboloid f_cvx(x1,x2) = x1^2 + x2^2
# with N = 36 tangent planes on a 6×6 grid.
# ===================================================================

def tune_2d_population(tangent_points_x1, tangent_points_x2):
    """
    Build neuron parameters for a 2-D input paraboloid
    f_cvx(x1, x2) = x1^2 + x2^2.

    Tangent plane at (a1, a2):
        y = -(a1^2 + a2^2) + 2*a1*(x1 - a1) + 2*a2*(x2 - a2)   ... simplified
        → F = (2*a1, 2*a2),  E = 1,  T = -(a1^2 + a2^2)

    Wait — we want the boundary y = -f_cvx, so y = -(x1^2 + x2^2).
    Tangent at (a1, a2):
        y = -(a1^2+a2^2) - 2*a1*(x1-a1) - 2*a2*(x2-a2)
          = (a1^2 + a2^2) - 2*a1*x1 - 2*a2*x2

    So (T - F^T x)/E with E=1 gives:  T = a1^2+a2^2, F = (2*a1, 2*a2).
    """
    a1_grid, a2_grid = np.meshgrid(tangent_points_x1, tangent_points_x2)
    a1 = a1_grid.ravel()
    a2 = a2_grid.ravel()

    n_neurons = len(a1)
    feedforward_weights = np.column_stack([2.0 * a1, 2.0 * a2])  # (N, 2)
    encoding_weights = np.ones(n_neurons)
    thresholds = a1 ** 2 + a2 ** 2
    return feedforward_weights, encoding_weights, thresholds


def compute_boundary_2d(x1_mesh, x2_mesh, feedforward_weights,
                        encoding_weights, thresholds):
    """
    Eq. 2.16–2.17 for 2-D input.

    Returns surface y and active neuron index at each grid point.
    """
    shape = x1_mesh.shape
    x1_flat = x1_mesh.ravel()
    x2_flat = x2_mesh.ravel()

    F = feedforward_weights   # (N, 2)
    E = encoding_weights      # (N,)
    T = thresholds            # (N,)

    # (T_i - F_i^T x) / E_i  for all neurons and all grid points
    # F @ x_pts.T  → (N, n_pts)
    x_pts = np.vstack([x1_flat, x2_flat])  # (2, n_pts)
    all_planes = (T[:, None] - F @ x_pts) / E[:, None]  # (N, n_pts)

    active_neuron_index = np.argmin(all_planes, axis=0).reshape(shape)
    boundary_y = np.min(all_planes, axis=0).reshape(shape)
    return boundary_y, active_neuron_index


# ===================================================================
# STEP 7 — Plot panels and assemble the figure
# ===================================================================

def plot_population_boundary(ax, x_grid, feedforward_weights,
                             encoding_weights, thresholds):
    """Panel (b): colored threshold segments tiling the concave boundary."""
    boundary_y, active_idx = compute_boundary(
        x_grid, feedforward_weights, encoding_weights, thresholds)
    n_neurons = len(feedforward_weights)

    # Smooth target: y = -x^2 - 1/2
    ax.plot(x_grid, -x_grid ** 2 - 0.5, "--", color="gray", lw=1.2,
            label=r"$y = -x^2 - \frac{1}{2}$")

    # Draw each neuron's active segment in its own color
    for i in range(n_neurons):
        mask = active_idx == i
        if not np.any(mask):
            continue
        ax.plot(x_grid[mask], boundary_y[mask], color=NEURON_COLORS_10[i],
                lw=2.5, solid_capstyle="round")

    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_ylim(-2.2, 0.2)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.legend(fontsize=6, loc="upper right")


def plot_boundary_with_precision(ax, x_grid, feedforward_weights,
                                 encoding_weights, thresholds,
                                 decoder_weights):
    """Panel (c): composite boundary with gray precision band (Eq. 2.18)."""
    boundary_y, active_idx = compute_boundary(
        x_grid, feedforward_weights, encoding_weights, thresholds)
    precision_lower = compute_precision_band(boundary_y, active_idx,
                                             decoder_weights)

    # Precision band (Eq. 2.18)
    ax.fill_between(x_grid, precision_lower, boundary_y,
                    color="gray", alpha=0.35, label="precision band")

    # Boundary
    ax.plot(x_grid, boundary_y, color="royalblue", lw=2,
            label=r"boundary $y = -f_{\mathrm{cvx}}(x)$")

    ax.text(0.0, -0.15, "suprathreshold", ha="center", fontsize=7,
            color="royalblue")
    ax.text(0.0, -2.0, "subthreshold\n(convex set)", ha="center",
            fontsize=7, color="gray")

    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_ylim(-2.2, 0.2)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.legend(fontsize=6, loc="upper right")


def plot_simulation(ax_top, ax_bottom, time_array, input_signal,
                    readout, spike_times, feedforward_weights,
                    encoding_weights, thresholds):
    """Panel (d): temporal traces (top) and spike raster (bottom)."""
    n_neurons = len(feedforward_weights)

    # Ideal boundary evaluated along x(t)
    boundary_y_t, _ = compute_boundary(
        input_signal, feedforward_weights, encoding_weights, thresholds)

    # -- Top: input, ideal boundary, spiking output --
    ax_top.plot(time_array, input_signal, color="silver", lw=1,
                label=r"$x(t)$")
    ax_top.plot(time_array, boundary_y_t, "k--", lw=1,
                label=r"$-f_{\mathrm{cvx}}(x)$")
    ax_top.plot(time_array, readout, color="dimgray", lw=0.7,
                label=r"$y(t)$")
    ax_top.set_ylabel(r"$x,\; y$")
    ax_top.legend(fontsize=5.5, loc="lower right", ncol=3)
    ax_top.set_xlim(time_array[0], time_array[-1])

    # -- Bottom: spike raster --
    for i in range(n_neurons):
        if len(spike_times[i]) > 0:
            ax_bottom.vlines(spike_times[i], i + 0.5, i + 1.5,
                             color=NEURON_COLORS_10[i], lw=0.5)
    ax_bottom.set_ylim(0.5, n_neurons + 0.5)
    ax_bottom.set_ylabel("neuron")
    ax_bottom.set_xlabel(r"time ($\tau$)")
    ax_bottom.set_xlim(time_array[0], time_array[-1])
    ax_bottom.set_yticks([1, 5, 10])


def plot_3d_boundary_surface(ax, x1_mesh, x2_mesh, boundary_y,
                             active_neuron_index, n_neurons):
    """Panel (e): piecewise-planar concave surface colored by neuron."""
    # Build a colormap with n_neurons distinct colors
    base_colors = plt.cm.nipy_spectral(np.linspace(0.05, 0.95, n_neurons))
    cmap = ListedColormap(base_colors)

    # Normalize neuron index to [0, 1] for the colormap
    face_colors = cmap(active_neuron_index / max(n_neurons - 1, 1))

    ax.plot_surface(x1_mesh, x2_mesh, boundary_y,
                    facecolors=face_colors, alpha=0.85,
                    rstride=1, cstride=1, shade=True, linewidth=0.1,
                    edgecolor="gray")

    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_zlabel(r"$y$")
    ax.view_init(elev=30, azim=-50)


# ===================================================================
# MAIN — wire everything together and produce the figure
# ===================================================================

def main():
    # ------------------------------------------------------------------
    # Step 2+3: build the 10-neuron 1-D population and its decoders
    # ------------------------------------------------------------------
    tangent_points_1d = np.linspace(-1.0, 1.0, 10)
    feedforward_w, encoding_w, thresh = tune_population_to_target(
        tangent_points_1d)
    decoder_w = assign_decoders(n_neurons=10,
                                min_magnitude=0.05, max_magnitude=0.15)

    x_grid = np.linspace(-1.5, 1.5, 500)

    # ------------------------------------------------------------------
    # Step 5: run the spiking simulation (slow sweep x from -1 to 1)
    # ------------------------------------------------------------------
    dt = 1e-4
    total_time = 20.0  # in units of tau
    time_array = np.arange(0, total_time, dt)
    input_signal = np.linspace(-1.0, 1.0, len(time_array))

    readout, spike_times = simulate_spiking_network(
        time_array, input_signal,
        feedforward_w, encoding_w, thresh, decoder_w)

    # ------------------------------------------------------------------
    # Step 6: build the 36-neuron 2-D population
    # ------------------------------------------------------------------
    tangent_pts_axis = np.linspace(-1.0, 1.0, 6)
    fw_2d, ew_2d, th_2d = tune_2d_population(tangent_pts_axis,
                                              tangent_pts_axis)

    res_2d = 80
    x1_lin = np.linspace(-1.3, 1.3, res_2d)
    x2_lin = np.linspace(-1.3, 1.3, res_2d)
    x1_mesh, x2_mesh = np.meshgrid(x1_lin, x2_lin)

    boundary_2d, active_2d = compute_boundary_2d(
        x1_mesh, x2_mesh, fw_2d, ew_2d, th_2d)

    # ------------------------------------------------------------------
    # Step 7: assemble the figure
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 10))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1, 1.1],
                              hspace=0.35, figure=fig)

    # Top row: panels (a), (b), (c)
    top_row = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0],
                                               wspace=0.32)
    ax_a = fig.add_subplot(top_row[0])
    ax_b = fig.add_subplot(top_row[1])
    ax_c = fig.add_subplot(top_row[2])

    # Bottom row: panel (d) left ~60%, panel (e) right ~40%
    bot_row = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1],
                                               width_ratios=[3, 2],
                                               wspace=0.3)

    # Panel (d): two stacked sub-panels
    d_inner = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=bot_row[0],
                                               hspace=0.08,
                                               height_ratios=[2, 1])
    ax_d_top = fig.add_subplot(d_inner[0])
    ax_d_bot = fig.add_subplot(d_inner[1], sharex=ax_d_top)
    plt.setp(ax_d_top.get_xticklabels(), visible=False)

    # Panel (e): 3-D axis
    ax_e = fig.add_subplot(bot_row[1], projection="3d")

    # ---- draw each panel ----
    plot_single_neuron_threshold(ax_a)
    plot_population_boundary(ax_b, x_grid, feedforward_w, encoding_w, thresh)
    plot_boundary_with_precision(ax_c, x_grid, feedforward_w, encoding_w,
                                 thresh, decoder_w)
    plot_simulation(ax_d_top, ax_d_bot, time_array, input_signal,
                    readout, spike_times, feedforward_w, encoding_w, thresh)
    plot_3d_boundary_surface(ax_e, x1_mesh, x2_mesh, boundary_2d,
                             active_2d, n_neurons=36)

    # ---- panel labels ----
    for ax_obj, label in [(ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)"),
                          (ax_d_top, "(d)"), (ax_e, "(e)")]:
        if label == "(e)":
            ax_obj.text2D(0.02, 0.95, label, transform=ax_obj.transAxes,
                          fontsize=13, fontweight="bold", va="top")
        else:
            ax_obj.text(0.02, 0.95, label, transform=ax_obj.transAxes,
                        fontsize=13, fontweight="bold", va="top")

    plt.savefig("figure2.png", dpi=300, bbox_inches="tight")
    plt.savefig("figure2.pdf", bbox_inches="tight")
    print("Saved figure2.png and figure2.pdf")
    plt.show()


if __name__ == "__main__":
    main()
