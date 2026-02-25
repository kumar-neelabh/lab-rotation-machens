# Figure 2: A Rank-1 Inhibitory Population Forms a Stable, Attracting Boundary

**Paper:** Podlaski & Machens (2024), *Approximating Nonlinear Functions With Latent Boundaries in Low-Rank Excitatory-Inhibitory Spiking Networks*, Neural Computation 36, 803--857.

**Location in paper:** Section 2.2 ("Inhibitory Neurons Form Stable, Attracting Boundaries") through Section 2.3 ("The Boundary Determines the Input-Output Mapping").

Figure 2 is the central illustration of the paper's core concept: how a population of inhibitory LIF neurons with rank-1 connectivity generates a stable, convex boundary in input-output space. The figure progresses from a single neuron (panel a) to a population (panels b--d) and finally to the multi-dimensional generalization (panel e).

---

## Panel (a): Single Inhibitory Neuron in Input-Output Space

### What is shown

A 2D plot with axes $x$ (filtered input) and $y$ (latent variable / readout). A single inhibitory neuron's spike threshold is drawn as a solid blue line in this $(x, y)$-space. The space is divided into two regions:

- **Subthreshold set** (white region below the line): where $V_1 < T_1$.
- **Suprathreshold set** (blue shaded region above the line): where $V_1 \geq T_1$.

Two types of arrows annotate the dynamics:

- **Gray arrows** pointing downward toward $y = 0$: the leak dynamics ($\dot{y} = -y$), which always drive the readout toward zero.
- **A blue downward arrow** at the boundary: the instantaneous effect of a spike, which sends $y \to y + D_1$ (a negative jump, since $D_1 < 0$). A dotted blue line shows the post-spike reset position.

The normal vector $(F_1, E_1)$ to the threshold line is labeled, confirming the line's equation $F_1 x + E_1 y = T_1$.

### Key mathematical relationships

The threshold line is defined by the voltage equation (Eq. 2.10):

$$V_1 = F_1\, x + E_1\, y = T_1$$

This is a linear boundary in $(x, y)$-space with slope $-F_1/E_1$ and intercept $T_1/E_1$. The normal vector $(F_1, E_1)$ points into the suprathreshold region.

When the boundary is reached, the spike resets $y$ according to Eq. 2.15:

$$y \leftarrow y + D_1 \quad (D_1 < 0)$$

Between spikes, $y$ decays exponentially toward zero:

$$\dot{y} = -y$$

### Conceptual takeaway

A single inhibitory neuron partitions the 2D input-output space into two half-planes. The dynamics are attracted *toward* the boundary: the leak pushes $y$ upward (toward the line from below), while spikes push $y$ back down. This creates a self-correcting cycle that keeps the readout near the threshold line, forming the basis for a stable code.

---

## Panel (b): Multiple Neurons Form a Piecewise-Linear Concave Boundary

### What is shown

The same $(x, y)$-space, now with $N = 10$ inhibitory neurons, each drawn as a differently colored line segment. Each neuron contributes one linear piece to the overall boundary. A dotted gray curve shows the target concave function:

$$y = -f_{\text{cvx}}(x) = -x^2 - \tfrac{1}{2}$$

The colored threshold lines have been tuned (see Appendix C of the paper) so that they tile the boundary, each covering a different segment of the input range. The envelope of these lines forms a piecewise-linear approximation to the smooth quadratic.

### Key mathematical relationships

Each neuron $i$ defines a threshold line $F_i x + E_i y = T_i$ (Eq. 2.10). The population boundary is the pointwise minimum (most restrictive constraint), which traces out the *upper envelope* of the individual thresholds when viewed from the subthreshold side. Formally, the boundary is:

$$y = -f_{\text{cvx}}(x) = \min_i \frac{T_i - F_i\, x}{E_i}$$

Since each linear piece $\frac{T_i - F_i x}{E_i}$ is affine in $x$, and the minimum of affine functions is concave, this confirms that the boundary is a concave (negative convex) function of $x$ (Eq. 2.17).

### Conceptual takeaway

Multiple neurons collaboratively tile the input space, each "owning" a segment of the boundary. The piecewise-linear structure means more neurons yield a finer approximation to any smooth concave target function. The parameters $(F_i, E_i, T_i)$ must be carefully tuned; random parameters would leave some neurons silent (their thresholds buried in the suprathreshold set).

---

## Panel (c): The Composite Boundary and Output Precision

### What is shown

A schematic view of the full population boundary (solid blue line) separating the input-output space into:

- **Convex subthreshold set** (below): the region where *all* neurons satisfy $V_i < T_i$.
- **Suprathreshold set** (above): the region where *at least one* neuron satisfies $V_i \geq T_i$.

Gray shading between the boundary and a lower curve illustrates the **output precision** -- the band within which the readout $y$ oscillates due to discrete spiking. The width of this band varies across $x$ because different neurons (with different decoder magnitudes $|D_i|$) are active at different input values.

### Key mathematical relationships

The output at any input $x$ takes values in the interval (Eq. 2.18):

$$y \in \bigl[-f_{\text{cvx}}(x) + D(x),\; -f_{\text{cvx}}(x)\bigr]$$

where $D(x) \leq 0$ is the decoder weight of the neuron active at input $x$. The upper bound $-f_{\text{cvx}}(x)$ is the threshold (boundary); the lower bound $-f_{\text{cvx}}(x) + D(x)$ is the post-spike reset value. The precision (band width) at input $x$ is $|D(x)|$.

### Conceptual takeaway

The spiking network does not produce a sharp, continuous input-output function. Instead, it maintains the readout within a precision band around the ideal boundary. Smaller decoder magnitudes $|D_i|$ yield higher precision (tighter band) but require higher firing rates to maintain the readout. This highlights a fundamental rate-precision tradeoff: precision can be controlled per-neuron through the decoder weights.

---

## Panel (d): Temporal Simulation -- Input Sweep and Spike Raster

### What is shown

Two vertically stacked time-series plots for a simulation of the $N = 10$ neuron network from panels (b)--(c), driven by a time-varying input that sweeps from $x = -1$ to $x = 1$. Time is in units of the membrane time constant $\tau$.

**Top panel:**
- Light gray trace: the input $x(t)$.
- Dashed black line: the true boundary $-f_{\text{cvx}}(x)$, plotted as a function of time (via the time-varying $x$).
- Solid dark gray trace: the actual spiking network output $y(t)$.

The output closely tracks the dashed boundary, oscillating in a narrow band just below it.

**Bottom panel:**
- A spike raster plot, with each row corresponding to one of the 10 neurons (color-coded as in panel b). Vertical tick marks indicate spike times.

The raster reveals a striking pattern: for each value of the input $x$, only a **single neuron** fires. As $x$ sweeps across the input range, the active neuron switches sequentially, reflecting the tiling of the boundary by individual neurons.

### Key mathematical relationships

The dynamics follow the two regimes of Eq. 2.15:
- Between spikes: $\dot{y} = -y$, so $y$ decays toward zero (upward, toward the boundary).
- At a spike of neuron $i$: $y \leftarrow y + D_i$, jumping the output back down.

The one-neuron-at-a-time pattern arises because the boundary is deterministic and each input $x$ maps uniquely to a single neuron whose threshold is exposed at the population boundary. The decoder function $D(x)$ selects the active neuron's decoder weight.

### Conceptual takeaway

This panel demonstrates the full dynamical behavior of the inhibitory boundary network in action. Key observations:

1. **Faithful tracking**: the spiking output $y(t)$ faithfully follows the ideal boundary $-f_{\text{cvx}}(x)$ with high precision.
2. **Stereotyped spike trains**: in the deterministic regime (no noise), each input is coded by exactly one neuron, producing a one-to-one map from input regions to neurons.
3. **Temporal coding**: the inter-spike intervals encode the local distance between the boundary and zero -- inputs where the boundary is far from zero produce lower firing rates (longer ISIs), while inputs near zero produce higher rates.

---

## Panel (e): Extension to Two-Dimensional Input -- A Convex Surface Boundary

### What is shown

A 3D surface plot with axes $x_1$, $x_2$ (two input dimensions) and $y$ (output / latent variable). The surface is composed of $N = 36$ colored planar segments, each belonging to one inhibitory neuron. Together, these segments tile a smooth, downward-curving (concave) surface -- a negative convex function $y = -f_{\text{cvx}}(x_1, x_2)$.

Each colored planar patch corresponds to the threshold of a single neuron, $\mathbf{F}_i^\top \mathbf{x} + E_i\, y = T_i$, restricted to the region of input space where that neuron forms the active boundary.

### Key mathematical relationships

The voltage inequality for multi-dimensional input (Eq. 2.16):

$$V_i = \mathbf{F}_i^\top \mathbf{x} + E_i\, y \leq T_i$$

defines a hyperplane in $(x_1, x_2, y) \in \mathbb{R}^3$. The intersection of all $N = 36$ subthreshold half-spaces forms a convex set, whose boundary is the piecewise-linear concave surface:

$$y = -f_{\text{cvx}}(\mathbf{x}) = \min_i \frac{T_i - \mathbf{F}_i^\top \mathbf{x}}{E_i}$$

Each planar facet in the figure corresponds to one term in this minimum. The convexity of the subthreshold set (equivalently, the concavity of the boundary surface) is guaranteed by construction: it is the intersection of half-spaces, which is always convex.

### Conceptual takeaway

The framework generalizes seamlessly from 1D to multi-dimensional inputs. With $M$-dimensional input, each neuron's threshold is a hyperplane in $\mathbb{R}^{M+1}$, and the population boundary becomes a piecewise-linear concave hypersurface. The number of neurons needed grows with the complexity of the target function and the dimensionality of the input: a smooth boundary in $\mathbb{R}^{M+1}$ requires more facets (neurons) to approximate well, analogous to polyhedral approximation of smooth convex bodies.

---

## Cross-Panel Synthesis

Figure 2 tells a complete story through progressive generalization:

| Panel | Scope | Dimensionality | Key Point |
|-------|-------|----------------|-----------|
| (a) | 1 neuron | $(x, y) \in \mathbb{R}^2$ | A single threshold = a line; leak attracts toward boundary, spikes repel |
| (b) | 10 neurons | $(x, y) \in \mathbb{R}^2$ | Multiple thresholds tile a piecewise-linear concave boundary |
| (c) | Population | $(x, y) \in \mathbb{R}^2$ | Convex subthreshold set; output precision band from discrete spiking |
| (d) | 10 neurons (simulation) | Time series | Output tracks boundary; each input coded by one neuron |
| (e) | 36 neurons | $(x_1, x_2, y) \in \mathbb{R}^3$ | Generalization to multi-dimensional input as a convex surface |

The unifying insight is that **inhibitory rank-1 connectivity turns each neuron's spike threshold into a geometric constraint in input-output space**, and the population collectively enforces a stable, convex boundary that serves as the network's input-output function. This boundary perspective -- rather than the traditional rate-coding or feature-detector view -- is the foundation upon which the rest of the paper builds.
