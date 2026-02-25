# Section 2: Equations of the Dynamical System

**Paper:** Podlaski & Machens (2024), *Approximating Nonlinear Functions With Latent Boundaries in Low-Rank Excitatory-Inhibitory Spiking Networks*, Neural Computation 36, 803--857.

This document catalogs every numbered equation from Section 2 ("Spiking Thresholds Form Convex Boundaries in Latent Space"), organized by subsection.

---

## 2.1 Rank-1 Connectivity Generates a Latent Variable

### Eq. 2.1 -- LIF membrane potential dynamics

$$
\tau \dot{V}_i(t) = -V_i(t) + F_i\, c(t) + \sum_{j=1}^{N} W_{ij}\, s_j(t) + b_i
$$

The membrane potential $V_i$ of the $i$-th leaky integrate-and-fire (LIF) neuron evolves under a leak current, a feedforward input $c(t)$ weighted by $F_i$, recurrent spike trains $s_j(t)$ weighted by the synaptic matrix $W_{ij}$, and a constant background input $b_i$. The time constant $\tau$ is set to 1 (unit of time = $\tau$, with $\tau = 10\,\text{ms}$ in simulations). Each spike train is a sum of delta functions: $s_i(t) = \sum_f \delta(t - t_i^f)$.

### Eq. 2.2 -- Voltage reset

$$
V_{i,\text{reset}} = T_i - W_{ii}
$$

The diagonal element $W_{ii}$ of the weight matrix absorbs the post-spike voltage reset. The neuron's effective threshold is $T_i = T - b_i$.

### Eq. 2.3 -- Filtered (exponentially convolved) input

$$
\dot{x}(t) = -x(t) + c(t)
$$

The raw input $c(t)$ is convolved with a one-sided exponential kernel $h(t) = H(t)\exp(-t)$ to produce the filtered input $x(t)$.

### Eq. 2.4 -- Filtered spike trains

$$
\dot{r}_i(t) = -r_i(t) + s_i(t)
$$

Each spike train $s_i(t)$ is filtered in the same way, yielding $r_i(t)$, interpretable as an instantaneous firing rate or postsynaptic potential.

### Eq. 2.5 -- Integrated voltage equation

$$
V_i = F_i\, x + \sum_{j=1}^{N} W_{ij}\, r_j
$$

Integrating Eq. 2.1 (with $\tau=1$) using the filtered variables from Eqs. 2.3--2.4 gives the membrane potential as a static function of the filtered input and filtered spike trains.

### Eq. 2.6 -- Rank-1 weight decomposition

$$
W_{ij} = E_i\, D_j
$$

The recurrent weight matrix is assumed to have rank 1, factored into encoding weights $E_i$ and decoding weights $D_j$.

### Eq. 2.7 -- Voltage with rank-1 weights (expanded)

$$
V_i = F_i\, x + \sum_{j=1}^{N} E_i\, D_j\, r_j
$$

Substituting the rank-1 decomposition into the integrated voltage.

### Eq. 2.8 -- Voltage with rank-1 weights (factored)

$$
V_i = F_i\, x + E_i \left( \sum_{j=1}^{N} D_j\, r_j \right)
$$

The encoding weight $E_i$ factors out of the sum, revealing that all neurons share a common latent signal.

### Eq. 2.9 -- Latent variable (readout) definition

$$
y = \sum_{j=1}^{N} D_j\, r_j
$$

The latent variable $y$ is a linear readout of the filtered spike trains, weighted by the decoding weights. It fully characterizes the recurrent contribution to every neuron's voltage.

### Eq. 2.10 -- Voltage in terms of the latent variable

$$
V_i = F_i\, x + E_i\, y
$$

Each neuron's membrane potential is a linear function of the filtered input $x$ and the latent variable $y$. Knowledge of $(x, y)$ suffices to determine all voltages and spike trains.

---

## 2.2 Inhibitory Neurons Form Stable, Attracting Boundaries

### Eq. 2.11 -- Inhibitory sign constraint on weights

$$
W_{ij} = E_i\, D_j \leq 0 \quad \forall\, i, j
$$

All recurrent weights in the inhibitory population are non-positive, enforcing Dale's law.

### Eq. 2.12 -- Encoding weights are non-negative

$$
E_i \geq 0 \quad \forall\, i
$$

### Eq. 2.13 -- Decoding weights are non-positive

$$
D_j \leq 0 \quad \forall\, j
$$

Together, Eqs. 2.12--2.13 implement the constraint of Eq. 2.11 and ensure the readout satisfies $y \leq 0$. Each neuron receives negative (inhibitory) feedback from the population.

### Eq. 2.14 -- Readout dynamics

$$
\dot{y} = -y + \sum_{j=1}^{N} D_j\, s_j
$$

The latent variable $y$ undergoes leaky integration of the weighted spike trains.

### Eq. 2.15 -- Two dynamical regimes (leak vs. spike)

$$
\dot{y} = -y
$$
$$
y \leftarrow y + D_i \quad \text{if} \quad V_i = F_i\, x + E_i\, y \geq T_i
$$

Between spikes the readout decays toward zero (leak). When neuron $i$ reaches threshold, the readout jumps by $D_i < 0$ (downward), returning to the subthreshold region.

---

## 2.3 The Boundary Determines the Input-Output Mapping

### Eq. 2.16 -- Voltage inequality for multi-dimensional input

$$
V_i = \mathbf{F}_i^\top \mathbf{x} + E_i\, y \leq T_i
$$

Generalizes Eq. 2.10 to $M$-dimensional inputs $\mathbf{x} = (x_1, x_2, \ldots, x_M)$, where $\mathbf{F}_i$ is now a vector. Each neuron's threshold defines a hyperplane in $(\mathbf{x}, y) \in \mathbb{R}^{M+1}$.

### Eq. 2.17 -- Convex boundary function

$$
y = -f_{\text{cvx}}(\mathbf{x})
$$

The intersection of all neurons' subthreshold half-spaces forms a convex set whose boundary is a piecewise-linear concave function of the inputs ($-f_{\text{cvx}}$ with $f_{\text{cvx}}$ convex).

### Eq. 2.18 -- Output precision interval

$$
y \in \bigl[-f_{\text{cvx}}(\mathbf{x}) + D(\mathbf{x}),\; -f_{\text{cvx}}(\mathbf{x})\bigr]
$$

Due to discrete spiking, the output oscillates within a band around the boundary. The width of this band at input $\mathbf{x}$ equals $|D(\mathbf{x})|$, the magnitude of the decoder of the neuron active at that input.

---

## 2.4 The Boundary Determines the Latent Dynamics

### Eq. 2.19 -- Latent dynamics via individual neurons (indicator-function form)

$$
\dot{y} = -y + \sum_{i=1}^{N} D_i\, \mathcal{I}\!\bigl(\mathbf{F}_i^\top \mathbf{x} + E_i\, y - T_i\bigr)
$$

The indicator function $\mathcal{I}(z) = \infty$ if $z \geq 0$ and $\mathcal{I}(z) = 0$ otherwise encodes the hard spiking threshold. It can be understood as $\mathcal{I}(z) = \lim_{\Delta t \to 0} H(z)/\Delta t$.

### Eq. 2.20 -- Latent dynamics via the global boundary

$$
\dot{y} = -y + D(\mathbf{x})\,\mathcal{I}\!\bigl(B(\mathbf{x}, y)\bigr)
$$

An equivalent rewriting in terms of the population-level boundary function $B$ and decoder function $D(\mathbf{x})$. Mathematically equivalent to Eq. 2.19.

### Eq. 2.21 -- Boundary function

$$
B(\mathbf{x}, y) = y + f_{\text{cvx}}(\mathbf{x})
$$

Setting $B(\mathbf{x}, y) = 0$ recovers the boundary $y = -f_{\text{cvx}}(\mathbf{x})$.

---

## 2.5 Excitatory Neurons Form Unstable, Repellent Boundaries

### Eq. 2.22 -- Excitatory sign constraint on weights

$$
W_{ij} = E_i\, D_j \geq 0
$$

All recurrent weights in the excitatory population are non-negative.

### Eq. 2.23 -- Encoding weights are non-negative

$$
E_i \geq 0 \quad \forall\, i
$$

### Eq. 2.24 -- Decoding weights are non-negative

$$
D_j \geq 0 \quad \forall\, j
$$

The readout is constrained to $y \geq 0$, and each spike provides positive feedback, making the boundary unstable (repellent).

### Eq. 2.25 -- Excitatory boundary

$$
y = -f_{\text{cvx}}(\mathbf{x})
$$

Formally identical to Eq. 2.17, but now the boundary is unstable: the leak drives $y$ away from it toward zero, and spikes drive $y$ further into the suprathreshold regime.

### Eq. 2.26 -- Self-reset diagonal term

$$
W_{ii} = E_i\, D_i - \mu
$$

A diagonal offset $\mu > 0$ is added to provide a soft refractory period / self-reset for excitatory neurons, partially breaking strict rank-1 structure but stabilizing the dynamics.

---

## 2.6 The Inhibitory Boundary Can Stabilize the Excitatory Boundary

### Eqs. 2.27--2.28 -- Coupled E/I LIF equations

$$
\dot{V}_i^I = -V_i^I + F_i^I\, c(t) + \sum_{j=1}^{N_E} W_{ij}^{IE}\, s_j^E(t) + \sum_{j=1}^{N_I} W_{ij}^{II}\, s_j^I(t)
$$

$$
\dot{V}_i^E = -V_i^E + F_i^E\, c(t) + \sum_{j=1}^{N_E} W_{ij}^{EE}\, s_j^E(t) + \sum_{j=1}^{N_I} W_{ij}^{EI}\, s_j^I(t)
$$

Membrane potential dynamics for inhibitory ($I$) and excitatory ($E$) populations with $N_I$ and $N_E$ neurons, respectively. Self-connections ($W^{II}$, $W^{EE}$) and cross-connections ($W^{IE}$, $W^{EI}$) are present.

### Eqs. 2.29--2.32 -- Rank-1 connectivity within and across populations

$$
W_{ij}^{II} = E_i^{II}\, D_j^I \leq 0
$$

$$
W_{ij}^{IE} = E_i^{IE}\, D_j^E \geq 0
$$

$$
W_{ij}^{EI} = E_i^{EI}\, D_j^I \leq 0
$$

$$
W_{ij}^{EE} = E_i^{EE}\, D_j^E \geq 0
$$

Each sub-matrix is rank-1 and obeys Dale's law. Cross-connections share decoders with the self-connections (i.e., $D_j^I$ is used for both $W^{II}$ and $W^{EI}$; $D_j^E$ for both $W^{EE}$ and $W^{IE}$). All encoding weights are positive. The result is a rank-2 EI network.

### Eqs. 2.33--2.34 -- Latent readouts for each population

$$
y^I = \sum_{j=1}^{N_I} D_j^I\, r_j^I
$$

$$
y^E = \sum_{j=1}^{N_E} D_j^E\, r_j^E
$$

Two latent variables: $y^I \leq 0$ (inhibitory) and $y^E \geq 0$ (excitatory).

### Eqs. 2.35--2.36 -- Integrated voltages for the EI network

$$
V_i^I = F_i^I\, x + E_i^{IE}\, y^E + E_i^{II}\, y^I \leq T_i^I
$$

$$
V_i^E = F_i^E\, x + E_i^{EE}\, y^E + E_i^{EI}\, y^I \leq T_i^E
$$

Each neuron's voltage is now a function of the input $x$ and *both* latent variables. The input-output space is three-dimensional: $(x, y^E, y^I) \in \mathbb{R}^3$, and neural thresholds become planes.

### Eqs. 2.37--2.38 -- Two-dimensional latent dynamics

$$
\dot{y}^I = -y^I + \sum_{i=1}^{N_I} D_i^I\, \mathcal{I}\!\bigl(F_i^I\, x + E_i^{IE}\, y^E + E_i^{II}\, y^I - T_i^I\bigr)
$$

$$
\dot{y}^E = -y^E + \sum_{i=1}^{N_E} D_i^E\, \mathcal{I}\!\bigl(F_i^E\, x + E_i^{EE}\, y^E + E_i^{EI}\, y^I - T_i^E\bigr)
$$

The dynamics of the two readouts. The inhibitory population can be viewed as receiving 2D input $(x, y^E)$; the excitatory population receives $(x, y^I)$. These reduce to stable (I) and unstable (E) boundaries in the 3D space $(x, y^E, y^I)$.

### Eqs. 2.39--2.40 -- Boundary-form dynamics for the EI network

$$
\dot{y}^I = -y^I + D^I(x, y^E)\,\mathcal{I}\!\bigl(B^I(x, y^E, y^I)\bigr)
$$

$$
\dot{y}^E = -y^E + D^E(x, y^I)\,\mathcal{I}\!\bigl(B^E(x, y^E, y^I)\bigr)
$$

where the boundary functions are:

$$
B^I(x, y^E, y^I) = f_{\text{cvx}}^I(x, y^E) + y^I
$$

$$
B^E(x, y^E, y^I) = f_{\text{cvx}}^E(x, y^I) + y^E
$$

The inhibitory boundary $y^I = -f_{\text{cvx}}^I(x, y^E)$ is a stable attractor; the excitatory boundary $y^E = -f_{\text{cvx}}^E(x, y^I)$ is an unstable repeller. Their intersection determines the network's fixed point.

### Eq. 2.41 -- Local stability condition (single E, single I neuron)

$$
\frac{E_1^{IE}}{E_1^{II}} > \frac{E_1^{EE}}{E_1^{EI}}
$$

The inhibitory boundary must have a steeper slope than the excitatory boundary in $(y^E, |y^I|)$-space. This is analogous to the determinant condition in 2D linear stability analysis. When satisfied, the dynamics exhibit a stable limit cycle (or fixed point in the small-decoder limit) around the boundary intersection.

---

## 2.7 The Rank-2 EI Network Can Approximate Arbitrary Nonlinear Functions

### Eq. 2.42 -- Inhibitory boundary (specific parametric form)

$$
y^I = -f_{\text{cvx}}^I(x, y^E) = -p(x) - a\, y^E
$$

where $p(x)$ is a convex function and $a > 0$ is a constant (stability requires $a > 1$; the paper uses $a = 2$).

### Eq. 2.43 -- Excitatory boundary (specific parametric form)

$$
y^E = -f_{\text{cvx}}^E(x, y^I) = -q(x) - y^I
$$

where $q(x)$ is a convex function.

### Eq. 2.44 -- Substituting the I-boundary into the E-boundary

$$
y^E = -q(x) - y^I
$$

At the intersection of the two boundaries, the inhibitory readout $y^I$ can be eliminated.

### Eq. 2.45 -- After substitution

$$
y^E = -q(x) + p(x) + a\, y^E
$$

Inserting $y^I = -p(x) - a\,y^E$ from Eq. 2.42 into Eq. 2.44.

### Eq. 2.46 -- Excitatory readout as difference of convex functions

$$
y^E = q(x) - p(x)
$$

Rearranging Eq. 2.45 (with $a = 2$) yields the excitatory latent variable as the difference of two convex functions. Since any continuous function with bounded second derivative can be expressed as a difference of two convex functions (DC decomposition), this makes the rank-2 EI network a **universal function approximator**.

### Eq. 2.47 -- Inhibitory readout as difference of convex functions

$$
y^I = p(x) - 2q(x)
$$

Similarly, the inhibitory readout is also a difference of convex functions.

---

## Summary

Section 2 builds the framework in layers:

1. **Rank-1 connectivity** (Eqs. 2.1--2.10) reduces an $N$-neuron spiking network to dynamics in a 2D input-output space $(x, y)$.
2. **Inhibitory populations** (Eqs. 2.11--2.21) form stable, attracting convex boundaries in this space.
3. **Excitatory populations** (Eqs. 2.22--2.26) form unstable, repellent convex boundaries.
4. **Coupled EI networks** (Eqs. 2.27--2.41) combine both into a rank-2 system where the inhibitory boundary stabilizes the excitatory boundary, with dynamics converging to the intersection.
5. **Universal approximation** (Eqs. 2.42--2.47) shows the network output equals $q(x) - p(x)$, a difference of convex functions (DC decomposition), capable of representing any sufficiently smooth nonlinear function.
