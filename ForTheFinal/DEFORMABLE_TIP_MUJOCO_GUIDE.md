# Deformable Distal Tip Modeling & MuJoCo Transfer Guide (Version C)

This document explains **(1)** the exact mathematical and numerical formulation used to simulate the deformable distal fingertip in MATLAB ([sim_version_c_deformable.m](file:///c:/Users/juang/OneDrive%20-%20Florida%20State%20University/FSU/Fall%202026/Advanced%20Dynamics/Adv%20Dynamics%20Project/sim_version_c_deformable.m)), **(2)** how to transfer that model cleanly into the team's MuJoCo simulation (`base.py`) while preserving 1-to-1 physical equivalence, and **(3)** a step-by-step **Implementation Plan** with concrete verification targets for MATLAB-vs-MuJoCo cross-validation.

---

## Part 1 — How the Deformable Tip Is Simulated in MATLAB

### 1.1 Physical Concept & Generalized Coordinates

Each of the three identical fingers ($k \in \{1, 2, 3\}$, mounted $120^\circ$ apart at palm radius $R = 45\text{ mm}$) moves in its vertical radial plane $(r, z)$ and has **4 generalized coordinates**:

$$\mathbf{q}_k = \begin{bmatrix} \theta_{k,1} \\ \theta_{k,2} \\ \theta_{k,3} \\ \delta_k \end{bmatrix}, \qquad \dot{\mathbf{q}}_k = \begin{bmatrix} \dot{\theta}_{k,1} \\ \dot{\theta}_{k,2} \\ \dot{\theta}_{k,3} \\ \dot{\delta}_k \end{bmatrix}$$

- $\theta_{k,1}, \theta_{k,2}, \theta_{k,3}$ are the relative revolute joint angles (flat horizontal outward $= 0^\circ$, downward/inward curl $< 0^\circ$).
- **$\delta_k$** is the **unactuated axial deformation coordinate** of the distal segment (Link 3), representing axial shortening along Link 3's centerline:
  - $\delta_k > 0$: **compression** (Link 3 shortens under pinch contact force).
  - $\delta_k < 0$: **extension / tension** (Link 3 stretches slightly under gravity when hanging limp).
- The instantaneous effective length and center of mass (COM) distance of Link 3 are:

$$l_{3,\text{eff}}(\delta_k) = l_3 - \delta_k, \qquad l_{c3}(\delta_k) = \frac{l_3 - \delta_k}{2}$$

where $l_1 = l_2 = l_3 = 50\text{ mm}$ and each link has mass $m = 0.040\text{ kg}$ and centroidal planar inertia $I = \frac{1}{12} m l^2 = 8.333 \times 10^{-6}\text{ kg}\cdot\text{m}^2$.

---

### 1.2 Forward Kinematics & Fingertip Contact Jacobian

Defining the cumulative link angles $\phi_1 = \theta_{k,1}$, $\phi_2 = \theta_{k,1} + \theta_{k,2}$, and $\phi_3 = \theta_{k,1} + \theta_{k,2} + \theta_{k,3}$, the distal link's unit axis vector (pointing outward from Joint 3 toward the fingertip) in the local radial plane $(r, z)$ is:

$$\hat{\mathbf{e}}_{3,\text{loc}} = \begin{bmatrix} \cos\phi_3 \\ \sin\phi_3 \end{bmatrix}$$

The fingertip position in the local $(r, z)$ plane is:

$$\mathbf{p}_{\text{tip},\text{loc}}(\mathbf{q}_k) = \begin{bmatrix} R + l_1\cos\phi_1 + l_2\cos\phi_2 + (l_3 - \delta_k)\cos\phi_3 \\ l_1\sin\phi_1 + l_2\sin\phi_2 + (l_3 - \delta_k)\sin\phi_3 \end{bmatrix}$$

Differentiating with respect to $\mathbf{q}_k$ gives the $2 \times 4$ local fingertip Jacobian $\mathbf{J}_{\text{tip},\text{loc}} = \partial \mathbf{p}_{\text{tip},\text{loc}} / \partial \mathbf{q}_k$. Critically, its **4th column** (corresponding to $\delta_k$) is:

$$\frac{\partial \mathbf{p}_{\text{tip},\text{loc}}}{\partial \delta_k} = \begin{bmatrix} -\cos\phi_3 \\ -\sin\phi_3 \end{bmatrix} = -\hat{\mathbf{e}}_{3,\text{loc}}$$

Rotating from the finger's radial plane into the 3D world frame via $\mathbf{R}_z(\gamma_k)$ gives the 3D fingertip position $\mathbf{p}_{\text{tip},k} \in \mathbb{R}^3$ and 3D Jacobian $\mathbf{J}_{k,w} \in \mathbb{R}^{3\times 4}$ (`coupled_ode_def`, lines 688–696), whose 4th column is $-\hat{\mathbf{e}}_{3,k} \in \mathbb{R}^3$.

---

### 1.3 Euler-Lagrange Equations of Motion & Kelvin-Voigt Compliance

The deformable distal segment is modeled as a **1-DOF axial Kelvin-Voigt viscoelastic element** (linear spring $k_s$ in parallel with viscous damper $c_s$) integrated directly into the Lagrangian $L = T - V$ (`derive_eom_def_symbolic`, lines 1351–1371):

1. **Kinetic Energy** (includes axial translational velocity of Link 3's COM $\dot{\mathbf{r}}_3$, which depends on $\dot{\delta}_k / 2$):
   $$T_k = \frac{1}{2} m \left( \|\dot{\mathbf{r}}_1\|^2 + \|\dot{\mathbf{r}}_2\|^2 + \|\dot{\mathbf{r}}_3\|^2 \right) + \frac{1}{2} I \left( \dot{\phi}_1^2 + \dot{\phi}_2^2 + \dot{\phi}_3^2 \right)$$

2. **Potential Energy** (gravitational potential of all 3 links plus axial elastic strain energy):
   $$V_k = \underbrace{m g \left( z_{c1} + z_{c2} + z_{c3}(\delta_k) \right)}_{V_{\text{grav}}} + \underbrace{\frac{1}{2} k_s \delta_k^2}_{V_{\text{elastic}}}$$

3. **Non-Conservative Generalized Forces** (motor torques $\tau_{k,i}$ act **only** on the 3 revolute joints; $\delta_k$ is purely passive):
   $$\mathbf{Q}_k = \begin{bmatrix} \tau_{k,1} - b_1 \dot{\theta}_{k,1} \\ \tau_{k,2} - b_2 \dot{\theta}_{k,2} \\ \tau_{k,3} - b_3 \dot{\theta}_{k,3} \\ -c_s \dot{\delta}_k \end{bmatrix} + \mathbf{J}_{k,w}^T \mathbf{F}_{c,k}$$

4. **Resulting Coupled 4-DOF Finger EOM**:
   $$\mathbf{M}(\mathbf{q}_k)\ddot{\mathbf{q}}_k = \mathbf{f}(\mathbf{q}_k, \dot{\mathbf{q}}_k, \boldsymbol{\tau}_k) + \mathbf{J}_{k,w}^T \mathbf{F}_{c,k}$$

Extracting the **4th row** (the $\delta_k$ equation of motion) reveals the exact physics governing tip compression:

$$\underbrace{\frac{m}{4} \ddot{\delta}_k + (\text{inertial coupling with } \ddot{\theta}_{1..3})}_{\text{axial inertia } (M_{44} = m/4)} + c_s \dot{\delta}_k + k_s \delta_k = \underbrace{\frac{m g}{2}\sin\phi_3}_{\text{self-weight projection}} + \underbrace{(\text{centrifugal terms})}_{\propto \dot{\phi}_i^2} + \underbrace{\left(-\hat{\mathbf{e}}_{3,k} \cdot \mathbf{F}_{c,k}\right)}_{Q_{\delta,\text{contact}}}$$

Key physical consequences of this equation:
- **Virtual work drives compression automatically**: Whenever the grasped object exerts a 3D contact force $\mathbf{F}_{c,k}$ on fingertip $k$, its inward axial component $-\hat{\mathbf{e}}_{3,k} \cdot \mathbf{F}_{c,k} > 0$ compresses the tip ($\delta_k > 0$), storing elastic strain energy $V_e = \frac{1}{2}k_s \delta_k^2$ and dissipating impact energy through $-c_s \dot{\delta}_k$.
- **Exact analytical limp-drop equilibrium**: When hanging straight down ($\phi_3 = -90^\circ$, $\sin\phi_3 = -1$, $\mathbf{F}_{c,k} = \mathbf{0}$), static equilibrium reduces to $k_s \delta_{\text{eq}} = -\frac{m g}{2}$, giving:
  $$\delta_{\text{eq}} = -\frac{m g}{2 k_s} = -\frac{0.040 \times 9.81}{2 \times 600} = -0.32700\text{ mm}$$
- **Quasi-static pinch compression**: During steady hold against a normal force $F_n$, the axial projection $F_{\text{axial}} = -\hat{\mathbf{e}}_{3,k}\cdot\mathbf{F}_{c,k}$ produces $\delta_k \approx F_{\text{axial}} / k_s$.

---

### 1.4 Two-Stage Series Compliance: Structural Tip vs. Surface Contact Pad

In MATLAB, fingertip-to-object contact uses a **compliant surface pad** ($r_{\text{tip}} = 8\text{ mm}$) governed by the Hunt-Crossley normal law and regularized Coulomb friction (`contact_3d_def`):

$$p_k = (r_{\text{tip}} + R_o) - \|\mathbf{p}_{\text{tip},k} - \mathbf{p}_o\|, \qquad f_{n,k} = \max\!\left(0,\; k_c p_k^{3/2} + c_c p_k \dot{p}_k\right)$$

$$\mathbf{f}_{t,k} = -\mu f_{n,k} \tanh\!\left(\frac{\|\mathbf{v}_{t,k}\|}{v_\epsilon}\right) \hat{\mathbf{v}}_{t,k}$$

Physically, the fingertip behaves as **two compliances in series**:
1. **Stiff local contact surface** ($k_c = 1.5 \times 10^5\text{ N/m}^{3/2}$, $c_c = 8.0 \times 10^3\text{ N}\cdot\text{s/m}^2$): keeps surface interpenetration tiny ($p_k < 0.8\text{ mm}$), preventing non-physical tunneling through the sphere.
2. **Soft structural distal segment** ($k_s = 600\text{ N/m}$, $c_s = 8.0\text{ N}\cdot\text{s/m}$): absorbs **~85–90% of the physical compliance** ($\delta_k \approx 4.34\text{ mm}$ at $F_n = 2.70\text{ N}$), acting as the soft elastomer fingertip.

---

### 1.5 Parameter Justification & Verified MATLAB Reference Benchmarks

- **`ks = 600 N/m`**: Matches soft Shore 00–30 silicone fingertips in Ma et al. (2023) ($E \approx 0.27\text{ MPa}$, effective cross-section $A \approx \pi(6\text{ mm})^2 \approx 1.1\times 10^{-4}\text{ m}^2$, $l_3 = 50\text{ mm} \Rightarrow k_s \approx EA/l_3 \approx 600\text{ N/m}$).
- **`cs = 8.0 N·s/m`**: Kelvin-Voigt viscoelastic damping following Namima et al. (2009). With $M_{44} = m/4 = 0.010\text{ kg}$, critical damping is $c_{\text{crit}} = 2\sqrt{k_s M_{44}} = 4.90\text{ N}\cdot\text{s/m}$, so $c_s = 8.0\text{ N}\cdot\text{s/m}$ yields damping ratio $\zeta = 1.63$ (overdamped silicone that eliminates impact bounce).

**Verified MATLAB Version C Benchmarks** (target metrics for MuJoCo validation):

| Benchmark Test | Metric | Verified MATLAB Value |
| :--- | :--- | :---: |
| **Passive Limp Drop** ($\tau=0, b=0.005, c_s=8.0$) | Terminal axial stretch $\delta_{\text{eq}}$ | **`-0.32700 mm`** (err `5.06e-14 mm`) |
| **Passive Limp Drop** | Work-energy balance residual $\|E + W_{\text{damp}} - E(0)\|$ | **`3.69 nJ`** |
| **Undamped Free Drop** ($\tau=0, b=0, c_s=0$) | Max relative energy drift $\|\Delta E\| / \Delta T$ | **`3.11 × 10⁻⁹`** |
| **Sphere Grasp** (Contact-triggered PD, $R_o=30\text{ mm}, m_o=80\text{ g}$) | Simultaneous 3-finger contact time $t_{\text{contact}}$ | **`0.1887 s`** |
| **Sphere Grasp** (Hold phase) | Sphere lift height $\Delta z$ | **`+34.24 mm`** (`F_table = 0 N`) |
| **Sphere Grasp** (Hold phase) | Per-finger normal force $F_n$ / total $\Sigma F_n$ | **`2.704 N`** / **`8.113 N`** |
| **Sphere Grasp** (Hold phase) | Per-finger tangential friction $F_t$ (slip ratio $F_t/F_n$) | **`0.164 N`** (`0.0605` vs $\mu = 0.90$) |
| **Sphere Grasp** (Hold phase) | Distal tip compression $\delta_k$ (all 3 fingers) | **`4.339 mm`** |
| **Sphere Grasp** (Hold phase) | Total elastic strain energy $V_e = \frac{1}{2}k_s \sum \delta_k^2$ | **`16.94 mJ`** |

---

## Part 2 — Transferring the Deformable Tip to MuJoCo

### 2.1 Comparison of Three MuJoCo Modeling Options

| Approach | MuJoCo Mechanism | Pros | Cons | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Option 1: Passive Axial Prismatic (`slide`) Kelvin-Voigt Joint** | Split `f{i}_seg3` into `f{i}_seg3_base` + sliding `f{i}_seg3_tip` connected by unactuated `<joint type="slide" axis="-1 0 0" stiffness="600" damping="8"/>` | **Exact 1-to-1 mathematical match** to MATLAB $\delta_k$, $k_s$, $c_s$, $V_e = \frac{1}{2}k_s \delta_k^2$; included automatically in `data.energy[0]`; runs at real-time speed; direct `qpos` readout of $\delta_k(t)$ | 1D axial compliance only (no Poisson lateral bulging); requires named-joint indexing in `base.py` | **RECOMMENDED** (Primary validation model) |
| **Option 2: Soft Contact Solver (`solref`/`solimp`)** | Tune `solref="-600 -8"` on rigid `f{i}_seg3_geom` | Zero extra DOFs; no Python indexing changes | **Not a true structural DOF**: compliance occurs via visual interpenetration, not link shortening; $V_e$ is not tracked as a joint spring; $\delta_{\text{eq}} = 0$ in limp drop | **Not recommended** for EOM cross-validation |
| **Option 3: 3D Continuum FEM Soft Body (`<flexcomp>`)** | Attach tetrahedral/box `<flexcomp>` elastomer mesh (`young="2.7e5"`, `poisson="0.45"`) to `f{i}_seg3` | Captures full 3D elastomer deformation, lateral bulging, and conformal wrapping on curved surfaces | 10–50× slower; complex contact tuning; no single scalar $\delta_k$ coordinate for 1-to-1 analytical comparison | **Optional Phase 5 extension** after Option 1 validation |

---

### 2.2 Exact Coordinate, Sign-Convention & Inertia Mapping to `base.py`

Inspecting your team's MuJoCo script (`base.py`), notice three critical geometric facts:

1. **Frame & Sign Alignment**:
   - The `palm` body sits at `pos="0 0 {palm_z}" euler="180 0 0"` (rotated $180^\circ$ about world $X$, so palm local $+Z$ points **downward** while world $+Z$ points **upward**).
   - Each finger segment extends along its local **`+X` axis** (`fromto="0 0 0 {L} 0 0"`, tip site at `pos="{L3} 0 0"`).
   - Therefore, placing the passive prismatic joint along **`axis="-1 0 0"`** makes positive joint displacement $q_{\delta,k} > 0$ slide the fingertip **inward toward Joint 3** (shortening the effective distal length to $l_3 - q_{\delta,k}$) — **identical sign convention to MATLAB's $\delta_k > 0$ = compression!**
   - *(Note on hinge angle signs: in `base.py`, `<joint type="hinge" axis="0 -1 0"/>` inside the flipped palm makes positive angles curl downward/inward, opposite in sign to MATLAB's negative curl angles, so $\theta_{\text{MuJoCo}} = -\theta_{\text{MATLAB}}$. For the slide joint, `axis="-1 0 0"` gives $\delta_{\text{MuJoCo}} = +\delta_{\text{MATLAB}}$ with no sign flip!)*

2. **Subtle Mass-Matrix Equivalence (Uniform-Strain Rod vs. Split Rigid Piston)**:
   - In MATLAB, Link 3 undergoes **uniform axial strain**: the tip moves by $-\delta_k$ while the link COM moves by $-\delta_k/2$. This yields effective axial mass $M_{44} = \frac{1}{4}m_3$ and static gravity stretch $\delta_{\text{eq}} = -\frac{m_3 g}{2 k_s}$.
   - In MuJoCo, a rigid sliding child body (`f{i}_seg3_tip`) translates its entire mass $m_{\text{tip}}$ by $-\delta_k$. Splitting Link 3 into a fixed proximal sleeve (`f{i}_seg3_base`, mass $m_{\text{base}}$) and a sliding distal tip (`f{i}_seg3_tip`, mass $m_{\text{tip}}$) with $m_{\text{base}} + m_{\text{tip}} = m_3$ offers two clean choices:

| Split Choice | $m_{\text{base}}$ / $m_{\text{tip}}$ | Static Gravity Stretch $\delta_{\text{eq}}$ | Dynamic Axial Mass $M_{44}$ | Damping Ratio $\zeta$ (at $m_3 = 40\text{ g}$) | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **50 / 50 Lumped-Rod Split** | $0.5\,m_3$ / $0.5\,m_3$ | $-\frac{m_3 g}{2 k_s}$ (**Exact MATLAB match!**) | $0.5\,m_3$ | $\zeta = 1.15$ (overdamped) | **Best overall match** (exact static gravity equilibrium, exact quasi-static pinch $\delta = F_{\text{ax}}/k_s$, exact undeformed COM at $L_3/2$) |
| **75 / 25 Dynamic-Mass Split** | $0.75\,m_3$ / $0.25\,m_3$ | $-\frac{m_3 g}{4 k_s}$ (half of MATLAB) | $0.25\,m_3$ (**Exact MATLAB match!**) | $\zeta = 1.63$ (**Exact MATLAB match!**) | Use if prioritizing high-frequency transient axial impact dynamics over static hanging stretch |

   - Because both splits are overdamped ($\zeta > 1$) and have identical steady-state pinch compression $\delta = F_{\text{axial}}/k_s$, **the 50 / 50 split is recommended** as the primary MuJoCo formulation (and preserves exact static gravity verification in `ENERGY_TEST`).

3. **Collision Geometry Isolation (Crucial)**:
   - Set `contype="0" conaffinity="0"` on `f{i}_seg3_base` (visual sleeve only).
   - Set `contype="{seg3_con}" conaffinity="{seg3_con}"` **ONLY** on `f{i}_seg3_tip_geom` (the sliding tip body).
   - Why: if the non-sliding base sleeve touches the ball, contact forces bypass `f{i}_delta` and act rigidly on Joint 3. Putting collision exclusively on the sliding tip guarantees 100% of the contact wrench passes through the Kelvin-Voigt spring-damper, just like $\mathbf{J}_{k,w}^T \mathbf{F}_{c,k}$ in MATLAB.

---

### 2.3 Drop-In MuJoCo MJCF Structure for Version C

Replace the `f{i}_seg3` block inside `base.py` (lines 106–111) with the split compliant distal segment below:

```python
# Deformable distal tip parameters (matching MATLAB Version C)
TIP_STIFFNESS = 600.0                           # ks [N/m]
TIP_DAMPING   = 8.0                             # cs [N*s/m]
TIP_MIN_DELTA = -0.005                          # Max tension stretch [m] (-5 mm)
TIP_MAX_DELTA =  0.025                          # Max axial compression [m] (+25 mm)
tip_damping   = 0.0 if ENERGY_TEST else TIP_DAMPING
tip_limited   = "false" if ENERGY_TEST else "true"

# 50/50 lumped mass split for Link 3 (exact static gravity stretch & undeformed COM)
M3_BASE = 0.5 * M3
M3_TIP  = 0.5 * M3
I3_HALF = [0.5 * val for val in I3]
```

```xml
<!-- Inside f{i}_seg2 (replaces rigid f{i}_seg3) -->
<body name="f{i}_seg3_base" pos="{L2} 0 0">
    <!-- Rigid proximal half of Link 3 (visual sleeve, no collision) -->
    <inertial pos="{0.25 * L3} 0 0" mass="{M3_BASE}"
              diaginertia="{I3_HALF[0]} {I3_HALF[1]} {I3_HALF[2]}" />
    <joint name="f{i}_j3" />
    <geom name="f{i}_seg3_base_geom" type="capsule"
          fromto="0 0 0 {0.5 * L3} 0 0" size="{SEG_RADIUS * 0.85}"
          contype="0" conaffinity="0" rgba="0.25 0.45 0.25 1" />

    <!-- Sliding deformable distal tip (passive Kelvin-Voigt slide joint) -->
    <body name="f{i}_seg3_tip" pos="{L3} 0 0">
        <!-- COM positioned at -0.25*L3 so combined undeformed COM is at 0.5*L3 -->
        <inertial pos="{-0.25 * L3} 0 0" mass="{M3_TIP}"
                  diaginertia="{I3_HALF[0]} {I3_HALF[1]} {I3_HALF[2]}" />
        <!-- Positive qpos = axial compression along -X (matches MATLAB delta_k > 0) -->
        <joint name="f{i}_delta" type="slide" axis="-1 0 0"
               stiffness="{TIP_STIFFNESS}" springref="0.0"
               damping="{tip_damping}"
               limited="{tip_limited}" range="{TIP_MIN_DELTA} {TIP_MAX_DELTA}" />
        <!-- Hemispherical / short-capsule elastomer tip pad (ONLY colliding geom on Link 3) -->
        <geom name="f{i}_seg3_tip_geom" type="sphere"
              pos="{-SEG_RADIUS} 0 0" size="{SEG_RADIUS}"
              contype="{seg3_con}" conaffinity="{seg3_con}"
              priority="1" condim="4" friction="0.9 0.01 0.001"
              rgba="0.10 0.72 0.32 1" />
        <site name="f{i}_tip" pos="0 0 0" size="0.003" rgba="0.95 0.95 0.95 1" />
    </body>
</body>
```

> **Note on `<default>` joint inheritance**: Because `base.py`'s `<default>` sets `type="hinge" axis="0 -1 0" range="{MIN_ANGLE_DEG} {MAX_ANGLE_DEG}"`, explicitly specifying `type="slide"`, `axis="-1 0 0"`, `damping="{tip_damping}"`, `limited="{tip_limited}"`, and `range="{TIP_MIN_DELTA} {TIP_MAX_DELTA}"` on `f{i}_delta` cleanly overrides every default attribute.

---

### 2.4 Critical Pitfalls & Bugs in `base.py` to Fix During Transfer

1. **Interleaved `qpos` / `qvel` Indexing (Will Break PD Control If Unfixed!)**:
   - Currently `base.py` uses `data.qpos[q_start:q_start + 9]` and `data.qvel[dq_start:dq_start + 9]`.
   - Adding `f1_delta`, `f2_delta`, `f3_delta` expands the finger state from **9 to 12 coordinates**, ordered `[f1_j1, f1_j2, f1_j3, f1_delta, f2_j1, ...]`. Slicing `q_start:q_start + 9` will feed `f1_delta` into Finger 2's PD controller!
   - **Fix**: Index joints explicitly by name using MuJoCo's address lookup:
     ```python
     hinge_names = [f"f{i}_j{j}" for i in (1, 2, 3) for j in (1, 2, 3)]
     delta_names = [f"f{i}_delta" for i in (1, 2, 3)]

     hinge_qpos_adr = np.array([model.joint(n).qposadr[0] for n in hinge_names])
     hinge_dof_adr  = np.array([model.joint(n).dofadr[0]  for n in hinge_names])
     delta_qpos_adr = np.array([model.joint(n).qposadr[0] for n in delta_names])
     delta_dof_adr  = np.array([model.joint(n).dofadr[0]  for n in delta_names])

     # Inside control loop (order-independent and immune to extra DOFs):
     q_curr  = data.qpos[hinge_qpos_adr]
     dq_curr = data.qvel[hinge_dof_adr]
     data.ctrl[0:9] = np.clip(KP_FINGER * (q_des - q_curr) - KD_FINGER * dq_curr, -TAU_MAX, TAU_MAX)
     ```

2. **Existing `ENERGY_TEST` Damping Bug (`base.py` Line 126)**:
   - Line 77 defines `joint_damping = 0.0 if ENERGY_TEST else JOINT_DAMPING`, but line 126 accidentally writes `damping="{JOINT_DAMPING}"` instead of `damping="{joint_damping}"`.
   - **Fix**: Change line 126 to `damping="{joint_damping}"` so `ENERGY_TEST = True` actually disables joint damping and verifies strict conservation of `PE_grav + PE_spring + KE`.

3. **Numerical Integrator Stability for Stiff Overdamped Slide Joint**:
   - The damping eigenvalue of the slide joint is $\lambda \approx c_s / m_{\text{tip}}$.
   - At `M3 = 0.040 kg` (`m_tip = 0.020 kg`, `cs = 8.0`): $\lambda = 400\text{ s}^{-1}$. With `RK4` and `timestep = 0.0001 s`, $\lambda \Delta t = 0.04 \ll 2.78$ (**completely stable**).
   - At `base.py`'s CAD mass `M3 = 0.0136 kg` (`m_tip = 0.0068 kg`, `cs = 8.0`): $\lambda = 1176\text{ s}^{-1}$, $\lambda \Delta t = 0.118 \ll 2.78$ (still stable under `RK4`, or switch to `integrator="implicitfast"` if you ever increase `timestep` above `0.0005 s` or lower `m_tip` further).

4. **Parameter Discrepancies Between MATLAB & Current `base.py`**:
   Before running a 1-to-1 quantitative comparison, harmonize the following parameters in either MuJoCo or MATLAB (use a single flag `MATCH_MATLAB_PARAMS = True` in Python):

| Parameter | Current `base.py` | MATLAB `sim_version_c_deformable.m` | Action for 1-to-1 Comparison |
| :--- | :---: | :---: | :--- |
| Link mass $m$ | `0.01361 kg` (0.03 lb) | `0.040 kg` (40 g) | Set `M1 = M2 = M3 = 0.040` |
| Link COM along $+X$ | `41.4 / 43.9 mm` | `25.0 mm` (`L / 2`) | Set `COM1 = COM2 = [L/2, 0, 0]` |
| Link planar inertia $I_{yy}$ | `5.85e-6 / 8.78e-6 kg·m²` | `8.333e-6 kg·m²` ($mL^2/12$) | Set `I = [6.5e-7, m*L^2/12, m*L^2/12]` |
| Tip contact pad radius | `10 mm` (`SEG_RADIUS = 0.01`) | `8 mm` (`r_tip = 0.008`) | Set `SEG_RADIUS = 0.008` on tip sphere |
| Torque saturation $\tau_{\max}$ | Unlimited | `[1.5, 1.2, 0.8] N·m` | Add `np.clip(..., -TAU_MAX, TAU_MAX)` or `<motor ctrlrange="..."/>` |
| Waypoints (`q_close`, `q_lift`) | `[48, 50, 56]°` → `[32, 82, 66]°` | `[-44, -50, -56]°` → `[-28, -78, -74]°` | Set `q_close = [44, 50, 56]°`, `q_lift = [28, 78, 74]°` |
| Simulation horizon | `5.0 s` | `3.5 s` | Compare over `[0, 3.5] s` |

---

## Part 3 — Step-by-Step Implementation Plan

### Phase 1 — Clean Rigid Baseline & Parameter Parity
**Goal**: Establish a bug-free rigid MuJoCo script (`version_c_mujoco.py`, branched from `base.py`) before adding compliance.
1. Duplicate `base.py` as `version_c_mujoco.py`.
2. Fix line 126 (`damping="{joint_damping}"`) so `ENERGY_TEST = True` is genuinely undamped.
3. Refactor joint reading/actuation from hardcoded slices (`q_start:q_start+9`) to named address lookups (`hinge_qpos_adr`, `hinge_dof_adr`).
4. Add a `MATCH_MATLAB_PARAMS = True` toggle that sets `M = 0.040 kg`, `COM = L/2`, `I_yy = m*L^2/12`, `SEG_RADIUS = 0.008 m`, `TAU_MAX = [1.5, 1.2, 0.8] N·m`, and matching waypoints `[44, 50, 56]°` → `[28, 78, 74]°`.
5. **Acceptance Check**: Run `ENERGY_TEST = True` (undamped) and confirm `max(total_e) - min(total_e) < 1e-6 J`.

### Phase 2 — Add the Deformable Distal Segment (`f{i}_delta`) to MJCF
**Goal**: Implement the split Kelvin-Voigt distal segment from Section 2.3.
1. Replace `f{i}_seg3` with `f{i}_seg3_base` (non-colliding visual sleeve, mass $0.5\,M_3$) + child body `f{i}_seg3_tip` (colliding green elastomer sphere pad, mass $0.5\,M_3$).
2. Add passive `<joint name="f{i}_delta" type="slide" axis="-1 0 0" stiffness="600" springref="0" damping="{tip_damping}" limited="{tip_limited}" range="-0.005 0.025"/>`.
3. Update `seg3_geom_ids` to reference `f1_seg3_tip_geom`, `f2_seg3_tip_geom`, `f3_seg3_tip_geom`.
4. Add telemetry arrays inside the simulation loop:
   - `delta_log.append(data.qpos[delta_qpos_adr].copy())` — per-finger compression $\delta_k(t)$ [m]
   - `ddelta_log.append(data.qvel[delta_dof_adr].copy())` — deformation rate $\dot{\delta}_k(t)$ [m/s]
   - `ve_log.append(0.5 * TIP_STIFFNESS * np.sum(data.qpos[delta_qpos_adr]**2))` — total elastic strain energy $V_e(t)$ [J]
   - Compute combined Link 3 COM as the mass-weighted average of `f1_seg3_base` and `f1_seg3_tip`:
     `seg3_com = (M3_BASE * xipos_base + M3_TIP * xipos_tip) / M3`
5. **Acceptance Check**: Model compiles via `mujoco.MjModel.from_xml_string(xml)` with zero warnings, `model.nv == 12` (in `ENERGY_TEST`) or `18` (with 6-DOF free ball), and rendering shows the green deformable distal tips properly attached at `pos = L3`.

### Phase 3 — Passive Limp-Drop & Conservation of Energy Verification
**Goal**: Validate the MuJoCo deformable dynamics against MATLAB's embedded limp-drop verification (`results_version_c/verification/`).
1. **Test 3A (Undamped Conservative Drop)**: Set `ENERGY_TEST = True` (`tau = 0`, `joint_damping = 0`, `tip_damping = 0`, `sim_time = 3.0 s`).
   - Confirm `data.energy[0]` includes both gravitational PE and spring PE ($\frac{1}{2} k_s \sum \delta_k^2$).
   - **Target**: `max(total_e) - min(total_e) < 1e-6 J` (MATLAB benchmark: `3.11e-9` relative drift).
2. **Test 3B (Damped Limp Settling)**: Keep `tau = 0`, no ball, raised palm, enable nominal damping (`joint_damping = 0.005`, `tip_damping = 8.0`), run for `8.0 s`.
   - **Targets** (with `MATCH_MATLAB_PARAMS = True`, `M3 = 0.040 kg`):
     - Final joint angles: `f{i}_j1 → +90.0°` (straight down), `f{i}_j2, f{i}_j3 → 0.0°` (error `< 0.5°`).
     - Final distal stretch: `f{i}_delta → -0.3270 mm` (exact match to $-\frac{m g}{2 k_s}$; if using CAD mass `M3 = 0.01361 kg`, target is `-0.1112 mm`).
     - Energy monotonically decreasing: `np.max(np.diff(total_e)) <= 1e-8 J`.

### Phase 4 — Contact-Triggered 6-DOF Sphere Grasp & MATLAB Cross-Validation
**Goal**: Run the full grasp-and-lift test and quantitatively compare MuJoCo against MATLAB's 6-figure suite and CSV exports.
1. Set `ENERGY_TEST = False` (`sim_time = 3.5 s`) and run the contact-triggered PD controller (`len(fingers_touching) == 3` switches `q_close → q_lift`).
2. Extract and log the exact 6 report metrics matching MATLAB's [results_version_c/sphere/mujoco_benchmark_timeseries.csv](file:///c:/Users/juang/OneDrive%20-%20Florida%20State%20University/FSU/Fall%202026/Advanced%20Dynamics/Adv%20Dynamics%20Project/results_version_c/sphere/mujoco_benchmark_timeseries.csv):
   - Finger 1 Segment 1/2/3 COM `(X, Y, Z)`
   - Finger 1 Joint Angles, Angular Velocities, and Actuated Torques
   - Sphere COM `(X, Y, Z)` and Lift Height $\Delta z$
   - Per-finger Normal Force $F_n$, Total Squeeze $\Sigma F_n$, and Tangential Friction $F_t = \sqrt{c\_force[1]^2 + c\_force[2]^2}$
   - Tip Deformation $\delta_k(t)$ [mm] and Elastic Strain Energy $V_e(t)$ [mJ]
   - Total Energy breakdown (`KE`, `PE_grav`, `PE_elastic`)
3. **Cross-Validation Acceptance Targets** (when `MATCH_MATLAB_PARAMS = True`):
   - Simultaneous contact time $t_{\text{contact}}$ within **±15 ms** of MATLAB (`0.1887 s`).
   - Hold-phase sphere lift $\Delta z$ within **±3 mm** of MATLAB (`+34.24 mm`) with zero floor contact force.
   - Hold-phase net vertical force $\Sigma F_z = m_o g = 0.7848\text{ N}$ (weight balance ratio `1.000`).
   - Hold-phase per-finger normal force $F_n \approx 2.70\text{ N}$ (±10%) and tip compression $\delta_k \approx 4.34\text{ mm}$ (±10%), confirming $V_e = \frac{1}{2}k_s \sum \delta_k^2 \approx 16.9\text{ mJ}$.
   - Overlay MATLAB CSV curves (`mujoco_benchmark_timeseries.csv`) directly on top of MuJoCo curves for the final report comparison plots.

### Phase 5 — Optional High-Fidelity Extension: 3D Continuum Elastomer Tip (`<flexcomp>`)
**Goal** *(only after Phase 4 passes)*: Evaluate whether 3D lateral Poisson bulging and conformal surface wrapping significantly alter friction margins compared to the 1-DOF Kelvin-Voigt axial model.
1. Replace `f{i}_seg3_tip` with a pinned MuJoCo 3.x `<flexcomp type="box" count="3 3 3" spacing="0.006 0.006 0.006">` using `<elasticity young="2.7e5" poisson="0.45" damping="0.01"/>` pinned to `f{i}_seg3_base`.
2. Switch to `integrator="implicitfast"` with `timestep="0.0005"`.
3. Compare slip ratio $F_t / F_n$ and peak contact stress between the 3 models: **Rigid (Version B/A)** vs. **1-DOF Kelvin-Voigt Axial (MATLAB & MuJoCo Option 1)** vs. **3D Continuum FEM (`<flexcomp>`)**.
