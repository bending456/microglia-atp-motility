## Appendix A. Equations and parameters

### A1. Focal exposure and receptor probabilities

Concentrations are in µM, distances in µm and time in seconds unless stated otherwise. Write A for extracellular ATP, B for ADP and r for distance from the source centre. The two fields start at zero outside the maintained source. There is no local cellular CD39 or adenosine in this assay. For a radial field u, diffusion and the two conversion rates are

$$\mathcal{D}u=\frac{D}{r^2}\frac{\partial}{\partial r}\left(r^2\frac{\partial u}{\partial r}\right),\qquad J_A=\frac{s V_A A}{17+A},\qquad J_B=\frac{s V_B B}{22+B}.$$

$$\frac{\partial A}{\partial t}=\mathcal{D}A-J_A,\qquad \frac{\partial B}{\partial t}=\mathcal{D}B+J_A-J_B.$$

ATP is clamped at r = 1 µm with zero ADP flux. Both concentrations vanish at the outer sink. The 17 and 22 µM scales come from Kukulski et al. (2005, Table 2).

We integrated fluxes over spherical shells. For adjacent radii x < y the diffusive conductance is Dxy/(y − x), omitting 4π from both flux and shell volume. Each 0.25 s step solves a tridiagonal system with implicit diffusion and a linear loss term. We solve ATP first and add the amount converted to ADP before the ADP solve. For each species we update the rate denominator from the latest concentration and solve four times per step in the first minute, then once per step. We interpolate 5 s means in inverse radius, using boundary values inside the source.

**Table A1. Field and integration parameters.**

| Quantity | Value | Basis |
|---|---|---|
| Diffusivity D | 490 / 1.6² = 191.4 µm²/s | Free diffusion and assumed tortuosity |
| Maximal rates (ATP, ADP) | 0.055799 and 0.099048 µM/s | Two bath targets from Cunha et al. (1998) |
| Capacity multiplier s | 100 for both reactions | Assumed local scaling |
| Radial shell, sink | 1 µm, 1,601 µm | Numerical domain |
| Field, receptor, motion steps | 0.25, 0.5 and 5 s | Numerical choices for the focal assay |

### Receptor transitions and probability conservation

For probability row π, Q contains nonnegative off-diagonal rates and diagonals that give zero row sums. At fixed input the forward equation and transition matrix are

$$\dot{\pi}=\pi Q,\qquad P(\Delta t)=\exp(Q\Delta t),\qquad P\mathbf{1}=\mathbf{1},\qquad \pi_{n+1}=\pi_n P.$$

The ligand is L = B + 0.01A for P2Y12 and ATP for P2X4, P2X7 and Gq. Each Q equals a constant matrix plus ligand times a slope matrix. The fast solver interpolates P linearly in log concentration on 2,047 nodes from 10⁻¹² to 10³ µM. Multiply these limits by 1, 1, 10, 10 or 100 for source doses of 0.1, 1, 3, 10 or 100 mM, respectively. At or below the first node it uses P at zero ligand.

**Table A2. Adapted P2Y12 cycle. Rates are in s⁻¹.**

| Transition | Forward | Reverse |
|---|---|---|
| R to RA | 2L | 4 |
| RA to RAd | 0.003 | 0.0003 |
| RAd to Rd | 0.4 | 2L |
| Rd to R | 0.003 | 0.00001 |

At positive ligand the forward to reverse rate product ratio is 300 for adapted P2Y12 and 1,000 for Gq. Scaling the RA to RAd rate scales the ratio proportionally. These cycles violate detailed balance, with no assigned energy source. Section A8 checks probability conservation separately. The smallest entry in initial_states.csv (−2.05 × 10⁻¹⁶) reflects roundoff in the resting solution.

---

### A2. From receptor occupancy to the extension gate

The whole-cell ATP input weights the soma by 0.4 and the length-weighted mean over six tips by 0.6. P2Y12 signalling is local to the soma and each tip. Let H(x, K) = x²/(x² + K²). For compartment i, let a and r denote the probabilities of active bound and available unbound P2Y12. Bars here denote means across seven compartments.

$$A_{\rm eff}=0.4A_0+0.6\frac{\sum_{i=1}^{6}\ell_i A_i}{\sum_{i=1}^{6}\ell_i},\qquad \dot G_i=k_G E_i a_i(1-G_i)-k_-G_i.$$

G is active Gi. Relative P2Y12 expression E equals ef/0.6 at tips and e(1 − f)/0.4 at the soma for cell expression e and tip fraction f. On each 0.5 s step the fast solver holds a at the average of its two endpoint values and integrates the Gi equation analytically. In Eq. A5 it uses endpoint means of G, a and r and clips a/(a + r) to [0, 1].

$$w_i=G_i\left[0.01^{1.7}+\left(\frac{a_i}{a_i+r_i}\right)^{1.7}\right],\quad F=\min(1,e)^2,\quad U_i=(1-F)G_i+F w_i\frac{\sum_jG_j}{\sum_j w_j}.$$

Redistribution preserves total Gi input. Equal binding fractions give U = G. A zero denominator sets the redistributed term to zero. Calcium c modulates local PIP3 fraction Pᵢ. I is global inhibition.

$$\dot I=(\bar G-I)/60,\qquad b_i=0.05[0.7+0.3H(c,0.3)]U_i.$$

$$\dot P_i=b_i(1-P_i)-0.1(0.2+I)P_i,\qquad s_{a,i}=\frac{P_i}{P_i+0.1}.$$

### Calcium subsystem

Let g be the active Gq fraction, aQ the active Gq-coupled receptor fraction, u the IP3 concentration, eR the ER calcium concentration, h the IP3 receptor availability and zS the store-operated entry variable. Concentrations are in µM. The displayed coefficients are rounded.

$$\dot g=0.716295\,a_Q(1-g)-g,\quad \dot u=3.13938(g+3\bar G)\frac{c}{c+0.3}-0.179501(u-0.01).$$

$$\theta=\frac{u}{u+0.13}\frac{c}{c+0.08234}h,\qquad J=(2.57026\theta^3+0.11)(e_R-c)-1.98316H(c,0.1).$$

$$\dot c=J+J_{\rm P2X}+0.257651z_S+J_{\rm leak}-1.02796H(c,0.3),\qquad \dot e_R=-\frac{0.0501116}{0.185}J.$$

$$\dot h=0.932335\left[1.049\frac{u+0.13}{u+0.9434}(1-h)-ch\right],\qquad \dot z_S=\frac{16/(16+e_R^4)-z_S}{20}.$$

At −60 mV, J(P2X) = 2.23223 e₄s₄O₄ + 0.742831 O₇ and J(leak) = 0.0666467 µM/s. O₄ sums both open states. O₇ weights naive and sensitised open states by 1/3 and 1. Focal e₄ = 1. On each 0.5 s step the fast solver averages endpoint conductances, holds s₄ at its starting value and advances Eqs. A8–A11 by five explicit midpoint steps of 0.1 s. It uses mean endpoint c and I for PIP3 production and loss. Surface trafficking evolves in the focal assay too (Eq. A29). Section A8 gives the buffer convention and checks.

**Table A3. Signal parameters used for the focal comparison.**

| Parameter | Value | Interpretation |
|---|---|---|
| Gi activation and loss | 1 and 1 s⁻¹ | Effective rates kG and k− |
| Focal tip fraction f | 0.85 | Surveillant phenotype |
| Gi weighting exponents | 1.7 and 2 | Ligand contrast and abundance |
| P2Y12 variability | CV 0.10, 0.10, 0.20 | Animal, section, cell |

---

### A3. Direction, leader selection and stochastic pausing

Each tip samples ligand at four locations along two orthogonal unit directions, one along its shaft and one perpendicular to it. Opposite samples are 5 µm apart. Each 5 s update uses fresh binomial trials at each patch. The binding scale of 2 µM comes from the R to RA transition in Table A2. The patch trials sample a prescribed occupancy curve independently of the kinetic receptor states.

$$n_{d,\pm}\sim\mathrm{Binomial}\left(2048,\frac{L_{d,\pm}}{2+L_{d,\pm}}\right),\qquad o_{d,\pm}=n_{d,\pm}/2048.$$

$$\mathbf{b}=\frac{1}{5}\sum_{d=1}^{2}\mathbf{u}_d\frac{o_{d,+}-o_{d,-}}{1-(o_{d,+}+o_{d,-})/2+0.01},\qquad \mathbf{g}=(2+L)\widetilde{\mathbf{b}}.$$

The current centre concentration L rescales the filtered vector in Eq. A13. A separate filter ranks the centre values of L at the soma and tips, without patch sampling noise. Both filters start at their first readings. For either input x the subsequent updates are

$$\widetilde{x}_n=\rho\widetilde{x}_{n-1}+(1-\rho)x_n,\qquad \rho=\exp(-5/30).$$

Only a unique tip maximum above the soma gives χᵢ = 1. Ties leave no leader. Scored distance rank can differ from this assignment. Reduced sensing multiplies the gradient by 1 − αL/(2 + L), with α = 0.5, 0.8 or 1. At α = 1 the factor 2 + L in Eq. A13 becomes 2. Desensitisation can alter the kinetic gate. Neither variant changes the scalar ranking law (section A13).

### Two-state activity switch

Somatic ATP A₀ directly sets target activity p, with low and high referring to the two ATP limits. This input bypasses the receptor equations. The initial switch is on with probability p. For the off and on states, the transition probabilities at each update are

$$q=\frac{A_0^2}{A_0^2+K^2},\quad p=p_{\rm low}+(p_{\rm high}-p_{\rm low})q,\quad j=1-\rho.$$

$$P_{00}=1-jp,\quad P_{01}=jp,\quad P_{10}=j(1-p),\quad P_{11}=1-j(1-p).$$

Each row sums to one and every entry lies between zero and one. For fixed p, the stationary probabilities are 1 − p and p. At stationarity the forward and reverse fluxes agree. For a prescribed sequence of targets, the marginal on probability ψ evolves as

$$(1-p)P_{01}=pP_{10}=jp(1-p),\qquad \psi_0=p(t_0),\quad \psi_n=(1-j)\psi_{n-1}+jp_n\quad(n\geq 1).$$

Priority permits a leader to bypass its switch without resetting the latent state. Geometry can still shorten or reject motion. The observed fraction below a speed cutoff need not equal the latent off fraction. Section A9 defines the original paired controls.

**Table A4. Shared sensing and motility choices.**

| Quantity | Value | Interpretation |
|---|---|---|
| Binding scale | 2 µM | Adapted off/on rate ratio |
| Patch trials and regulariser | 2,048 and 0.01 | Effective sampling and saturation floor |
| Filter and activity memory | 30 s each | Separate vector, scalar and switch updates |
| Velocity memory | 30 s | Correlated fluctuations in length and angle |
| Leader noise factor | 0.35 | Scales length noise and its angular bound |

---

### A4. Bounded process motion and fitted parameters

At a tip of length ℓ and reference length ℓ₀, let u₁ and u₂ denote the axial and transverse components of the normalised gradient from section A3. We divide by the gradient magnitude with a floor of 10⁻¹² µM/µm. Both components vanish at zero gradient. The last two terms in Eq. A18 quantify directional bias and total engagement using tip ligand L and soma ligand L₀.

$$X=\ell_0^2\|\mathbf{g}\|^2,\quad Y=(L-L_0)^2,\quad W=[0.05(2+L_0+L)]^2,\quad b=\frac{X}{X+W},\quad E_{\rm cue}=\frac{X+Y}{X+Y+W}.$$

For extension and withdrawal gates sₐ and sᵣ, motor gain M = sₐ(1 − sᵣ). The fraction available for relaxation is one minus M times total engagement. In the focal assay sᵣ = 0. Before applying the activity switch or length limits, the proposals use axial scales V₊ and V₋ in µm/min and Δ = 5 s.

$$F_{\rm free}=1-ME_{\rm cue},\quad V=M[V_+(1-E_{\rm cue})+b(V_+\max(u_1,0)+V_-\min(u_1,0))]-V_-s_r.$$

$$\delta\ell=V\Delta/60+F_{\rm free}(\ell_0-\ell)\Delta/600+\sigma_\ell\sqrt{2\Delta/600}\,\xi_\ell.$$

For the focal profiles the rear-facing steering correction is fully enabled. The angular proposal combines transverse steering, separation from sibling shafts and a correlated angular perturbation.

$$\omega=\min(1,V_+/\ell)Mbu_2+F_{\rm free}\min(0.3,V_+/\ell)\frac{1}{6}\sum_{j=1}^6\sin(\phi-\phi_j).$$

$$\delta\phi=\omega\Delta/60+\min\left(0.25\sqrt{\Delta/60},\frac{\sigma_\ell}{\ell}\sqrt{2\Delta/600}\right)\xi_\phi.$$

Angular rates are in min⁻¹. The ξ terms integrate Ornstein–Uhlenbeck velocities (section A8). Fixed tip capacity C has median c₀. Independent standard normals Zₚ, Zc and Zₜ vary by preparation, cell and tip.

$$Z=0.3Z_p+0.5Z_c+\sqrt{0.66}Z_t,\qquad C=2+\frac{8}{1+\exp[-\log((c_0-2)/(10-c_0))-\sigma_C Z]}.$$

The chord bound is C[b₀ + (1 − b₀)q]Δ/60. For the rising profile b₀ is 0.36 for leaders and 0.19 otherwise. For the declining profiles b₀ = 1. The switch masks length and angle changes. In the focal assay we clip each proposed length to 5–60 µm and, if necessary, scale positive growth to keep total length within 240 µm.

If a chord exceeds its bound, we multiply both the axial change and the wrapped angle change by the ratio of bound to chord. We reapply the length limits, then restrict the angle using the cosine rule to enforce the chord bound exactly. Any growth reservation follows this step (Eq. A44). The factor in Table A5 then scales the Cartesian displacement before swept clearance checks. The length ceiling does not fix cumulative travel.

**Table A5. Original fitted profiles. Speed scales and capacity centres are in µm/min.**

| Profile | K (µM), p(low) to p(high), c₀, σC | Axial multiplier and chord factor |
|---|---|---|
| Rising | 50, 0.90 to 1, 7.9, 0.36 | 1 + 1.7q and 1 |
| Pausing | 28, 0.57 to 0.24, 6, 0.55 | 0.70 and 1 |
| Uniform slowing | 28, 0.57 to 0.57, 6, 0.55 | 0.70 and 1 − 0.38q |
| Selective slowing | 28, 0.57 to 0.57, 6, 0.55 | 0.70 and 1 − (0.33/0.57)q(1 − χᵢ) |

Base axial rates are 6 and 1.5 µm/min. The axial multiplier applies to both rates. The reference length noise σℓ is 3 µm before a single factor of 0.35 for all rising tips and for declining leaders. Other tips retain the full scale. Equation A22 also uses this scaled noise to limit angular jitter. Figure S2 gives the original discrete search.

---

### A5. Mobile somata, phenotype and repulsion

The 3 h tissue assay adds extracellular AMP (M here) and adenosine N. Each species diffuses with a spatially varying coefficient. The source wall maintains 30 µM ATP. At each location, k denotes deposited cell-associated CD39 activity. Using the rates in Eq. A1 the reaction terms are

$$J_1=J_A+k A,\quad J_2=J_B+k B,\quad J_3=4.5M/(15+M),\quad J_4=(1\ {\rm s}^{-1})N.$$

$$(\dot A,\dot B,\dot M,\dot N)_{\rm reaction}=(-J_1,J_1-J_2,J_2-J_3,J_3-J_4).$$

A 1 s Euler step replaces N with J₃ times 1 s before implicit diffusion (section A10). ATP, ADP and AMP use D(x), adenosine uses (790/490)D(x). We distribute 0.05 s⁻¹ over 150 µm² per cell equally among seven compartments by bilinear deposition. Eₐ controls cAMP Cᵢ and withdrawal.

$$\dot C_i=0.1\left[\left(0.1+E_a\frac{N_i}{0.3+N_i}\right)(1-0.8G_i)-C_i\right],\quad y_i=\max(C_i/0.1-1,0),\quad s_{r,i}=\frac{y_i}{1+y_i}.$$

In tissue, subtract min(1, V₋/ℓ)sᵣvₙ from the angular velocity in Eq. A21. Here vₙ is the transverse component of the instantaneous adenosine direction from four patches (K = 0.3 µM), zero without contrast. In Eq. A27, Xᵢ is PIP3 or cAMP at tip i and the bar averages the six tips only. Each unit vector points along the proposed shaft after the displacement bound.

$$\mathbf{p}(X)=\frac{1}{6}\sum_{i=1}^6\frac{X_i-\bar X}{\bar X+0.05}\mathbf{u}_i,\quad \mathbf{p}=\mathbf{p}(P)-2\mathbf{p}(C),\quad d=\tanh(30\|\mathbf{p}\|).$$

The preferred direction mixes the unit polarity vector with a persistent random heading h. The direction of zero polarity contributes zero. For mobility m and tether strength kₜ, with mean proposed tip offset r, the soma velocity in µm/min before clearance is

$$V=(2+4\,\mathrm{Akt})(0.5+0.5\,\mathrm{MLC}/\mathrm{MLC}_{\rm rest}),\qquad \mathbf{v}=mV(d\widehat{\mathbf{p}}+\sqrt{1-d^2}\mathbf{h})+k_t\bar{\mathbf{r}}.$$

An activation variable z integrates calcium above 0.08 µM and P2X7 opening O₇. With TNF disabled, s₄ is the relative surface factor for P2X4. These are model variables, without experimental targets in the motility fits.

$$600\dot z=H(\max(c-0.08,0),0.05)+5O_7-z,\qquad 10800\dot s_4=1+2H(z,0.3)-s_4.$$

**Table A6. State targets for the intact tissue model.**

| Quantity | S, R, A in order | Role |
|---|---|---|
| Reference length (µm) | 25, 12, 5 | Soma centre to tip |
| Target ceiling (µm) | 60, 40, 12 | Shared minimum of 5 µm |
| P2Y12 abundance | 1, 0.7, 0.19 | Relative expression |
| A2A abundance | 0.05, 0.3, 2.745 | Zero in the paired removal arm |
| P2X4 abundance | 1, 1.3, 1.6 | Before surface trafficking |
| P2Y12 tip fraction | 0.85, 0.72, 0.60 | Combined share on six tips |
| Mobility and tether | 0, 0.25, 1 and 0, 0.05, 0 | Tether rates in min⁻¹ |

Tissue cells start amoeboid (A). Expression relaxes toward state targets with a 12 h time constant. S denotes surveillant and R reactive. Focal cells remain in S. The A targets for P2Y12 and A2A use transcript proxies (section A10).

---

### A6. Transition checks, observation rules and replication

After a state change, speed limits can delay shortening to the new length ceiling and the total budget of 9.6 times the reference length. Length noise scales for S, R and A are 3, 3 and 1.5 µm. The heading angle has Gaussian increments of variance 2Δ/300. Akt and MLC follow dAkt/dt = 0.02 mean(PIP3 over seven compartments)(1 − Akt) − 0.005 Akt and 10 dMLC/dt = H(c, 0.06) − MLC, with resting MLC of 0.64. Soma speed is limited to 6 µm/min and the slowest applicable final tip bound.

The tissue state can change at most once per 5 s step. Let h₁ = H(z, 0.2) and h₂ = H(z, 0.5). The four hazard rates are in s⁻¹.

$$k_{SR}=h_1/1200,\quad k_{RS}=(1-h_1)/7200,\quad k_{RA}=h_2/3600,\quad k_{AR}=(1-h_2)/14400.$$

At a total exit rate λ, the stay probability is exp(−λΔ). If λ is positive, each allowed destination j receives the remaining probability in proportion to its hazard. A zero exit rate gives a stay probability of one.

$$\lambda_i=\sum_{j\neq i}k_{ij},\qquad P_{ij}=\frac{k_{ij}}{\lambda_i}(1-e^{-\lambda_i\Delta})\quad(j\neq i),\qquad \sum_jP_{ij}=1.$$

### Speed, advance and simultaneous contact

For a tracked tip position x at sampled frames 0 through n, let T be elapsed time in minutes. The path and inward rates differ because the path sums the lengths of all steps, including detours. Let Dᵢ be the distance of the nearest tip on cell i to the source centre.

$$v_{\rm path}=\frac{\sum_{k=1}^n\|\mathbf{x}_k-\mathbf{x}_{k-1}\|}{T},\quad v_{\rm in}=\frac{\|\mathbf{x}_0\|-\|\mathbf{x}_n\|}{T},\quad D_i(t)=\min_j\|\mathbf{x}_{ij}(t)\|.$$

$$G_{10}=\frac{1}{8}\sum_{i=1}^{8}[D_i(0)-D_i(10\,\mathrm{min})],\qquad N(t)=\sum_{i=1}^{8}\mathbf{1}\{D_i(t)\leq 2\,\mu\mathrm{m}\}.$$

Early speed uses all 48 tips sampled every 20 s for 10 min, without selection or stopping. We scored contacts every 5 s. Joint contact requires max N(t) = 8 within the window. Late contact averages N over the final 120 frames. In the wall assay, a reversal with cutoff δ requires displacement above δ with intact A2A and below −δ with zero expression.

### Interval and model comparisons

Eligible tips start beyond 2 µm and advance inward by the endpoint. The 2019 observer weights responders equally within a preparation with at least three responders. The 2024 observer requires at least three responders per eligible cell and weights eligible cells equally, then responding tips equally within each cell, then intervals equally within each tip. The weights sum to one. At threshold a, define the low-motion fraction and conditional active speed for sampled interval speeds v.

$$F(a)=\sum_m w_m\mathbf{1}\{v_m\leq a\},\qquad v_{\rm active}(a)=\frac{\sum_m w_m v_m\mathbf{1}\{v_m>a\}}{1-F(a)}.$$

The conditional mean requires positive active mass. The primary cutoff was 0.5 µm/min. The model selection score averages absolute errors over three dose means. For each dose d, we first averaged the simulated observer value over preparations g.

$$\mathrm{MAE}=\frac{1}{3}\sum_{d\in\{1,3,10\}}\left|\frac{1}{n}\sum_{g=1}^n v_{gd}-v_d^{\rm article}\right|.$$

Four preparations informed selection and eight others supplied paired comparisons. All six target means were known. Eleven original parameter tables document rates, initial states, protocols, motor settings, draws, capacities, seeds and the one-hour controls (priority60.csv).

---

### A7. Sampling variation and parameter sensitivity

Within one sampling unit, let v₁ through vₙ be the path speeds of the n eligible tips. The 2019 calculation weights each k from 3 to min(n, 8) equally within a preparation. The 2024 calculation uses k = 3 within each eligible cell. For k tips drawn uniformly without replacement, with sample mean Vₖ and population mean μ, the conditional moments are

$$\mathrm{E}(V_k\mid v)=\mu=\frac{1}{n}\sum_i v_i,\qquad \mathrm{Var}(V_k\mid v)=\frac{1-k/n}{k}\frac{\sum_i(v_i-\mu)^2}{n-1}.$$

Thus averaging all eligible speeds gives the expected sample mean for every admissible k. A cell with three responders has zero conditional sampling variance in the 2024 calculation. To estimate dispersion in Figure 1I, we combined all three-tip subset means, giving equal weight to preparations and to eligible cells within each preparation. For interval speeds, the weights in section A6 give the coefficient of variation within each preparation.

$$\bar v=\sum_m w_m v_m,\qquad \mathrm{CV}=\frac{\sqrt{\sum_m w_m(v_m-\bar v)^2}}{\bar v}\quad(\bar v>0).$$

### Local compensation test

We varied four positive parameters θ around each selected setting. Let xⱼ measure multiplicative changes in units of a factor of 1.10, and Yᵢ be the mean of output i over the four paired preparations. For unit coordinate vector eⱼ and reporting scale sᵢ, the standardised difference was

$$\theta_j(x)=\theta_j(0)\,1.10^{x_j},\qquad J_{ij}=\frac{Y_i(\mathbf{e}_j)-Y_i(-\mathbf{e}_j)}{2s_i}.$$

The scales were 0.10 µm/min for speed and 0.05 for low-motion fraction or CV. The three speed rows form a 3 × 4 matrix. A unit vector u in its null space predicts no first-order speed change. We simulated both signs of that direction with a maximum multiplicative change of 1.20 or its reciprocal.

$$J_{\rm speed}\mathbf{u}=0,\qquad x_j^{\pm}=\pm\frac{\log(1.20)}{\log(1.10)}\frac{u_j}{\max_k |u_k|}.$$

**Table A7. Simulated settings along the speed-only null direction. Values are rounded.**

| Profile and direction | First two parameters | Last two parameters |
|---|---|---|
| Rising, centre | 7.900, 1.700 | 50.00, 0.1900 |
| Rising, positive | 7.815, 2.040 | 50.37, 0.1944 |
| Rising, negative | 7.986, 1.417 | 49.63, 0.1857 |
| Pausing, centre | 0.570, 0.240 | 28.00, 0.700 |
| Pausing, positive | 0.630, 0.288 | 27.28, 0.636 |
| Pausing, negative | 0.516, 0.200 | 28.74, 0.771 |

The rising columns give capacity centre (µm/min), gain, K (µM) and nonleader basal fraction. The pausing columns give low- and high-dose activity, K (µM) and axial rate multiplier. For paired differences d in the four preparations, the simulation standard error is

$$\mathrm{SE}_{\rm sim}(\bar d)=\sqrt{\frac{\sum_{g=1}^{4}(d_g-\bar d)^2}{4(4-1)}}.$$

The same four preparations informed the direction and its test (Fig. S8). Resampling entire preparations in Figure S9 preserves the pairing of doses and motor rules. Neither calculation estimates uncertainty among experimental animals.

---

### A8. Calcium balance, motion noise and receptor checks

Internal flux J in Eqs. A9–A10 is a rate of change of free cytosolic calcium (µM/s). Let Jmem be the remaining terms in dc/dt. The ER to cytosol volume ratio v and effective transfer coefficient β (beta_er in signaling.csv) give

$$v=0.185,\quad \beta=0.0501116,\qquad \frac{d}{dt}\left(c+\frac{v}{\beta}e_R\right)=J_{\rm mem}.$$

The internal flux cancels. With constant linear buffering, β would be the ratio of ER to cytosolic incremental free fractions. The cytosolic gain βfree = 0.00615085 converts current to free calcium flux. Under that interpretation the implied ER fraction is β times βfree, or 0.00030823. Treating β itself as the absolute ER fraction would change the exchange rate. Ten calcium parameters were tuned against nine assumed response targets with regularisation. These data cannot identify buffer fractions. Only the ratio β/v enters the ER equation.

**Table A8. Uniform-bath checks of the reference calcium equations.**

| Source equivalent | ATP and ADP (µM) | Peak surface factor s₄ |
|---|---|---|
| 1 mM | 7.385 and 2.805 | 1.446 |
| 3 mM | 29.061 and 6.509 | 1.451 |
| 10 mM | 130.048 and 12.676 | 1.511 |

Each cell started at rest with unit P2Y12 and P2X4 expression, no adenosine or TNF and a constant bath equal to the final concentrations at 40 µm. We integrated membrane flux separately with eight-point Gauss–Legendre quadrature over each accepted stiff-solver step. The largest discrepancy in the 60 min balance fell from 3.57 × 10⁻⁴ to 8.38 × 10⁻⁸ µM when relative and absolute tolerances changed from 10⁻⁵ and 10⁻⁸ to 10⁻⁹ and 10⁻¹². This checks numerical accounting in a fixed bath.

The fast conductance approximation also has a distinct early error. At 100 µM ATP the first 0.5 s P2X4 mean was 0.34925 versus 0.71908 by integrating the receptor equations. The relative discrepancy fell from −51.4% to −8.34% over 5 s and −2.05% over 120 s. Figure S1 tests downstream responses under uniform input, where the redistribution in Eq. A5 cancels.

### Correlated fluctuations

For each axial or angular noise stream, let h = Δ/τ, Δ = 5 s and τ = 30 s. Use independent standard normal draws Z₁ and Z₂ per update and a stationary standard normal initial velocity U. The same Z₁ updates the velocity and the integrated perturbation.

$$b_h=1-e^{-h},\qquad s_h=\sqrt{1-e^{-2h}},\qquad a_h=b_h^2/s_h,\quad U'=(1-b_h)U+s_hZ_1.$$

$$\xi=\frac{b_hU+a_hZ_1+\sqrt{2h-2b_h-b_h^2-a_h^2}\,Z_2}{\sqrt{2h}},\qquad {\rm Var}(\xi)=1-b_h/h.$$

The stationary variance of ξ is 0.07889 at this step size. Independent unit-variance draws would change both the variance and the correlation between steps.

### Forward and backward receptor checks

For each of seven schemes we computed P directly from Eq. A3 at 0, 0.01, 1, 6, 100, 1,000, 10,000 and 100,000 µM. Over the 56 tests at 0.5 s, all entries were nonnegative and the largest row sum error was 3.25 × 10⁻¹². Splitting the step at 0.2 s changed any entry by at most 4.02 × 10⁻¹².

Taking the eight inputs in that order, we propagated a synthetic probability row forward and a terminal score column backward. For n states indexed i = 1,…,n, the initial row was proportional to i and the final score was (i − 1)/(n − 1). At each step with matrix P, we updated the forward row as πP and the preceding score column as P times the next score column. The expected terminal score, their product at each boundary, varied by at most 3.34 × 10⁻¹⁶. These checks test matrix propagation separately from lookup interpolation.

---

### A9. Original paired 60 min simulations

The same eight preparations (245–252) recur throughout Table A9. Each has eight somata and six tips per soma (initialisation in section A13). The motion seed is 70000 + g for preparation g. Field integration continues for 3,600 s with 721 positions and 720 updates. All 496 available paired 30 min coordinate histories agreed exactly at 5 s resolution.

**Table A9. One-hour preparation trajectories at fixed settings.**

| Comparison | Starting radius (µm) | Conditions and runs |
|---|---|---|
| Full priority and off | 25, 40, 50, 55, 60 | Five profiles × four doses × two arms × five radii × eight = 1,600 |
| No bypass only | All five | Three motors × five radii × eight = 120 |
| Longer reach | 60 | Three motors × eight = 24 |
| Lower hydrolysis | 40 and 60 | Two multipliers × three motors × four dose–radius pairs × eight = 192 |
| Constant gate | 40 and 60 | Three motors × two radii × eight = 48 |
| Matched inhibition | 60 | Two on and one off × eight = 24 |
| No source | All five | Pausing, two arms × five radii × eight = 80 |
| Stiff solver | 60 | Three motors × eight = 24 |

The main profiles are rise11, pause11, slow10, spare11 and sensing22 (α = 1). Doses are 0.1, 1, 3 and 10 mM. Controls use the three declining motors at 10 mM unless stated otherwise. Hydrolysis uses 1× or 10× bath rates at 1, 3 and 10 mM for 40 µm and 10 mM for 60 µm. The gate control sets sₐ = 0.60 while retaining ligand direction and direct motor terms. Table A9 totals 2,112 runs. Repeated conditions do not increase the number of independent preparations.

For the nonleader set F, denote the current length by ℓᵢ and the proposed length after chord limiting by ℓᵢ*. Define growth gᵢ = max(0, ℓᵢ* − ℓᵢ) and retained length dᵢ = min(ℓᵢ*, ℓᵢ). When a leader exists, Eq. A44 withholds up to its single-process limit Lmax from the total length limit Ltot. It scales only positive nonleader growth. If the retained lengths already exceed Ltot − Lmax, the rule suppresses new nonleader growth without retracting those shafts.

$$\eta={\rm clip}_{[0,1]}\left(\frac{L_{\rm tot}-L_{\max}-\sum_{i\in F}d_i}{\max(10^{-12},\sum_{i\in F}g_i)}\right),\qquad \ell'_i=d_i+\eta g_i\quad(i\in F).$$

The 75 µm test with priority changes both reach and reservation at a fixed total length limit of 240 µm. For a soma at 60 µm a ray must point within arcsin(2/60) ≈ 1.91° of the source to intersect the target. Allowing greater length leaves that angular requirement unchanged.

In the no-bypass arm, each tip follows its switch and the leader retains its other privileges. Off also removes reservation and noise reduction. It shortens every tip under selective slowing. Only the rising model has distinct leader and follower speed ceilings. The resulting selective trajectories matched uniform slowing at k = 0.33/0.57 under the same off rule. With zero source no tip outranks the soma. Both no-source arms agree.

For the matched comparison at 10 mM and 60 µm, spare10 and spare11 retain the same leader exemption, activity p = 0.57 and K = 28 µM. Only their nonleader shortening coefficients differ (k = 0.38 and 0.33/0.57). The analogous uniform profiles slow10 and slow11 also apply the factor 1 − kq to the leader. Each contrast compares the same preparation across profiles.

---

### A10. Arrival, observation error and tissue limits

For cell i in preparation g, T denotes the first 5 s observation with any tip within 2 µm, or infinity without contact. The restricted mean R through time τ includes all eight cells. We average differences over eight paired preparations.

$$T_{gi}=\inf\{t:D_{gi}(t)\leq 2\},\qquad R_g(\tau)=\frac{1}{8}\sum_{i=1}^8\min(T_{gi},\tau).$$

$$\Delta R(\tau)=\frac{1}{8}\sum_{g=245}^{252}\left[R_{g,{\rm off}}(\tau)-R_{g,{\rm on}}(\tau)\right].$$

Event indicators distinguish an arrival exactly at τ from censoring. A positive ΔR measures additional time before contact within the window. When all priority cells arrive, censoring only the off arm gives a lower bound on that sample’s delay. With both arms censored the contrast need not bound the unrestricted difference. Joint contact time is the first frame with all eight cells in range, capped at τ for a restricted mean. Individual arrivals can be followed by exits, so the last individual first arrival need not coincide with joint contact.

Figure 6 samples cumulative counts every 30 s from the full 5 s event histories. Here τ = 30, 45 or 60 min. The 60 min late window covers 50 min < t ≤ 60 min.

### Re-reading the study windows

We sampled every 30 s for 20 min (2019) or every 20 s for 30 min (2024). Tracking ended at movie end or, under the arrival rule, at each tip’s first sampled contact if earlier. We added independent normal position errors per coordinate, tip and sampled frame, including the initial one. The source stayed fixed. Each nonzero scale used 256 paired rereadings per dose and preparation with matched errors across motor settings and no refitting.

$$\mathbf{x}^{\rm obs}_{in}=\mathbf{x}_{in}+\sigma\mathbf{Z}_{in},\qquad \mathbf{Z}_{in}\sim{\cal N}(\mathbf{0},I_2),\qquad \sigma\in\{0,0.05,0.10,0.20\}\ {\rm \mu m}.$$

For each rereading we recomputed first contact, responder and cell inclusion, interval weights and active speed, then averaged within and across preparations. Rereadings add no independent animals.

A stationary tip has two-frame coordinate variance 2σ² and mean apparent speed √π σ/t before selection. At σ = 0.10 µm this gives 0.53 µm/min at 20 s and 0.35 at 30 s. Doubling σ doubles each value. The probability of apparent speed above a is exp[−(at)²/(4σ²)] for σ > 0. At t = 1/3 min, a = 0.5 µm/min and σ = 0.10 µm it is 0.499.

### Secondary wall assay

Fields start empty. ATP at the left wall is 30 µM with zero normal flux for other species. Remaining edges are sinks except at source corners. A smoothed unit-SD field Z gives D(x) = (490/1.6²) exp(0.5Z − 0.125) µm²/s. Obstacles multiply D by 0.02. Diffusion uses harmonic face averages. Reaction uses explicit Euler with nonnegative clipping, then boundary enforcement and implicit diffusion. At 1 s, adenosine remaining after production ceases is zero before diffusion, compared with exp(−1) for continuous decay. Tissue predictions are conditional on this discretisation.

Expression relaxes toward the previous state before the transition draw. New mechanical limits apply immediately. A-state P2Y12 and A2A targets use 24 h LPS transcript ratios from rat microglia (Lively and Schlichter, 2018, Table 4). We used 0.19 and 0.05 × 54.90 = 2.745 as functional proxies. Rising tissue proposals use the two basal fractions in section A4, with 0.36 for all final bounds. Declining bounds use 1.

At every 5 s output, excess means either a single length or total length above the current limit by more than 10⁻⁶ µm. Total limits for S, R and A are 240, 115.2 and 48 µm. A contiguous series counts as one episode per cell. Figure S12 omits both members of an affected pair only in the sensitivity analysis.

---

### A11. Independent fits with and without priority

For the descending series, p₀ is the activity probability at zero ATP and k is the maximum fractional decrease in activity or step size. Use q = A²/(A² + 28²) for somatic ATP A in µM and the original activity switch (section A3). For tip i, χᵢ is one for a privileged tip and zero otherwise. The multiplier fᵢ acts on the bounded Cartesian step before clearance.

$$(p,f_i)_{\rm pause}=(p_0(1-kq),1),\quad (p,f_i)_{\rm uniform}=(p_0,1-kq),$$

$$(p,f_i)_{\rm selective}=(p_0,1-kq(1-\chi_i)).$$

With priority disabled, χᵢ = 0 for every tip and all other privileges are removed (section A9). The two shortening rules then coincide. We fitted their shared off model once. With priority enabled, the leader can bypass the activity switch under all three rules.

Let v(g,d) denote the simulated 30 min responder speed for preparation g at source dose d in mM, sampled every 20 s and stopped at arrival. For G preparations, the loss in µm/min was

$$\bar v_d=G^{-1}\sum_{g=1}^G v(g,d),\qquad {\cal L}=\frac{1}{3}\sum_{d\in\{1,3,10\}}|\bar v_d-y_d|,\qquad \mathbf{y}=(1.54,1.22,0.97).$$

For each fit, we crossed p₀ = 0.47, 0.57, 0.67, 0.77 and 0.87 with k = 0.28, 0.38, 0.48, 0.33/0.57 and 0.78. We evaluated eight neighbours of the best pair using every combination of shifts −0.05, 0 and +0.05 except two zeros. The smallest loss across all 33 settings determined the fit, with ties resolved by identifier. Training at 40 µm used groups 241–244 and 1,980 trajectories. The test groups 245–252 contributed 360 one-hour trajectories across nine dose and distance combinations per fit.

**Table A10. Selected parameters and mean absolute error at 40 µm (µm/min).**

| Motor | Priority | p₀ | k | Training | Test |
|---|---|---|---|---|---|
| Pausing | On | 0.57 | 0.53 | 0.0156 | 0.0096 |
| Pausing | Off | 0.67 | 0.38 | 0.0350 | 0.0285 |
| Selective | On | 0.57 | 0.53 | 0.0101 | 0.0103 |
| Uniform | On | 0.57 | 0.33 | 0.0209 | 0.0141 |
| Both shortening rules | Off | 0.67 | 0.38 | 0.0270 | 0.0309 |

The descriptive test criterion was an absolute difference in loss ≤0.020 µm/min at 40 µm, one third of the smallest reported 2024 SEM. We applied it at full precision. In a separate sensitivity analysis, we retained every setting with training loss within 0.020 of its own family and state minimum. At 60 µm and 10 mM, the three additional settings contributed 24 trajectories. Five fitted settings on groups 253–260 contributed 40 more. For this set Eq. A46 sums over groups 253–260. Neither check changed selection.

---

### A12. Holding the total tip path equal across leader rules

At 10 mM, we returned to the original profiles in Table A5. For each of three motors, five distances and eight preparations, four rules ran together for 720 steps of 5 s, giving 480 one-hour trajectories. Signal uses section A3. Initial keeps the tip nearest the source after the starting geometry check. Random chooses one tip per cell uniformly and holds its identity. Off sets all χᵢ to zero. We drew eight labels from 0 through 5 with NumPy default_rng seeded by [972347, g], where g is the preparation identifier. We reused them across radii and motors. Every privilege followed the assigned label.

Fix one cell and time step. Let dᵣᵢ be the displacement vector for tip i under rule r, after the ordinary bounded motor and shortening steps. The available path is the sum of the six chord lengths. We contract each arm of the comparison to the smallest total path among the rules R.

$$S_r=\sum_{i=1}^6\|\mathbf{d}_{ri}\|,\qquad b=\min_{r\in R} S_r,\qquad \mathbf{d}'_{ri}=\frac{b}{S_r}\mathbf{d}_{ri}\quad (b\geq 10^{-10}\ {\rm \mu m}).$$

For smaller b all displacements are zero. We apply swept clearance independently to each arm and repeat the same contraction with the cleared vectors. These final positions start the next step. Every factor lies between zero and one. The maximum difference between corresponding cell paths was below 2 × 10⁻¹³ µm per step and 2 × 10⁻¹² µm over the hour. We checked each resulting history for shaft intersections, length and speed limits, inactive movement and precontact ADP.

Matching continued after arrival. Any quiet arm could suppress motion in the others. Each motor has its own common path. The construction leaves both energy use and speed measured every 20 s unconstrained.

### Pairwise check with release at first contact

At 60 µm we paired Signal separately with each of Initial, Random and Off, used the same noise multiplier of one for all tips and released each cell pair from matching after either member first contacted the source. The two cells then moved under their respective rules for the remaining time. This added 144 one-hour trajectories. We computed efficiency through the first shared stopping index n*, the earlier contact frame or frame 720 when both were censored. For nearest-tip distance hᵣ and final matched displacements Δx, efficiency is

$$\eta_r=\frac{h_r(0)-h_r(n^*)}{\sum_{n=1}^{n^*}\sum_{i=1}^6\|\Delta\mathbf{x}_{ri}(n)\|}.$$

We averaged cell ratios within preparations before averaging across preparations. The two denominators in each pair are equal through the stopping frame. The pairwise design changes noise, the number of coupled arms and the release rule together. It tests sensitivity to their combined effect.

---

### A13. Parameter origins and initial geometry

We constructed 10-state P2X4 and 12-state P2X7 models. Five features per channel constrained ten P2X4 and seven P2X7 parameters with regularisation. The P2X4 peak ratio of 0.33 combined a predicted 125 pA at 10 µM ATP with a recording of about 375 pA at 100 µM (Chun et al., 2019, p. 803). The threefold P2X7 conductance ratio follows Yan et al. (2010, Fig. 7 and Table 1). Neither state graph is uniquely determined by the targets.

The calcium subsystem uses recombinant-channel current fractions (Egan and Khakh, 2004) and IP₃ receptor gating based on Li and Rinzel (1994). Its nine tuning targets are assumptions. The model loads fitted_params.json and ca_params.json from the migration/vendor directory. PARAMETER_ORIGINS.md lists calibration scripts and targets. Earlier direction and wall simulations informed the Gi input. We selected the 30 s filter over a 10 s alternative.

### Directional gain at high ligand concentration

For a small ligand difference, replace the sampled fractions in Eq. A13 by o(L) = L/(K + L) and omit temporal filtering. With K = 2 µM, the local response before steering is approximately

$$\mathbf{g} \simeq (K+L)\frac{o'(L)}{1-o(L)+0.01}\nabla L = \frac{K}{K+0.01(K+L)}\nabla L.$$

The default gain partly compensates for saturation of the mean signal. It also amplifies sampling fluctuations. If all four patches are fully occupied, the fresh contrast is zero. At α = 1, the remaining gain is smaller by a factor K/(K + L). This readout and the direct somatic ATP response are separate from the kinetic receptor calculation.

### Starting distances and shaft clearance

The eight somata are equally spaced at radius r. For each cell the six initial angles use a common uniform rotation on [0, 2π), spacing π/3 and independent normal offsets with SD 0.3 rad. Proposed lengths are normal with mean 25 µm and SD 3 µm, bounded below at 5 µm before clearance. Each preparation reuses its draws across radii. Clearance can shorten shafts to prevent conflicts before motion begins.

**Table A11. Geometry after clearance in groups 245–252.**

| Ring radius (µm) | Shortened shafts of 384 | Mean length (µm) | Mean nearest distance (µm) |
|---|---|---|---|
| 25 | 283 | 16.05 | 13.80 |
| 40 | 143 | 22.12 | 21.06 |
| 50 | 45 | 24.56 | 28.77 |
| 55 | 17 | 24.98 | 33.36 |
| 60 | 6 | 25.13 | 38.21 |

*Nearest distance is the mean of the smallest tip-to-centre distance per cell. At 25 µm one cell (preparation 251, cell 6) started with a tip 0.778 µm from the centre. This counts as contact at time zero. That tip is ineligible for the responder speed. All other cells started outside the contact radius.*
