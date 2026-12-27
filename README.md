# OMFM

**Learning to Control on the Fly: Online Meta Flow Matching across Unknown Dynamics**

[Paper on OpenReview](https://openreview.net/forum?id=ivjv3EHaaU)

In this work, we study finite-horizon control of physical systems with unknown and varying dynamics.
As operating conditions change, the same initial state and control inputs can lead to different outcomes.
Controllers trained offline often struggle to generalize to unfamiliar dynamics, and collecting enough data to retrain them for each new environment can be costly.
To address this challenge, we propose **Online Meta Flow Matching (OMFM)**, a generative online meta-learning framework that transfers control knowledge across environments without prior knowledge of the governing equations or physical parameters.
In a new environment, OMFM uses **a single observed trajectory** to generate and rank control sequences without further interaction or parameter updates.
Across seven control settings on five dynamical systems, OMFM reduces control cost by **22.80% on average** relative to the best baseline in each setting.

[![The OMFM framework, from online training across environments to control selection in a new environment.](figs/fig2.png)](figs/fig2.png)

**OMFM framework (Figure 2).** OMFM learns online from trajectories collected as it encounters new environments. Its Transition-Aware Context Encoder (TACE) captures how the system responds to control inputs. A flow matching generator uses this context to propose low-cost control sequences, and a dynamics predictor uses the same context to forecast the resulting state trajectories. OMFM executes the sequence with the lowest predicted cost.

## Results

We evaluate OMFM on Pendulum, CartPole, the one-dimensional Kuramoto–Sivashinsky equation (KS1D), two-dimensional Kolmogorov flow, and two-dimensional smoke transport (Smoke2D). OMFM achieves the lowest mean control cost in all seven settings reported in Table 1 of the paper. The largest reductions occur in Smoke2D domain control (35.42%) and KS1D spectrum matching (28.70%).

[![Pendulum phase trajectories under in-distribution and out-of-distribution dynamics, followed by smoke density snapshots for FTML-Policy and OMFM.](figs/fig3.png)](figs/fig3.png)

**Control performance.** Panel (a) compares Pendulum trajectories under in-distribution (ID) and out-of-distribution (OOD) dynamics. In the ID example, OMFM reaches the target (red star) with less overshoot than FTML-Policy and Unicorn. Panel (b) shows Smoke2D boundary control, where OMFM leaves less residual smoke than FTML-Policy at intermediate times.

<p align="center">
  <a href="figs/fig4b.png"><img src="figs/fig4b.png" width="720" alt="Figure 4(b). Control cost for FTML-Policy (left) and OMFM (right) as the forcing wavenumber (horizontal axis) and amplitude (vertical axis) vary in 2D Kolmogorov flow."></a>
</p>

**Generalization in 2D Kolmogorov flow.** Darker blue indicates lower control cost *J* (terminal enstrophy). OMFM maintains low cost over a wider range of forcing wavenumbers and amplitudes than FTML-Policy, including combinations beyond the training bounds marked by the dashed yellow boxes.

## Get Started

This repository includes Pendulum and KS1D Dissipation. With Python 3.11 and CUDA-enabled PyTorch, run the following commands from the repository root to generate data, train OMFM, and evaluate both tasks.

```sh
python -m pip install -r requirements.txt
sh run.sh
```

Results and trajectory plots are saved in `runs`. Use `sh run.sh --help` for task and device options.

