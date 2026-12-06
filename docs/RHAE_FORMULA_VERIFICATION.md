# RHAE Formula Verification

## 1. Authoritative Source
- **Document:** *VeriWorld-CPU Master Execution Plan: 8 GB RAM CPU-Only Solo Builder Engineering Manual (Day 0–Day 90)*
- **Location:** Section 3 (Phase 1, Weeks 1–2), Task 1.3 (`integrity.py & scorer.py`), Metric 1 (*Official ARC-AGI-3 RHAE (%)*).

## 2. Exact Mathematical Definition
For an environment $e$ with $n$ levels ($l \in \{1, \dots, n\}$), human baseline action count $h_{l,e}$, and AI agent action count $a_{l,e}$ (subject to an action-budget cap of $5\times$ human median):

$$S_{l,e} = \begin{cases} 0.0 & \text{if level } l \text{ not cleared, } a_{l,e} \le 0, \text{ or } a_{l,e} > 5 \cdot h_{l,e} \\ \min\!\left(1.15,\ \left(\frac{h_{l,e}}{a_{l,e}}\right)^2\right) & \text{otherwise} \end{cases}$$

$$E_e = \frac{\sum_{l=1}^{n} l \cdot S_{l,e}}{\frac{n(n+1)}{2}} \le \frac{\sum_{l \in \text{cleared}} l}{\frac{n(n+1)}{2}}$$

### Variable Definitions
- $n$ (`win_levels`): Total number of levels in environment $e$.
- $l$: 1-based level index ($1, 2, \dots, n$), used as the linear weight of level $l$.
- $\frac{n(n+1)}{2}$: Sum of weights $\sum_{l=1}^{n} l$.
- $h_{l,e}$ (`human_baseline_actions`): Human baseline action count for level $l$ in environment $e$.
- $a_{l,e}$ (`agent_actions`): Agent action count for level $l$ in environment $e$.
- $1.15$: Upper cap on per-level efficiency score $S_{l,e}$.
- $5 \cdot h_{l,e}$: Maximum allowed action budget before the level score is zeroed out.

## 3. Worked Numerical Examples

1. **Exact Human Parity ($n=1$, $h=20$, $a=20$):**
   $S_{1,e} = \min(1.15, (20/20)^2) = 1.0$, $E_e = (1 \cdot 1.0) / 1 = 1.0$.
2. **Half Human Efficiency ($n=1$, $h=10$, $a=20$):**
   $S_{1,e} = \min(1.15, (10/20)^2) = 0.25$, $E_e = 0.25$.
3. **Super-Human Shortcut Capped at $1.15$ ($n=1$, $h=20$, $a=2$):**
   $(20/2)^2 = 100.0 \implies S_{1,e} = \min(1.15, 100.0) = 1.15$.
4. **$5\times$ Action Budget Boundary ($h=10$):**
   - At $a = 50$ ($= 5 \times 10$): $S = (10/50)^2 = 0.04$.
   - At $a = 51$ ($> 5 \times 10$): $S = 0.0$.
5. **Uneven Multi-Level Completion ($n=4$, denominator $= 4\cdot 5/2 = 10$):**
   - Level 1 cleared at $h=20, a=20 \implies S_{1,e} = 1.0$ (weight $1$).
   - Level 2 cleared at $h=20, a=40 \implies S_{2,e} = 0.25$ (weight $2$).
   - Levels 3 & 4 uncleared $\implies S_{3,e} = 0.0$, $S_{4,e} = 0.0$.
   - $E_e = \frac{1 \cdot 1.0 + 2 \cdot 0.25 + 3 \cdot 0.0 + 4 \cdot 0.0}{10} = \frac{1.5}{10} = 0.15$.
6. **Zero Actions ($a = 0$):**
   $S_{l,e} = 0.0$ (never divides by zero).
7. **Missing Level / Episode Progress:**
   If neither `record_episode_progress` nor `record_level_clear(..., agent_actions=...)` has been called, `rhae` is `None` (explicitly undefined).

## 4. Implementation Check (`src/veriworld/scorer.py`)
`compute_level_rhae` and `Scorer._compute_rhae` implement the exact squared ratio, `1.15` cap, `5×` action-budget cutoff, and level-weighted $\frac{\sum_{l=1}^{n} l \cdot S_{l,e}}{n(n+1)/2}$ aggregation.
