import numpy as np

class MDPOscillationSolver:
    """
    MDP per image axis, solved with Value Iteration.
      State  : (position error e, error velocity v), discretised
      Action : thrust a in {-1, 0, +1} (changes v)
      P      : random wind changes v by -1 / 0 / +1 with prob 0.1 / 0.8 / 0.1
      Reward : -(alpha*(e'/2)^2 + beta*v'^2 + 0.1*|a|)
    The reward is separable, so X and Y are two independent, identical MDPs.
    """
    UNIT = 5.0          # pixels per grid step
    E, V = 64, 4        # error in [-64, 64] steps, velocity in [-4, 4]
    ACTIONS = np.array([0, -1, 1])

    def __init__(self, gamma=0.95, alpha=0.5, beta=1.2, tol=1e-4):
        self.gamma, self.alpha, self.beta = gamma, alpha, beta
        e, v, a = np.meshgrid(np.arange(-self.E, self.E + 1),
                              np.arange(-self.V, self.V + 1),
                              self.ACTIONS, indexing="ij")
        R = np.zeros(e.shape)
        transitions = []
        for wind, p in ((-1, 0.1), (0, 0.8), (1, 0.1)):
            v2 = np.clip(v + a + wind, -self.V, self.V)
            e2 = np.clip(e + v2, -self.E, self.E)
            R -= p * (alpha * (e2 / 2) ** 2 + beta * v2 ** 2 + 0.1 * np.abs(a))
            transitions.append((p, e2 + self.E, v2 + self.V))

        V = np.zeros(e.shape[:2])
        self.deltas = []                      # convergence history
        for _ in range(3000):
            # Bellman optimality: V(s) = max_a [ R + gamma * sum P V(s') ]
            Q = R + gamma * sum(p * V[i, j] for p, i, j in transitions)
            V_new = Q.max(axis=2)
            self.deltas.append(float(np.abs(V_new - V).max()))
            V = V_new
            if self.deltas[-1] < tol:
                break
        self.Q = Q

    def _index(self, e_px, v_px):
        i = int(np.clip(round(float(e_px) / self.UNIT), -self.E, self.E))
        j = int(np.clip(round(float(v_px) / self.UNIT), -self.V, self.V))
        return i + self.E, j + self.V

    def solve_bellman_action(self, state):
        ex, ey, ex_dot, ey_dot = state
        qx = self.Q[self._index(ex, ex_dot)]
        qy = self.Q[self._index(ey, ey_dot)]
        ix, iy = int(qx.argmax()), int(qy.argmax())
        ax, ay = self.ACTIONS[ix], self.ACTIONS[iy]

        # Downward camera: to reduce a positive x error the drone moves right
        moves = [m for m in ({-1: "RIGHT", 1: "LEFT"}.get(ax),
                             {-1: "BACK", 1: "FORWARD"}.get(ay)) if m]
        label = " + ".join(moves) or "HOLD"
        reward = -(self.alpha * ((ex / 10) ** 2 + (ey / 10) ** 2)
                   + self.beta * ((ex_dot / 5) ** 2 + (ey_dot / 5) ** 2))
        action = np.array([ax, ay]) * self.UNIT
        return action, label, float(reward), float(qx[ix] + qy[iy])

    def simulate(self, ex, ey, steps=150):
        """Closed loop without wind: apply the policy and track the error (px)."""
        pos = [self._index(ex, 0)[0] - self.E, self._index(ey, 0)[0] - self.E]
        vel, history = [0, 0], []
        for _ in range(steps):
            history.append(float(np.hypot(*pos)) * self.UNIT)
            for k in range(2):
                a = self.ACTIONS[self.Q[pos[k] + self.E, vel[k] + self.V].argmax()]
                vel[k] = int(np.clip(vel[k] + a, -self.V, self.V))
                pos[k] = int(np.clip(pos[k] + vel[k], -self.E, self.E))
        return history
