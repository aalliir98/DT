import numpy as np
from scipy.integrate import odeint


class Optimum:
    def __init__(self, x, y):
        self.x = x
        self.y = y

class MassSpringPIDProblem:
    def __init__(self):
        self.bounds = [(0.0, 10.0)] * 10
        self.optimum = Optimum(x=np.zeros(10), y=-10)

    def __call__(self, x):
        x = np.array(x).flatten()
        if len(x) != 10:
            return 1e6

        # ضرایب PID
        Kp, Ki, Kd = x[0], x[1], x[2]

        lamb = np.clip(x[3], 0.0, 1.0)

        m = 1.0 + np.abs(x[4])
        b = 0.1 + np.abs(x[5])
        k = 1.0 + np.abs(x[6])

        noise_level = np.clip(np.abs(x[7]), 0.0, 0.5)

        t = np.linspace(0, 10, 500)
        ref = np.ones_like(t)
        y, _ = self.simulate_pid_response(Kp, Ki, Kd, m, b, k, t, ref)

        error = ref - y + np.random.normal(0, noise_level, size=len(t))
        IAE = np.trapz(np.abs(error), t)
        overshoot = max(0, np.max(y) - 1.0)
        rise_time = self.compute_rise_time(t, y)

        fitness = lamb * IAE + (1 - lamb) * overshoot + 0.1 * rise_time
        return fitness

    def simulate_pid_response(self, Kp, Ki, Kd, m, b, k, t, ref):
        dt = t[1] - t[0]
        n = len(t)
        y = np.zeros(n)
        u = np.zeros(n)
        e_int = 0
        e_prev = 0

        for i in range(1, n):
            e = ref[i] - y[i - 1]
            e_int += e * dt
            de = (e - e_prev) / dt
            u[i] = Kp * e + Ki * e_int + Kd * de
            e_prev = e

            # حل معادله جرم-فنر-میراگر با نیروی u
            a = (u[i] - b * (y[i - 1] - y[i - 2] if i >= 2 else 0) - k * y[i - 1]) / m
            y[i] = y[i - 1] + dt * (y[i - 1] - y[i - 2] if i >= 2 else 0) + 0.5 * dt ** 2 * a

        return y, u

    def compute_rise_time(self, t, y, threshold=0.9):
        try:
            idx = np.where(y >= threshold)[0][0]
            return t[idx]
        except IndexError:
            return t[-1]  # اگه به حد آستانه نرسید
