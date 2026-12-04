"""
Battery Management System (BMS) Simulation
------------------------------------------
- Plant: 1-RC equivalent-circuit cell model (OCV + R0 + R1||C1)
- SOC estimation: Extended Kalman Filter (EKF) on noisy V / I measurements
- SOH estimation: capacity estimate per cycle (Ah throughput / dSOC_est)
- Thermal model: lumped cell temperature, I^2R heating, passive + fan cooling
- BMS logic: voltage / SOC / temperature limits, current derating, fan control
- Ageing: capacity fade + resistance growth over many cycles

Run:  python bms_simulation.py     (needs numpy, matplotlib)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# ----------------------------- Parameters ---------------------------------
Q0_AH = 40.0                       # nominal capacity [Ah]
R0_0, R1_0, C1 = 0.004, 0.003, 10000.0   # ohm, ohm, F  (tau1 = R1*C1 = 30 s)
T_AMB = 30.0                       # ambient [degC]
C_TH = 900.0                       # thermal mass [J/K]
RTH_PASSIVE, RTH_FAN = 1.5, 0.4    # K/W (fan off / on)

V_MAX, V_MIN = 4.2, 3.0
SOC_LOW, SOC_HIGH = 0.20, 1.00
SOC_FULL_AT_CUTOFF = 0.99          # SOC assumed when CV current tapers below 2 A
T_FAN_ON, T_FAN_OFF = 35.0, 32.0
T_DERATE, T_CUTOFF = 45.0, 60.0

SOC_PTS = np.array([0, .05, .1, .2, .3, .5, .7, .9, 1.0])
OCV_PTS = np.array([3.00, 3.35, 3.45, 3.58, 3.65, 3.78, 3.95, 4.10, 4.20])


def ocv(soc):
    return np.interp(soc, SOC_PTS, OCV_PTS)


def ocv_inv(v):
    return np.interp(v, OCV_PTS, SOC_PTS)


def docv(soc, d=1e-3):
    return (ocv(soc + d) - ocv(soc - d)) / (2 * d)


def temp_factor(T):
    """Resistance rises when cold (simple linear model)."""
    return 1.0 + 0.02 * (25.0 - T)


# ----------------------------- EKF for SOC --------------------------------
class SocEKF:
    def __init__(self, soc0, q_ah, r0, r1, dt):
        self.x = np.array([soc0, 0.0])          # [SOC, V1]
        self.P = np.diag([0.05, 1e-4])
        self.Q = np.diag([1e-9, 1e-6])
        self.R = 0.01 ** 2
        self.q_ah, self.r0, self.r1, self.dt = q_ah, r0, r1, dt
        self.tau = r1 * C1

    def step(self, i_meas, v_meas, T):
        dt, a = self.dt, np.exp(-self.dt / self.tau)
        # predict
        self.x[0] -= i_meas * dt / (self.q_ah * 3600.0)
        self.x[1] = a * self.x[1] + self.r1 * (1 - a) * i_meas
        F = np.diag([1.0, a])
        self.P = F @ self.P @ F.T + self.Q
        # update
        r0 = self.r0 * temp_factor(T)
        v_pred = ocv(self.x[0]) - self.x[1] - r0 * i_meas
        H = np.array([[docv(self.x[0]), -1.0]])
        S = H @ self.P @ H.T + self.R
        K = (self.P @ H.T) / S
        self.x = self.x + (K * (v_meas - v_pred)).ravel()
        self.P = (np.eye(2) - K @ H) @ self.P
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)
        return self.x[0]


# ----------------------------- One full cycle -----------------------------
def run_cycle(q_true_ah, r_scale, q_est_ah, dt=1.0):
    """Discharge (dynamic load) -> rest -> CC-CV charge. Returns log dict."""
    soc, v1, T, fan = 1.0, 0.0, T_AMB, False
    ekf = SocEKF(0.90, q_est_ah, R0_0 * r_scale, R1_0 * r_scale, dt)  # wrong start on purpose
    tau = R1_0 * r_scale * C1
    log = {k: [] for k in
           ["t", "i", "v", "soc", "soc_est", "T", "fan", "phase", "flag"]}
    t, phase, rest_left = 0.0, "discharge", 300
    rest_v, ah_chg = [], 0.0
    flag = ""
    while True:
        # ----- requested current (discharge positive) -----
        if phase == "discharge":
            i_req = 45 + 20 * np.sin(2 * np.pi * t / 600) + 15 * np.sin(2 * np.pi * t / 97)
            if (t // 400) % 5 == 4:                       # periodic regen pulse
                i_req = -15.0
        elif phase == "rest":
            i_req = 0.0
        else:
            i_req = -0.5 * Q0_AH                          # 0.5C CC charge
        # ----- plant electrical state -----
        r0 = R0_0 * r_scale * temp_factor(T)
        r1 = R1_0 * r_scale * temp_factor(T)
        # ----- BMS protection logic -----
        flag = ""
        if T > T_DERATE:
            i_req *= max(0.0, 1 - (T - T_DERATE) / (T_CUTOFF - T_DERATE)); flag = "derate"
        if T >= T_CUTOFF:
            i_req = 0.0; flag = "OVERTEMP"
        if phase == "charge":                             # CV phase via current limit
            i_cv = (V_MAX - ocv(soc) + v1) / r0
            i_req = -min(-i_req, max(i_cv, 0.0))
        i = i_req
        # ----- plant update -----
        soc -= i * dt / (q_true_ah * 3600)
        a = np.exp(-dt / tau)
        v1 = a * v1 + r1 * (1 - a) * i
        v = ocv(soc) - v1 - r0 * i
        heat = i ** 2 * (r0 + r1)
        if fan and T < T_FAN_OFF: fan = False
        if not fan and T > T_FAN_ON: fan = True
        rth = RTH_FAN if fan else RTH_PASSIVE
        T += dt * (heat - (T - T_AMB) / rth) / C_TH
        # ----- sensors + estimator -----
        i_m = i + rng.normal(0, 0.3)
        v_m = v + rng.normal(0, 0.005)
        soc_e = ekf.step(i_m, v_m, T)
        # ----- logging -----
        for k, val in zip(log, [t, i, v, soc, soc_e, T, fan, phase, flag]):
            log[k].append(val)
        # ----- SOH data collection -----
        if phase == "rest" and rest_left <= 60:          # relaxed voltage -> OCV -> SOC
            rest_v.append(v_m)
        if phase == "charge":
            ah_chg += -i_m * dt / 3600
        # ----- phase transitions -----
        t += dt
        if phase == "discharge" and (soc <= SOC_LOW or v <= V_MIN + 0.1):
            phase = "rest"
        elif phase == "rest":
            rest_left -= dt
            if rest_left <= 0: phase = "charge"
        elif phase == "charge" and (-i < 2.0 or soc >= SOC_HIGH):
            break
    log = {k: np.array(v) for k, v in log.items()}
    # SOH: Ah put in during charge / SOC change (rested-OCV start -> ~full at CV cut-off)
    soc_rest = ocv_inv(np.mean(rest_v))
    q_hat = ah_chg / (SOC_FULL_AT_CUTOFF - soc_rest)
    return log, q_hat


# ----------------------------- Ageing campaign ----------------------------
def ageing_campaign(total_cycles=1000, step=100):
    q_true, q_est = Q0_AH, Q0_AH
    rows, logs, cyc = [], {}, 0
    while cyc <= total_cycles:
        r_scale = 1.0 + 1.5 * (1 - q_true / Q0_AH)        # resistance grows as capacity fades
        log, q_hat = run_cycle(q_true, r_scale, q_est)
        q_est = 0.3 * q_est + 0.7 * q_hat                  # light smoothing
        rows.append((cyc, q_true / Q0_AH * 100, q_est / Q0_AH * 100, log["T"].max(),
                     np.sqrt(np.mean((log["soc"] - log["soc_est"])[600:] ** 2)) * 100))
        logs[cyc] = log
        print(f"cycle {cyc:5d} | SOH true {rows[-1][1]:6.2f}% est {rows[-1][2]:6.2f}% | "
              f"Tmax {rows[-1][3]:5.1f}C | SOC RMSE {rows[-1][4]:.2f}%")
        # apply ageing for the next block of cycles (hotter cycles age faster)
        stress = 1 + 0.03 * (np.mean(log["T"]) - 25)
        q_true *= (1 - 0.0002 * stress) ** step
        cyc += step
    return np.array(rows), logs


# ----------------------------- Plotting -----------------------------------
def plot_cycle(log, title, fname):
    t = log["t"] / 60
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    ax[0, 0].plot(t, log["soc"] * 100, label="True SOC")
    ax[0, 0].plot(t, log["soc_est"] * 100, "--", label="EKF estimate")
    ax[0, 0].set_ylabel("SOC [%]"); ax[0, 0].legend()
    ax[0, 1].plot(t, log["v"], color="tab:red")
    ax[0, 1].axhline(V_MAX, ls=":", c="k"); ax[0, 1].axhline(V_MIN, ls=":", c="k")
    ax[0, 1].set_ylabel("Terminal voltage [V]")
    ax[1, 0].plot(t, log["i"], color="tab:green")
    ax[1, 0].set_ylabel("Current [A] (+ = discharge)"); ax[1, 0].set_xlabel("Time [min]")
    ax[1, 1].plot(t, log["T"], color="tab:orange", label="Cell temp")
    ax[1, 1].fill_between(t, 25, 70, where=log["fan"].astype(bool), alpha=0.15, label="Fan ON")
    ax[1, 1].axhline(T_DERATE, ls=":", c="r"); ax[1, 1].set_ylim(25, 55)
    ax[1, 1].set_ylabel("Temperature [°C]"); ax[1, 1].set_xlabel("Time [min]"); ax[1, 1].legend()
    for a in ax.ravel(): a.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)


def plot_soh(rows, fname):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rows[:, 0], rows[:, 1], "o-", label="True SOH")
    ax.plot(rows[:, 0], rows[:, 2], "s--", label="Estimated SOH")
    ax.set_xlabel("Cycle number"); ax.set_ylabel("SOH [% of nominal capacity]")
    ax.grid(alpha=0.3); ax.legend(); ax.set_title("State of Health tracking")
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)


if __name__ == "__main__":
    rows, logs = ageing_campaign(total_cycles=1000, step=100)
    first, last = min(logs), max(logs)
    plot_cycle(logs[first], "BMS - new battery (cycle 0)", "bms_cycle_new.png")
    plot_cycle(logs[last], f"BMS - aged battery (cycle {last})", "bms_cycle_aged.png")
    plot_soh(rows, "bms_soh.png")
    print("Saved plots.")
