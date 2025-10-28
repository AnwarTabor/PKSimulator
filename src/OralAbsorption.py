import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


class OralAbsorption:
    def __init__(self, CL, Vc, Vp1, Qp1, ka , F=1.0, dose=500 ):
        self.CL = CL
        self.Vc = Vc
        self.Vp1 = Vp1
        self.Qp1 = Qp1
        self.ka = ka
        self.F = F
        self.dose = dose

    def dose_fn(self, t):
        return self.dose if t == 0 else 0
    
    def model(self, t, y):
        qa, qc, qp1 = y
        dose_input = self.dose_fn(t)

        #Absoption compartment
        dqa_dt = dose_input - self.ka

        #Central compartment
        dqc_dt = self.F * self.ka * qa - (self.CL / self.Vc) * qc - self.Qp1 * ((qc / self.Vc) - (qp1 / self.Vp1))

        #Peripheral compartment 
        dqp1_dt = self.Qp1 * ((qc / self.Vc) - (qp1 / self.Vp1))

        return [dqa_dt, dqc_dt, dqp1_dt]
    
    def simulate(self, t_end=24, n_points=200):
        t = np.linspace(0, t_end, n_points)
        y0 = [self.dose, 0, 0]
        sol = solve_ivp(self.model, [0, t_end], y0, t_eval=t, method='LSODA')
        qa, qc, qp1 = sol.y
        conc_gut = qa / 1
        conc_central = qc / self.Vc
        conc_peripheral = qp1 / self.Vp1
        return t, conc_central, conc_peripheral, conc_gut
    
    def plot(self, t, conc_central, conc_peripheral, conc_gut):
        fig, ax = plt.subplots(figsize=(10, 6))
        plt.plot(t, conc_central, label="Central (Plasma)", linewidth=2)
        plt.plot(t, conc_peripheral, label="Peripheral (Tissue)", linewidth=2)
        plt.plot(t, conc_gut, label="GI Tract", linestyle='--', linewidth=2)
        plt.xlabel("Time (hours)")
        plt.ylabel("Concentration (mg/L)")
        plt.title("Oral Absorption PK Model")
        plt.legend()
        plt.grid(True)
        plt.show()

#TEST
model = OralAbsorption(CL=1, Vc=10, Vp1=20, Qp1=0.5, ka=1.5, F=0.8, dose=500)
t, Cc, Cp, Cg = model.simulate(48)
model.plot(t, Cc, Cp, Cg)