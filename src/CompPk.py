import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

class TwoCompartmentPK:
    def __init__(self, CL, Vc, Vp1, Qp1, dose=500, route= 'iv'):
        self.CL = CL
        self.Vc = Vc
        self.Vp1 = Vp1
        self.Qp1 = Qp1
        self.dose = dose
        self.route = route

    def dose_fn(self, t):
        return self.dose if t == 0 else 0
    
    def model (self, t, y):
        qc, qp1 = y
        dose_input = self.dose_fn(t)
        dqc_dt = dose_input - (self.CL/self.Vc)*qc - self.Qp1*((qc/self.Vc)-(qp1/self.Vp1))
        dqp1_dt = self.Qp1*((qc/self.Vc)-(qp1/self.Vp1))
        return [dqc_dt, dqp1_dt]
    
    def simulate(self, t_end=24, n_points=200):
        t = np.linspace(0, t_end, n_points)
        y0 = [self.dose, 0]
        sol = solve_ivp(self.model, [0, t_end], y0, t_eval=t)
        qc, qp1 = sol.y
        conc_central = qc / self.Vc
        conc_peripheral = qp1 / self.Vp1
        return t, conc_central, conc_peripheral
    
    def plot(self, t, conc_central, conc_peripheral):
        plt.plot(t, conc_central, label="Central (Plasma)")
        plt.plot(t, conc_peripheral, label="Peripheral (Tissue)")
        plt.xlabel("Time (hours)")
        plt.ylabel("Concentration (mg/L)")
        plt.title("Two-Compartment PK Model")
        plt.legend()
        plt.grid(True)
        plt.show()

#TEST
model = TwoCompartmentPK(CL=1, Vc=10, Vp1=20, Qp1=0.5, dose=500)
t, Cc, Cp = model.simulate(48)
model.plot(t, Cc, Cp)