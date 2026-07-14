"""
Full Mamdani FIS with 27 Rules - IEEE Paper Implementation
Matches Table I in camera-ready paper
Install: pip install scikit-fuzzy numpy matplotlib
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Antecedents / Consequent
stress = ctrl.Antecedent(np.arange(0, 5.1, 0.1), 'stress')
sleep = ctrl.Antecedent(np.arange(0, 5.1, 0.1), 'sleep')
fatigue = ctrl.Antecedent(np.arange(0, 5.1, 0.1), 'fatigue')
intensity = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'intensity')

# Membership functions - Triangular as defined in paper Eq. (3)-(5)
stress['Low'] = fuzz.trimf(stress.universe, [0, 0, 2.5])
stress['Medium'] = fuzz.trimf(stress.universe, [1.5, 3, 4.5])
stress['High'] = fuzz.trimf(stress.universe, [3.5, 5, 5])

sleep['Low'] = fuzz.trimf(sleep.universe, [0, 0, 2.5])
sleep['Medium'] = fuzz.trimf(sleep.universe, [1.5, 3, 4.5])
sleep['High'] = fuzz.trimf(sleep.universe, [3.5, 5, 5])

fatigue['Low'] = fuzz.trimf(fatigue.universe, [0, 0, 2.5])
fatigue['Medium'] = fuzz.trimf(fatigue.universe, [1.5, 3, 4.5])
fatigue['High'] = fuzz.trimf(fatigue.universe, [3.5, 5, 5])

# Output - 5 levels
intensity['Very Low'] = fuzz.trimf(intensity.universe, [0, 0, 0.3])
intensity['Low'] = fuzz.trimf(intensity.universe, [0.1, 0.3, 0.5])
intensity['Moderate'] = fuzz.trimf(intensity.universe, [0.3, 0.5, 0.7])
intensity['High'] = fuzz.trimf(intensity.universe, [0.5, 0.8, 1.0])
intensity['Very High'] = fuzz.trimf(intensity.universe, [0.7, 1.0, 1.0])

# ========== 27 RULES - COMPLETE BASE (Table I) ==========
rules = []
# High Stress block
rules.append(ctrl.Rule(stress['High'] & sleep['Low'] & fatigue['High'], intensity['Very Low']))
rules.append(ctrl.Rule(stress['High'] & sleep['Low'] & fatigue['Medium'], intensity['Very Low']))
rules.append(ctrl.Rule(stress['High'] & sleep['Low'] & fatigue['Low'], intensity['Low']))
rules.append(ctrl.Rule(stress['High'] & sleep['Medium'] & fatigue['High'], intensity['Very Low']))
rules.append(ctrl.Rule(stress['High'] & sleep['Medium'] & fatigue['Medium'], intensity['Low']))
rules.append(ctrl.Rule(stress['High'] & sleep['Medium'] & fatigue['Low'], intensity['Low']))
rules.append(ctrl.Rule(stress['High'] & sleep['High'] & fatigue['High'], intensity['Low']))
rules.append(ctrl.Rule(stress['High'] & sleep['High'] & fatigue['Medium'], intensity['Moderate']))
rules.append(ctrl.Rule(stress['High'] & sleep['High'] & fatigue['Low'], intensity['Moderate']))
# Medium Stress
rules.append(ctrl.Rule(stress['Medium'] & sleep['Low'] & fatigue['High'], intensity['Very Low']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['Low'] & fatigue['Medium'], intensity['Low']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['Low'] & fatigue['Low'], intensity['Low']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['Medium'] & fatigue['High'], intensity['Low']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['Medium'] & fatigue['Medium'], intensity['Moderate']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['Medium'] & fatigue['Low'], intensity['Moderate']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['High'] & fatigue['High'], intensity['Moderate']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['High'] & fatigue['Medium'], intensity['High']))
rules.append(ctrl.Rule(stress['Medium'] & sleep['High'] & fatigue['Low'], intensity['High']))
# Low Stress
rules.append(ctrl.Rule(stress['Low'] & sleep['Low'] & fatigue['High'], intensity['Low']))
rules.append(ctrl.Rule(stress['Low'] & sleep['Low'] & fatigue['Medium'], intensity['Low']))
rules.append(ctrl.Rule(stress['Low'] & sleep['Low'] & fatigue['Low'], intensity['Moderate']))
rules.append(ctrl.Rule(stress['Low'] & sleep['Medium'] & fatigue['High'], intensity['Low']))
rules.append(ctrl.Rule(stress['Low'] & sleep['Medium'] & fatigue['Medium'], intensity['Moderate']))
rules.append(ctrl.Rule(stress['Low'] & sleep['Medium'] & fatigue['Low'], intensity['High']))
rules.append(ctrl.Rule(stress['Low'] & sleep['High'] & fatigue['High'], intensity['Moderate']))
rules.append(ctrl.Rule(stress['Low'] & sleep['High'] & fatigue['Medium'], intensity['High']))
rules.append(ctrl.Rule(stress['Low'] & sleep['High'] & fatigue['Low'], intensity['Very High']))

print(f"Total rules created: {len(rules)} - Should be 27")

# Control System
system = ctrl.ControlSystem(rules)
sim = ctrl.ControlSystemSimulation(system)

# Test Cases from Paper Table III
test_cases = [
    (5, 1, 5, "Case A High-Risk Overweight"),
    (3, 3, 3, "Case Medium"),
    (1, 5, 1, "Case B Fit Athlete"),
    (5, 3, 3, "High Stress Med Others"),
    (1, 3, 1, "Low Stress Low Fatigue"),
]

print("\n=== Fuzzy Validation (Matches Paper) ===")
for s,q,f, name in test_cases:
    sim.input['stress'] = s
    sim.input['sleep'] = q
    sim.input['fatigue'] = f
    sim.compute()
    w = sim.output['intensity']
    level = "Very Low" if w<0.25 else "Low" if w<0.4 else "Moderate" if w<0.65 else "High" if w<0.85 else "Very High"
    print(f"{name}: S={s} Q={q} F={f} -> W*={w:.2f} ({level})")

# For IEEE figure: generate surface? 
# You can also compute full mapping for heatmap
