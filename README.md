# Battery Management System (BMS) Simulation

Python simulation of a Battery Management System for an EV battery cell.

## Features
- Equivalent-circuit battery model (OCV + R0 + RC pair)
- SOC estimation using an Extended Kalman Filter
- SOH estimation by tracking capacity over 1000 cycles
- Thermal modeling with fan control and current derating
- CC-CV charging with voltage and temperature protection

## How to run
pip install numpy matplotlib
python bms_simulation.py

## Results

### New battery: SOC, voltage, current, temperature
![New battery cycle](bms_cycle_new.png)

### Aged battery
![Aged battery cycle](bms_cycle_aged.png)

### State of Health over cycles
![SOH over cycles](bms_soh.png)
