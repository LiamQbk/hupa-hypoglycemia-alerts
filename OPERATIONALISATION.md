# Operational choices fixed before any model was scored (22.12.2026, Kyiv time)
Where the registration (osf.io/q78dh) leaves room, the following was fixed before H1–H3 were computed.
1. Grid: Libre reading moved up to the next 15-min mark, so that a feature never uses data later than its grid time. Readings are "consecutive" if ≤ 30 min apart.
2. Alerts without any reading in the following 45 min, or before an episode excluded because of a gap, are neither true nor false.
3. Models are trained on points with glucose ≥ 70 mg/dL and an observable outcome; they are applied at every valid point.
4. False-alert matching: pooled over training patient-days (literal reading of item 12). Sensitivity: equal patient weights (item 16).
5. "Better fixed threshold" (H3) = the one of 70/80 with the higher mean net benefit over patients. Sensitivity: the better one within each patient.
6. L2 grid C = 0.001, 0.01, 0.1, 1 (standardised features); gradient boosting with fixed settings (no inner tuning).
7. Heart-rate hour band = 3 h; steps enter as log(1 + steps); wearable missingness is coded by two indicators (not worn; no baseline yet).
8. For pump users insulin/carbohydrates come from the pump export; manual Libre carbohydrate entries only if the pump has none (0025).
9. WASO is computed from stage segments between the first and last non-wake segment; gaps between merged episodes count as awake.
10. Patients without any evaluable episode do not enter the H1 mean.
