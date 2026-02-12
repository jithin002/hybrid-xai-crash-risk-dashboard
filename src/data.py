import numpy as np
import pandas as pd


def simulate_crash_dataset(n=3000, random_state=42):
    """Create a realistic-ish synthetic crash dataset with engineered features.
    See the app for more details about features and targets.
    """
    rng = np.random.RandomState(random_state)
    speed = rng.normal(loc=60, scale=20, size=n).clip(5, 200)
    impact_angle = rng.uniform(0, 180, n)
    vehicle_type = rng.choice([0,1,2,3], size=n, p=[0.5,0.25,0.15,0.1])
    occupant_age = rng.normal(40, 18, n).clip(1, 100)
    occupant_seat = rng.choice([0,1,2], size=n, p=[0.6,0.3,0.1])
    airbag = rng.binomial(1, p=0.7, size=n)
    restraint = rng.binomial(1, p=0.85, size=n)
    crash_location = rng.choice([0,1,2,3], size=n, p=[0.6,0.25,0.1,0.05])
    structure_integrity = rng.beta(2,5,size=n)
    road_condition = rng.choice([0,1,2], size=n, p=[0.8,0.15,0.05])
    speed_diff = (rng.normal(0, 15, n) + speed*0.1).clip(-50,200)

    risk_score = (
        0.03*speed
        + 0.02*(impact_angle>60).astype(float)*impact_angle/30
        + 0.2*(vehicle_type==3).astype(float)
        + 0.01*(occupant_age-30).clip(0)
        - 0.15*restraint
        - 0.05*airbag
        + 0.5*(crash_location==1).astype(float)
        + 1.2*(crash_location==3).astype(float)
        + 1.0*(structure_integrity<0.3).astype(float)
        + 0.3*(road_condition==2).astype(float)
        + 0.02*np.abs(speed_diff)
    )

    p_fracture = 1/(1+np.exp(-( -4 + 0.04*speed + 0.8*(vehicle_type==3).astype(float) + 0.6*(structure_integrity<0.4).astype(float) + 0.02*(occupant_age))))
    fracture = rng.binomial(1, p_fracture)

    noise = rng.normal(0,1,n)
    severity_raw = risk_score + noise
    bins = np.percentile(severity_raw, [20,50,85])
    injury_severity = np.digitize(severity_raw, bins)

    base_cost = (100 + 50*(vehicle_type==1) + 150*(vehicle_type==2) + 200*(vehicle_type==3))
    damage_cost = (base_cost + 20*speed + 1500*(structure_integrity<0.4).astype(float) + rng.exponential(scale=500, size=n))
    damage_cost = damage_cost.round(2)

    df = pd.DataFrame({
        'speed': speed,
        'impact_angle': impact_angle,
        'vehicle_type': vehicle_type,
        'occupant_age': occupant_age,
        'occupant_seat': occupant_seat,
        'airbag': airbag,
        'restraint': restraint,
        'crash_location': crash_location,
        'structure_integrity': structure_integrity,
        'road_condition': road_condition,
        'speed_diff': speed_diff,
        'fracture': fracture,
        'injury_severity': injury_severity,
        'damage_cost': damage_cost
    })
    return df
