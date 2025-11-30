import csv
import math
import random
import os
import numpy as np

# --- CONFIGURATION ---
OUTPUT_DIR = "adas_training_data_v2"
SAMPLES_PER_CLASS = 200   # More samples for better generalization
DURATION_SEC = 1.0        # 2 seconds window (Matches your model)
HZ = 30                   # 30 FPS
TIME_STEP = 1.0 / HZ
TOTAL_FRAMES = int(DURATION_SEC * HZ)

# Physics Constants
SPEED_MPS = 22.0          # ~80 km/h
LANE_WIDTH = 3.5          # meters

# --- REALISM PARAMETERS (The Secret Sauce) ---
# We add random "jitter" to simulate YOLO shaking and road bumps
NOISE_LEVEL_V = 0.5       # Velocity noise (m/s)
NOISE_LEVEL_A = 0.8       # Accel noise (m/s^2)

os.makedirs(OUTPUT_DIR, exist_ok=True)

def write_csv(filename, data):
    keys = ['timestamp', 'vx', 'vy', 'ax', 'ay']
    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)

def add_noise(val, noise_level):
    """Adds Gaussian noise to mimic real-world sensor jitter"""
    return val + np.random.normal(0, noise_level)

def generate_normal(sample_id):
    """
    Scenario 1: NORMAL DRIVING (Real Version)
    Real cars don't drive in straight lines. They drift slightly in the lane.
    """
    data = []
    # Randomize initial speed (some drive 60kmh, some 90kmh)
    curr_vy = SPEED_MPS + random.uniform(-5.0, 5.0) 
    
    # "Lane Drift": Slow sinusoidal wandering within the lane
    drift_freq = random.uniform(0.2, 0.5)
    drift_amp = random.uniform(0.05, 0.2)
    
    for f in range(TOTAL_FRAMES):
        t = f * TIME_STEP
        
        # Physics: Drifting left/right slowly
        real_vx = math.sin(t * drift_freq) * drift_amp
        real_ax = math.cos(t * drift_freq) * drift_amp * drift_freq
        
        # Physics: Tiny throttle fluctuations
        real_ay = random.uniform(-0.1, 0.1)
        curr_vy += real_ay * TIME_STEP
        
        data.append({
            'timestamp': f * (TIME_STEP * 1000),
            'vx': add_noise(real_vx, NOISE_LEVEL_V), # Noisy!
            'vy': add_noise(curr_vy, NOISE_LEVEL_V),
            'ax': add_noise(real_ax, NOISE_LEVEL_A), 
            'ay': add_noise(real_ay, NOISE_LEVEL_A)
        })
    
    write_csv(f"{OUTPUT_DIR}/normal.{sample_id}.csv", data)

def generate_brake(sample_id):
    """
    Scenario 2: BRAKING (Real Version)
    Real braking is jerky. People tap the pedal, then press hard.
    """
    data = []
    curr_vy = SPEED_MPS + random.uniform(-2.0, 5.0)
    curr_ay = 0.0
    
    brake_start = random.randint(int(0.2*TOTAL_FRAMES), int(0.6*TOTAL_FRAMES))
    target_decel = random.uniform(-6.0, -9.0) # Varies between hard/soft stops
    
    for f in range(TOTAL_FRAMES):
        if f >= brake_start:
            # Human Reaction: We don't hit max brake instantly. 
            # We ramp up, and sometimes fluctuate (ABS pulsing)
            ramp_speed = random.uniform(0.5, 1.5)
            fluctuation = random.uniform(-1.0, 1.0) # Foot shaking
            
            curr_ay = max(curr_ay - ramp_speed, target_decel + fluctuation)
            curr_vy += curr_ay * TIME_STEP
            if curr_vy < 0: curr_vy = 0
        else:
            curr_ay = random.uniform(-0.2, 0.2) # Coasting noise

        data.append({
            'timestamp': f * (TIME_STEP * 1000),
            'vx': add_noise(0.0, NOISE_LEVEL_V),
            'vy': add_noise(curr_vy, NOISE_LEVEL_V),
            'ax': add_noise(0.0, NOISE_LEVEL_A),
            'ay': add_noise(curr_ay, NOISE_LEVEL_A) # Key Signal
        })

    write_csv(f"{OUTPUT_DIR}/brake.{sample_id}.csv", data)

def generate_swerve(sample_id):
    """
    Scenario 3: SWERVE (Real Version)
    Swerves can be lazy (lane change) or aggressive (evasion).
    """
    data = []
    start_frame = random.randint(int(0.2*TOTAL_FRAMES), int(0.5*TOTAL_FRAMES))
    direction = random.choice([-1, 1])
    
    # Variability: Some swerves are fast (1s), some slow (2s)
    maneuver_time = random.uniform(0.6, 0.9) 
    
    for f in range(TOTAL_FRAMES):
        t = f * TIME_STEP
        t_start = start_frame * TIME_STEP
        
        vx = 0.0
        ax = 0.0
        
        if f >= start_frame:
            dt = t - t_start
            if dt <= maneuver_time:
                progress = dt / maneuver_time
                # Sigmoid Physics
                vx = direction * (LANE_WIDTH / maneuver_time) * (1 - math.cos(2 * math.pi * progress))
                ax = direction * (2 * math.pi * LANE_WIDTH / (maneuver_time**2)) * math.sin(2 * math.pi * progress)
        
        data.append({
            'timestamp': f * (TIME_STEP * 1000),
            'vx': add_noise(vx, NOISE_LEVEL_V), # Key Signal (with noise)
            'vy': add_noise(SPEED_MPS, NOISE_LEVEL_V),
            'ax': add_noise(ax, NOISE_LEVEL_A),
            'ay': add_noise(0.0, NOISE_LEVEL_A)
        })

    write_csv(f"{OUTPUT_DIR}/swerve.{sample_id}.csv", data)

if __name__ == "__main__":
    print(f"Generating {SAMPLES_PER_CLASS*3} REALISTIC scenarios...")
    for i in range(SAMPLES_PER_CLASS):
        generate_normal(i)
        generate_brake(i)
        generate_swerve(i)
    print(f"✅ Done! Files saved in '{OUTPUT_DIR}'")