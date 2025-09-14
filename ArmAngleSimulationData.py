import scipy.io as sio
from scipy.signal import butter, filtfilt
import numpy as np
import matplotlib.pyplot as plt
import h5py
import EmgAnalysis as eg

PLOT_HEIGHT = 6
PLOT_WIDTH = 10
DYNAMIC = True

""" Filters """
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = fs / 2
    low = max(lowcut / nyq, 1e-5)
    high = min(highcut / nyq, 0.99)
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_lowpass(cutoff, fs, order=4):
    nyq = fs / 2
    cutoff = min(cutoff / nyq, 0.99)
    b, a = butter(order, cutoff, btype='low')
    return b, a

def process_emg(emg, fs):
    """Bandpass -> rectify -> lowpass to get EMG envelope"""
    b, a = butter_bandpass(20, 450, fs)
    emg_filt = filtfilt(b, a, emg)
    emg_rect = np.abs(emg_filt)
    b_lp, a_lp = butter_lowpass(5, fs)
    emg_env = filtfilt(b_lp, a_lp, emg_rect)
    return emg_env

def parabolic_segment(t, t_start, t_end, angle_min=0, angle_max=130):
    """Parabolic trajectory flexion->extension with max at midpoint"""
    duration = t_end - t_start
    t_rel = (t - t_start) / duration
    return angle_min + (angle_max - angle_min) * 4 * t_rel * (1 - t_rel)

def generate_angle_with_dynamic_buffer(time, emg_env, threshold=0.2, buffer_fraction=0.1, angle_min=0, angle_max=130, max_cycles=5):
    """
    Generate parabolic arm angles synchronized with EMG bursts.
    buffer_fraction: fraction of each burst duration to extend before and after
    """
    fs = 1 / np.mean(np.diff(time))

    # Smooth EMG to reduce noise
    b_smooth, a_smooth = butter_lowpass(1, fs)
    emg_smooth = filtfilt(b_smooth, a_smooth, emg_env)

    # Detect bursts above threshold
    active = emg_smooth > threshold

    bursts = []
    in_burst = False
    for i in range(len(active)):
        if active[i] and not in_burst:
            start = i
            in_burst = True
        elif not active[i] and in_burst:
            end = i
            in_burst = False
            bursts.append((start, end))
    if in_burst:
        bursts.append((start, len(active)-1))

    # Limit to max_cycles
    bursts = bursts[:max_cycles]

    # Generate parabolic arm angle with dynamic buffer
    angle = np.zeros_like(time)
    for start_idx, end_idx in bursts:
        burst_duration = end_idx - start_idx
        buffer_samples = int(buffer_fraction * burst_duration)

        t_start_idx = max(0, start_idx - buffer_samples)
        t_end_idx = min(len(time)-1, end_idx + buffer_samples)
        t_start = time[t_start_idx]
        t_end = time[t_end_idx]

        idx = (time >= t_start) & (time <= t_end)
        angle[idx] = parabolic_segment(time[idx], t_start, t_end, angle_min, angle_max)

    return np.deg2rad(angle), emg_smooth

def plotDynamicArmAngle():
    # ------------------------------
    # Load MATLAB file
    # ------------------------------
    mat_file = r"C:\Users\yenic\Documents\ICOS\Model\Scripts\Yeni MATLAB\dynamic_30%(6kg).mat"
    mat_data = sio.loadmat(mat_file)
    time = mat_data['Time'].squeeze()
    emg = mat_data['EMG'].squeeze()
    fs = 1 / np.mean(np.diff(time))

    # ------------------------------
    # Process EMG
    # ------------------------------
    emg_env = process_emg(emg, fs)

    # ------------------------------
    # Generate ideal parabolic arm angle with dynamic buffer
    # ------------------------------
    threshold = 0.25       # EMG threshold to detect true bursts
    buffer_fraction = 0.6 # extend 10% of each burst before and after
    angle_rad, emg_smooth = generate_angle_with_dynamic_buffer(time, emg_env, threshold=threshold, buffer_fraction=buffer_fraction)

    # Plot results 
    plt.figure(figsize=(12,6))

    plt.subplot(2,1,1)
    plt.plot(time, emg, alpha=0.5, label="Raw EMG")
    plt.plot(time, emg_env, label="EMG Envelope", linewidth=2)
    plt.plot(time, emg_smooth, label="Smoothed EMG", linewidth=2)
    plt.axhline(threshold, color='k', linestyle='--', label='Threshold')
    plt.xlabel("Time (s)")
    plt.ylabel("EMG (V)")
    plt.title("EMG Processing with Dynamic Buffer")
    plt.legend()

    plt.subplot(2,1,2)
    plt.plot(time, angle_rad, color="darkred", label="Parabolic Arm Angle (rad)")
    plt.xlabel("Time (s)")
    plt.ylabel("Angle (rad)")
    plt.title("Arm Angle Synchronised to Dynamic EMG Data")
    plt.legend()

    plt.tight_layout()
    plt.show()


""" STATIC """

def parabolic_flex_unflex(t, t_start, t_end, angle_min=0, angle_max=130):
    """
    Creates a smooth parabolic trajectory for a single flex-unflex cycle.
    Max angle at midpoint.
    """
    duration = t_end - t_start
    t_rel = (t - t_start) / duration  # normalize [0,1]
    return angle_min + (angle_max - angle_min) * 4 * t_rel * (1 - t_rel)

def generate_arm_angle(time, edge_idx, angle_min=0, angle_max=130):
    """
    Generate parabolic arm angle based on edge indices.
    """
    angle = np.zeros_like(time)
    for (start, end) in edge_idx:
        t_start, t_end = time[start], time[end]
        idx = (time >= t_start) & (time <= t_end)
        angle[idx] = np.deg2rad(parabolic_flex_unflex(time[idx], t_start, t_end, angle_min, angle_max))
    return angle

def plotArmAngleSimulation(mat_file_path):
    """Plots EMG, Force, and simulated Arm Angle"""
    # --- Load & process file (your eg functions) ---
    time, emg, force = eg.processFile(mat_file_path)
    edge_idx = eg.findEdgeIndices(force)
    eg.dfCollateFile(time, emg, force, edge_idx)

    # --- Generate arm angle using edge indices ---
    arm_angle = generate_arm_angle(time, edge_idx)

    # --- Plot ---
    fig, axes = plt.subplots(3, 1, figsize=(PLOT_WIDTH, PLOT_HEIGHT), sharex=True)
    fig.suptitle("Raw EMG, Force, and Simulated Arm Angle")

    # EMG
    axes[0].plot(time, emg, label="EMG")
    axes[0].set_title("Time vs EMG")
    axes[0].set_ylabel("EMG (V)")
    axes[0].grid(True)

    # Force + edge markers
    axes[1].plot(time, force, color="red", label="Force")
    for (rise, fall) in edge_idx:
        axes[1].axvline(x=time[rise], color="black", linestyle="--")
        axes[1].axvline(x=time[fall], color="black", linestyle="--")
    axes[1].set_title("Time vs Force")
    axes[1].set_ylabel("Force (N)")
    axes[1].grid(True)

    # Arm angle
    axes[2].plot(time, arm_angle, color="darkred", label="Arm Angle")
    axes[2].set_title("Time vs Arm Angle")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Angle (rad)")
    axes[2].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def saveArmAngleSimulation(mat_file_path, save_path, buffer_fraction=0.1):
    """
    Processes EMG/Force, generates arm angle, and saves results to .mat file.
    
    Parameters:
        mat_file_path (str): path to input .mat file with EMG/Force/Time
        save_path (str): path to save the output .mat file
        buffer_fraction (float): fraction of burst duration to extend parabola
    """
    # --- Load & process file using your existing functions ---
    time, emg, force = eg.processFile(mat_file_path)
    edge_idx = eg.findEdgeIndices(force)
    arm_angle = generate_arm_angle(time, edge_idx, buffer_fraction=buffer_fraction)

    # --- Save to .mat ---
    sio.savemat(r"c:/Users/yenic/Documents/ICOS/Model/Scripts/SimulationFiles", {
        "time": time,
        "arm_angle": arm_angle
    })
    print(f"Saved arm angle simulation to {save_path}")



def saveArmAngleSimulationDynamic(mat_file_path, save_file_path, threshold=0.25, buffer_fraction=0.6):
    """
    Processes EMG from the given .mat file, generates the parabolic arm angle,
    and saves both time and arm_angle to a new .mat file in MATLAB v5 format
    (compatible with Simulink).

    Parameters:
        mat_file_path (str): Path to input .mat file with 'Time' and 'EMG'.
        save_file_path (str): Path to save the output .mat file.
        threshold (float): EMG threshold to detect bursts.
        buffer_fraction (float): Fraction of burst duration to extend parabola.
    """
    # Load MATLAB file (must contain 'Time' and 'EMG')
    mat_data = sio.loadmat(mat_file_path)
    time = mat_data['Time'].squeeze()
    emg = mat_data['EMG'].squeeze()
    fs = 1 / np.mean(np.diff(time))

    # Process EMG (your custom function)
    emg_env = process_emg(emg, fs)

    # Generate parabolic arm angle (your custom function)
    angle_rad, _ = generate_angle_with_dynamic_buffer(
        time, emg_env,
        threshold=threshold,
        buffer_fraction=buffer_fraction
    )

    # Ensure column vectors for MATLAB
    time = time.reshape(-1, 1)
    angle_rad = angle_rad.reshape(-1, 1)

    # Save as MATLAB v5 MAT-file (Simulink-compatible)
    sio.savemat(
        save_file_path,
        {
            "time": time,
            "arm_angle": angle_rad
        },
        do_compression=True
    )

    print(f"Saved arm angle simulation to {save_file_path} (MATLAB v5 format)")



if __name__ == "__main__":
    mat_file_path = r"C:\Users\yenic\Documents\ICOS\Model\Scripts\Yeni MATLAB\dynamic_30%(6kg).mat"
    save_file_path = r"c:\Users\yenic\Documents\ICOS\Model\Scripts\SimulationFiles\Dynamic_Arm_Angle_6kg.mat"
    if DYNAMIC == True: 
        plotDynamicArmAngle()
        # saveArmAngleSimulationDynamic(mat_file_path, save_file_path)
