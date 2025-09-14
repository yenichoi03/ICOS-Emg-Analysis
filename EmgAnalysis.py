import scipy.io
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

from scipy.stats import linregress

WINDOW_LENGTH = 100 
FOREARM_MASS = 0.755
ARM_RADIUS_STATIC = 0.245
ARM_RADIUS_DYNAMIC = 0.345
ARM_RADIUS_COM = 0.43 * ARM_RADIUS_DYNAMIC
GRAVITY_ACCL = 9.81

SEGMENT_TIME = 2.56

PLOT_HEIGHT = 6
PLOT_WIDTH = 10

##################################################################################################

"""Helper Functions"""

##################################################################################################

def rms(emg):
    """Calculates the RMS of the emg signal"""
    return np.sqrt(np.mean(emg**2)) 

def movingRMS(emg):
    """Calculates the moving RMS of the emg signal with a set WINDOW_LENGTH and no window overlap"""
    rms_values = []
    for i in range(0, len(emg) - WINDOW_LENGTH + 1, WINDOW_LENGTH):  # Step size = window_size
        window = emg[i:i + WINDOW_LENGTH]
        rms_values.append(np.sqrt(np.mean(window**2)))
    return np.array(rms_values)


def calcVoluntaryTorque(force):
    """Calculates the voluntary torque using the given force. Arm angle is at 90 degrees"""
    force_torque = force * ARM_RADIUS_STATIC
    arm_torque =  FOREARM_MASS * GRAVITY_ACCL * ARM_RADIUS_COM
    voluntary_torque = force_torque + arm_torque
    return voluntary_torque

def findEdgeIndices(signal):
    """Finds rising and falling edges in the signal and returns (start, end) tuples."""
    threshold = 0.60 * max(signal)
    starts, ends = [], []

    for i in range(1, len(signal)):
        if signal[i-1] < threshold and signal[i] >= threshold:
            truncate_idx = i + int(0.01 * (max(signal)))
            starts.append(truncate_idx)
        if signal[i-1] >= threshold and signal[i] < threshold:
            truncate_idx = i - int(0.01 * (max(signal)))
            ends.append(truncate_idx)

    # Pair up rising and falling edges
    segments = []
    for s, e in zip(starts, ends):
        if e > s:
            segments.append((s, e))

    return segments


def timeShift(data_shift, data_stationary, time):
    """Shifts the data by the specified amount, filling with NaNs"""
    interval = (time >= 0) & (time <= 0.125)
    section_shift = data_shift[interval]
    section_stationary = data_stationary[interval]

    peak_index_shift = data_shift.tolist().index(max(section_shift))
    peak_index_stationary = data_stationary.tolist().index(max(section_stationary))  
    shift_amount = peak_index_stationary - peak_index_shift  

    if shift_amount > 0:
        return np.concatenate((np.full(shift_amount, np.nan), data_shift[:-shift_amount]))
    elif shift_amount < 0:
        return np.concatenate((data_shift[-shift_amount:], np.full(-shift_amount, np.nan)))
    else:
        return data_shift

def processFile(filename):
    """Processes a single .mat file and returns time, emg, and force arrays"""
    mat_data = scipy.io.loadmat(filename)
    emg = mat_data['EMG'].flatten() 
    force = mat_data['Force'].flatten() * GRAVITY_ACCL
    time = mat_data['Time'].flatten()
    return time, emg, force

##################################################################################################

"""Df Functions"""

##################################################################################################

def dfCollateFile(time, emg, force, indices):
    """Puts the emg data into a pandas DataFrame and prints it in a tabular format"""

    attempts = []
    durations = []
    max_forces = []
    mean_forces = []
    max_emgs = []
    emg_rms_vals = []

    for attempt_num, (start, end) in enumerate(indices, start=1):
        force_seg = force[start:end]
        emg_seg = emg[start:end]
        time_seg = time[start:end]

        attempts.append(attempt_num)
        durations.append(time_seg[-1] - time_seg[0])
        max_forces.append(np.max(force_seg))
        mean_forces.append(np.mean(force_seg))
        max_emgs.append(np.max(emg_seg))
        emg_rms_vals.append(rms(emg_seg))

    emg_df = pd.DataFrame({
        "Attempt": attempts,
        "Duration (s)": durations,
        "Max Force (N)": max_forces,
        "Mean Force (N)": mean_forces,
        "Max EMG (V)": max_emgs,
        "EMG RMS (V)": emg_rms_vals
    })

    print(emg_df)
    return emg_df

def dfCollateData(time, emg, force, indices, filename ):
    """Gets the emg data from multiple files in a directory and puts it into a pandas DataFrame"""

    all_data = []

    for attempt, (start, end) in enumerate(indices, start=1):
        force_seg = force[start:end]
        emg_seg = emg[start:end]
        time_seg = time[start:end]

        cutoff_time = time_seg[0] + SEGMENT_TIME
        cutoff_idx = np.searchsorted(time_seg, cutoff_time)  # find index where time >= cutoff_time

        # truncate all signals
        force_seg = force_seg[:cutoff_idx]
        emg_seg = emg_seg[:cutoff_idx]
        time_seg = time_seg[:cutoff_idx]

        file_data = pd.DataFrame({
            "File": [filename],
            "Attempt": [attempt],
            "Duration (s)": [time_seg[-1] - time_seg[0]],
            "Max Force (N)": [np.max(force_seg)],
            "Mean Force (N)": [np.mean(force_seg)],
            "Max EMG (V)": [np.max(emg_seg)],
            "EMG RMS (V)": [rms(emg_seg)], 
            "Mean Voluntary Torque (Nm)": [calcVoluntaryTorque(np.mean(force_seg))]    
        })

        all_data.append(file_data)
    return pd.concat(all_data, ignore_index=True)

def dfStaticData(mat_directory_path):
    """Gets the emg data from multiple files in a directory and puts it into a pandas DataFrame"""
    all_trials_data = []
    for trial in os.listdir(mat_directory_path):
        full_path = os.path.join(mat_directory_path, trial)
        if os.path.isfile(full_path):
            mat_data = scipy.io.loadmat(full_path)
            emg = mat_data['EMG'].flatten() 
            force = mat_data['Force'].flatten() * GRAVITY_ACCL
            time = mat_data['Time'].flatten()

            df_trial = dfCollateData(time, emg, force, findEdgeIndices(force), trial)
            all_trials_data.append(df_trial)

    final_df = pd.concat(all_trials_data, ignore_index=True)
    print(final_df)
    return final_df

##################################################################################################

"""Plotting Functions"""

##################################################################################################

def plotEmgDataFile(mat_file_path):
    """Plots raw EMG/Force and RMS EMG/Force in separate figures"""
    time, emg, force = processFile(mat_file_path)
    
    emg_rms = movingRMS(emg)
    force_rms = movingRMS(force)
    time_rms = time[:len(emg_rms)] 

    edge_idx = findEdgeIndices(force)
    dfCollateFile(time, emg, force, edge_idx)

    # Plot the raw data
    fig1, axes1 = plt.subplots(2, 1, figsize=(PLOT_WIDTH, PLOT_HEIGHT), sharex=True)
    fig1.suptitle("Raw EMG and Force")


    axes1[0].plot(time, emg, label="EMG")
    axes1[0].set_title("Time vs EMG")
    axes1[0].set_xlabel("Time (s)")
    axes1[0].set_ylabel("EMG (V)")
    axes1[0].set_xlim(left=time[0], right=time[-1])
    axes1[0].grid(True)


    axes1[1].plot(time, force, color="red", label="Force")
    for (rise, fall) in edge_idx:
        axes1[1].axvline(x=time[rise], color="black", linestyle="--")
        axes1[1].axvline(x=time[fall], color="black", linestyle="--")
 
    axes1[1].set_title("Time vs Force")
    axes1[1].set_xlabel("Time (s)")
    axes1[1].set_ylabel("Force (N)")
    axes1[1].set_xlim(left=time[0], right=time[-1])
    axes1[1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Plot the RMS data 
    fig2, axes2 = plt.subplots(2, 1, figsize=(PLOT_WIDTH, PLOT_HEIGHT), sharex=True)
    fig2.suptitle("RMS EMG and Force")

    axes2[0].plot(time_rms, emg_rms, color="blue", label="EMG RMS")
    axes2[0].set_title("Time vs EMG RMS")
    axes2[0].set_xlabel("Time (s)")
    axes2[0].set_ylabel("EMG RMS (V)")
    axes2[0].set_xlim(left=time_rms[0], right=time_rms[-1])
    axes2[0].grid(True)

    axes2[1].plot(time_rms, force_rms, color="purple", label="Force RMS")
    axes2[1].set_title("Time vs Force RMS")
    axes2[1].set_xlabel("Time (s)")
    axes2[1].set_ylabel("Force RMS (N)")
    axes2[1].set_xlim(left=time_rms[0], right=time_rms[-1])
    axes2[1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def linearRegressionResults(independent, dependent):
    """Performs a linear least-squares regression on the rms values and the force"""

    slope, intercept, r_value, p_value, std_err = linregress(independent, dependent)
    regression_results = pd.DataFrame({
        'Slope': [slope],
        'Intercept': [intercept],
        'R Value': [r_value],
        'P Value': [p_value],
        'Standard Error': [std_err]
    })

    df_str = regression_results.to_string(index=False)

    results_tabular = "-" * (len(df_str.splitlines()[0]) + 10) 
    for line in df_str.splitlines():
        results_tabular += f"\n{line}"
    # results_tabular += f"\n\n" + "-" * (len(df_str.splitlines()[0]) *2)

    print(f"\n{independent.name} vs {dependent.name} Linear Regression Results:")
    print(results_tabular)
    return slope, intercept


def plotEmgStaticContractions(directory_path):
    """Plots the relationships between EMG RMS and the Force using matplotlib"""

    static_data = dfStaticData(directory_path).copy() 
    force_slope, force_intercept = linearRegressionResults(static_data["Mean Force (N)"], static_data["EMG RMS (V)"])
    torque_slope, torque_intercept = linearRegressionResults(static_data["Mean Voluntary Torque (Nm)"], static_data["EMG RMS (V)"])

    force_regression_line = force_slope * static_data["Mean Force (N)"] + force_intercept
    torque_regression_line = torque_slope * static_data["Mean Voluntary Torque (Nm)"] + torque_intercept
                
    fig1, axes1 = plt.subplots(2, 1, figsize=(PLOT_WIDTH, PLOT_HEIGHT), sharex=False)
    fig1.suptitle("Static Contractions")

    axes1[0].plot(static_data["Mean Force (N)"], force_regression_line, color="darkblue", linestyle="--", label="Linear Regression")
    axes1[0].scatter(static_data["Mean Force (N)"], static_data["EMG RMS (V)"], s=10, color="deepskyblue", marker="o")
    axes1[0].set_title("Force vs EMG RMS")
    axes1[0].set_xlabel("Mean Force (N)")
    axes1[0].set_ylabel("EMG RMS (V)")
    axes1[0].grid(True)

    axes1[1].plot(static_data["Mean Voluntary Torque (Nm)"], torque_regression_line, color="darkblue", linestyle="--", label="Linear Regression")
    axes1[1].scatter(static_data["Mean Voluntary Torque (Nm)"], static_data["EMG RMS (V)"], s=10, color="deepskyblue", marker="o")
    axes1[1].set_title("Voluntary Torque vs EMG RMS")
    axes1[1].set_xlabel("Voluntary Torque (Nm)")
    axes1[1].set_ylabel("EMG RMS (V)")
    axes1[1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()




def plotemgFFT(emg, force, time):
    """Plots the FFT of the EMG and Force signals using matplotlib"""

    emg_rms = movingRMS(emg)
    force_rms = movingRMS(force)
    time_rms = time[:len(emg_rms)]

    emg_fft = np.fft.fft(emg_rms)
    force_fft = np.fft.fft(force_rms)

    emg_freq = np.fft.fftfreq(len(emg_rms), d=(time_rms[1] - time_rms[0]))
    force_freq = np.fft.fftfreq(len(force_rms), d=(time_rms[1] - time_rms[0]))

    fig, axes = plt.subplots(2, 1, figsize=(PLOT_WIDTH, PLOT_HEIGHT))
    fig.suptitle("FFT of EMG and Force Signals")

    axes[0].plot(emg_freq[:len(emg_freq)//2], np.abs(emg_fft)[:len(emg_fft)//2], color="blue")
    axes[0].set_title("EMG FFT")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Magnitude")
    axes[0].grid(True)

    axes[1].plot(force_freq[:len(force_freq)//2], np.abs(force_fft)[:len(force_fft)//2], color="red")
    axes[1].set_title("Force FFT")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude")
    axes[1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":

    """Path sFiles"""
    # Mat static library 
    mat_directory_path = r"C:\Users\yenic\Documents\ICOS\Model\Scripts\Yeni MATLAB\Static"
    mat_file_path = r"C:\Users\yenic\Documents\ICOS\Model\Scripts\Yeni MATLAB\Static\static_30%(6kg).mat"  

    """Plotting Functions"""
    # plotEmgDataFile(mat_file_path)
    plotEmgStaticContractions(mat_directory_path)

