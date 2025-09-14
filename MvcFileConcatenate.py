import numpy as np
import scipy.io as sio
import EmgAnalysis as eg

import scipy.io
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

GRAVITY_ACCL = 9.81
PLOT_HEIGHT = 6
PLOT_WIDTH = 10


def extractMvcEmgContinuous(files_list):
    """Extracts MVC EMG segments and returns concatenated arrays with continuous time"""
    mvc_emg = []
    mvc_time = []

    current_time = 0  # start new continuous time at 0

    for file_path in files_list:
        time, emg, force = eg.processFile(file_path)
        edge_idx = eg.findEdgeIndices(force)

        for start, end in edge_idx:
            segment_emg = emg[start:end]
            segment_time = time[start:end]

            # Make segment time start at current_time
            segment_time_cont = segment_time - segment_time[0] + current_time

            mvc_emg.append(segment_emg)
            mvc_time.append(segment_time_cont)

            # Update current_time for next segment
            current_time = segment_time_cont[-1] + (segment_time[1] - segment_time[0])

    mvc_emg = np.concatenate(mvc_emg)
    mvc_time = np.concatenate(mvc_time)

    return mvc_time, mvc_emg

def plotMvcEmg(mvc_time, mvc_emg):
    """Plot concatenated MVC EMG"""
    plt.figure(figsize=(PLOT_WIDTH, PLOT_HEIGHT))
    plt.plot(mvc_time, mvc_emg, label='MVC EMG')
    plt.xlabel('Time (s)')
    plt.ylabel('EMG (V)')
    plt.title('Concatenated MVC EMG')
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    files = [r"Scripts\Yeni MATLAB\static_MVC.mat"]  
    output_file = r"Scripts\Yeni MATLAB\mvc_emg_concat.mat"

    mvc_time, mvc_emg = extractMvcEmgContinuous(files)
    plotMvcEmg(mvc_time, mvc_emg)

    # Save to .mat
    scipy.io.savemat(output_file, {'mvc_emg': mvc_emg, 'mvc_time': mvc_time})
    print(f"Saved concatenated MVC EMG to {output_file}")
