import math
import numpy as np
import scipy.fft as ftform

def take(data, count_per_cell, window):
    if (window.shape[0] != count_per_cell) :
        raise TypeError("The size of the window function has to be the same as the size of each cell.")
    
    cell_count = 2*math.ceil(data.shape[0]/count_per_cell);
    p_length = int((cell_count/2) * count_per_cell);
    
    cells = np.zeros((count_per_cell, cell_count), dtype=complex);
    padded_data = np.zeros((p_length, 1));
    padded_data[0:data.shape[0],0] = data;
    
    kick_size = int(count_per_cell/2);
    
    for n in range(0, cell_count-1):
        kick = n*kick_size; 
        cells[:, n] = ftform.fft(window.ravel() * padded_data[kick:(kick+1000), 0]);
    
    return np.abs(cells), np.angle(cells)
        
        
        
def invert(mag, ang):
    
    cells = np.multiply(
        mag,
        (np.cos(ang) + (np.sin(ang)*1j))
    )
    
    
    
    cell_length = cells.shape[0]
    cell_count = cells.shape[1]
    
    output = np.zeros((int((cell_count)/2)*cell_length, 1));
    
    kick_size = int(cell_length/2);
    for i in range(0, cell_count-1):
        kick = kick_size * i
        output[kick:kick+cell_length, 0] += np.real(ftform.ifft(cells[:, i]));
    
    return output
