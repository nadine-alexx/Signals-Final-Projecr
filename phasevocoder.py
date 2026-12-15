import numpy as np
import scipy as sp
import math

def find_peaks(input, limit):

    output = np.zeros(input.shape);
    
    max_len = input.shape[0];
    max_cells = input.shape[1];

    for j in range(0, max_cells):
        data = input[:, j]
        
        for i in range(0, max_len):
            
            if (data[i] >= limit):
                if (i == 0) and (data[i] > data[i+1]):
                    output[i, j] = 1;
                elif (i > 0) and (i < max_len-1) and (data[i] > data[i+1]) and (data[i] > data[i-1]):
                    output[i, j] = 1;            
                elif (i == (max_len-1)) and (data[i] > data[i-1]) :
                    output[i, j] = 1; 
                else:
                    output[i, j] = 0;
                
    return output;


def execute(mags, angs, sr, m):
    
    peaks = find_peaks(mags, 0.2);
    
    output_mag = np.zeros((
        round(mags.shape[0]*m),
        mags.shape[1]
    ))
    output_phase = np.zeros(output_mag.shape);
    
    n_cells = mags.shape[1];
    n_csize = mags.shape[0];
    nn_csize = round(n_csize*m)
    
    f_dt = (angs.shape[0])/(2*sr);
    nf_dt = f_dt*m;
    
    # step1: step through each frame
    # step2: in each frame, analyze each peak for it's frequency
    # step3: get the frequency and load it into the output mag thing
    # step4: take this new data and calculate the phase
    # step5: write the new phase into the output phase thing
    
    for c in range(0, n_cells-1):
        for s in range(0, n_csize-1):       
            if (peaks[s, c]): # if we're handling a peak
                b_fq = (s*sr)/n_csize; #this is the center frequency of this bin.
                sens = 44000/n_csize; # this is the sensitivity of the system.    
                sens += 1;

                test_freq = 0;
                index = 0;  
                
                while ((abs(test_freq-b_fq) > sens)):
                    test_freq = (angs[s, c]-angs[s+1, c]+(math.tau*(index+1)))/(f_dt*math.tau)
                    index += 1
                
                
                fin_magnitude = mags[s, c] # this is the magnitude of that frequency            
                new_index = round((nn_csize * test_freq) / sr); # this is the index of the location of the frequency in the new cell.
                
                #define the magnitude
                output_mag[new_index, c] = fin_magnitude;
                
                #define the phase
                if (c > 0):
                    output_phase[new_index, c] = output_phase[new_index, c-1] + math.tau * test_freq * nf_dt;

                if (new_index != 0):                                
                    output_mag[new_index-1, c] = output_mag[new_index, c]/2.1;
                    output_phase[new_index-1, c] = output_phase[new_index, c] + (1%2)*math.pi
                    

                if (new_index != nn_csize-1):
                    output_mag[new_index+1, c] = output_mag[new_index, c]/1.8;
                    output_phase[new_index+1, c] = output_phase[new_index, c] + (1%2)*math.pi
                    
    
    return output_mag, output_phase;



