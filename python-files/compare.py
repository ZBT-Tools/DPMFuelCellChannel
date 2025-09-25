from store_hdf5 import compare_hdf5_groups, compare_data

iterations2check = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
#iterations2check = range(0, 99)
# iterations2check = [0]
base_group = "Base"
modified_group = "Modification-13"
file = "data.h5"
not_used_variables = {"_", "adapt_t",
                      "uaprox",
                      "Co2n",
                      "V_airn",
                      "Tn",
                      "Cwn",
                      "dt2",
                      "distance_compare",
                      "dvdt",
                      "r3find_plus",
                      "r6find",
                      "r3find_minus",
                      "r7find",
                      "r5find", "r4find",
                      "r5find2", "j", "d2", 
                      "row_indices", "d1", "col_indices", "sorted_indices",
                      "DR", "i", "ik", "i_e", "i_p",
                      "D0", "D2", "D3", "D4", "D5", "D6", "D7",
                      "a90", "b90", "r2find",
                      "a4", "alpha_42", "x4min", "x31", "x41", "x32", "c3",
                      "x3min", "alpha_GDL", "x42", "x34", "b4"
                      "alpha_wall", "theta_c", "Rnew3", "alpha_4", "x4max2", "theta_c_total",
                      "a3", "x3max", "y3min", "b3", "x33", "c4", "Rnew4", "x35", "alpha_wall",
                      "x4max", "b4",
                      "F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7",
                      "REC", "DP_v", "mask1", "DP_p", "U_I", "mask", "mask2", "DP3", "FShear", "index", "P_A",
                      "FPressure", "Fshearplug", "ADV", "FShear_ls",
                      "betap", "bp", "cp", "DPsinglephase",
                      "RegimeVolume", "E_data", "avregime_i", "S", "RegimeSaturation", "Time", "zdrop",
                       "nseg", "is_idx", "Lp", "zdrop_max", "walter_cell_volume", "Ap", "plottimer", "Vp", "Water", "segment",
                    "av_vol_frac_i", "Z", "Regime_vol", "Spk", "av_vol_frac", "RegimeSatSave", "permsave", "Dseg", "segment_start", "vol_fraction", 
                     "segment_end", "regime_cell_volume", "DZ", "overlap", "NZ", "regime", "segmentRegime", "zdrop_min", "avregime_new", "Lpk", "water_cell_volume",
                      "visualiseDropletCounter", "timer_tic", "mask_positive_volume",
                      "water_cond", "y_positions", "counts", "new_topologies", "x_positions",
                      "z_positions", "unique", "last_index", "timer_tic_coal"}

renamed_variables = {"L" : "channel_length", 
                     "H" : "channel_height",
                     "W" : "channel_width"
                     }

for iter in iterations2check:
    group_baseline = base_group + f"/iteration-{iter}"
    group_modifications = modified_group + f"/iteration-{iter}"
    print((10 * "+") + f" Check iteration {iter} " + (10 * "+"))
    compare_hdf5_groups(file, group_baseline, group_modifications, compare_data, renamed_variables , not_used_variables)