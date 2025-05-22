from store_hdf5 import compare_hdf5_groups, compare_data

iterations2check = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]
# iterations2check = [0]
base_group = "Base"
modified_group = "Modification-03"
file = "data.h5"
not_used_variables = {"adapt_t",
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
                      "D0", "D2", "D3", "D4", "D5", "D6", "D7"}

for iter in iterations2check:
    group_baseline = base_group + f"/iteration-{iter}"
    group_modifications = modified_group + f"/iteration-{iter}"
    print((10 * "+") + f" Check iteration {iter} " + (10 * "+"))
    compare_hdf5_groups(file, group_baseline, group_modifications, compare_data, dict(), not_used_variables)