from store_hdf5 import compare_hdf5_groups, compare_data

iterations2check = [0, 10, 50, 99]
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
                      "distance_compare"}

for iter in iterations2check:
    group_baseline = base_group + f"/iteration-{iter}"
    group_modifications = modified_group + f"/iteration-{iter}"
    print((10 * "+") + f" Check iteration {iter} " + (10 * "+"))
    compare_hdf5_groups(file, group_baseline, group_modifications, compare_data, dict(), not_used_variables)