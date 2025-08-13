import h5py
import numpy as np
import git
import datetime as dt
import os
import logging
from typing import Any, Callable, Dict, Optional

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")

def save_dict_to_hdf5(group, data_dict, attributes=None):
    """
    Save selected types from a dictionary into an HDF5 group.
    
    Parameters:
    - group (h5py.Group): The HDF5 group to store data in.
    - data_dict (dict): Dictionary containing the data to save.
    - attributes (dict, optional): Metadata attributes to add to the group.
    """
    for key, value in data_dict.items():
        if isinstance(value, (int, float)):
            group.create_dataset(key, data=value)
        elif isinstance(value, str):
            if not value.startswith("__"):              # remove __ file__ etc.
                group.create_dataset(key, data=value)
        elif isinstance(value, np.ndarray):
            group.create_dataset(key, data=value)
        else:
            logging.info(f"Skipping key '{key}' with unsupported type: {type(value)}")

    if attributes:
        for attr_key, attr_val in attributes.items():
            group.attrs[attr_key] = attr_val


def save_data_to_hdf5(data:dict, metadata:dict, groupname:str):

    # get the git hash for the code version
    repo = git.Repo(search_parent_directories=True)
    sha = repo.head.object.hexsha
    metadata["git-hash"] = sha

    # get a timestamp
    timestamp = str(dt.datetime.now())
    metadata["timestamp"] = timestamp

    with h5py.File("data.h5", "a") as f:
        grp = f.create_group(groupname)
    
        save_dict_to_hdf5(grp, data, metadata)






def compare_data(a: Any, b: Any, aname: str, bname: str, float_tol: float = 1e-14) -> bool:
    """
    Compare two data elements (int, float, string, or numpy array) with robustness to floating point errors.
    """
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        # check if both arrays are empty
        if a.size == 0 and b.size == 0:
            return True
        
        # shape mismatch
        if a.shape != b.shape:
            logging.warning(f"Shape mismatch of {aname} and {bname}: {a.shape} vs {b.shape}")
            return False

        # comparison of floating point arrays
        if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
            result = np.allclose(a, b, atol=float_tol, rtol=0, equal_nan=True)
            if not result:
                # Find where they differ
                diff_indices = np.where(np.abs(a - b) > float_tol)
                if aname == bname:
                    logging.warning(f"Arrays {aname} not equal within tolerance (atol={float_tol}).")
                else:
                    logging.warning(f"Arrays {aname} and {bname} not equal within tolerance (atol={float_tol}).")
                if len(diff_indices) > 30:
                    logging.warning(f"Differences in {a} and {b} at {len(diff_indices)} indices")
                else:
                    logging.warning(f"Differences at indices: {diff_indices}")
                    logging.warning(f"a[{diff_indices}] = {a[diff_indices]}")
                    logging.warning(f"b[{diff_indices}] = {b[diff_indices]}")
            return result
        # non floating point arrays
        else:
            result = np.array_equal(a,b)
            if not result:
                logging.warning(f"Equality mismatch for variable '{aname}' (base line) vs '{bname}'")
            return result
        
    # regular floats
    elif isinstance(a, float) or isinstance(b, float):
        result = abs(float(a) - float(b)) <= float_tol
        if not result:
            logging.warning(f"floating point mismatch of {aname} (base line) and {bname}. Difference {a - b : .2E}")
        return result
    
    else:
        result = a == b
        if not result:
            logging.warning(f"Data mismatch of {aname}(base line) and {bname}")
        return result

def compare_hdf5_groups(
    file_path: str,
    group1_name: str,
    group2_name: str,
    compare_func: Callable[[Any, Any, str, str], bool],
    name_mapping: Optional[Dict[str, str]] = None,
    not_used_variables : set = None
) -> None:
    """
    Compare datasets within two groups in an HDF5 file using a custom comparison function.
    Supports optional variable name mapping between the groups.
    """
    with h5py.File(file_path, "r") as f:
        differences = 0
        group1 = f[group1_name]
        group2 = f[group2_name]

        variables1 = set(group1.keys())
        variables2 = set(group2.keys())

        # Apply mapping if provided
        mapped_vars1 = variables1
        mapped_vars2 = variables2

        if name_mapping: # Here we have a bug, it overwrites the keys and not updating them
            mapped_vars1 = variables1.union(set(name_mapping.keys()))
            mapped_vars2 = variables2.union(set(name_mapping.values()))

        all_vars = mapped_vars1.union(mapped_vars2)

        for var in all_vars:
            var1 = var
            var2 = var

            # filter out all non used variables (like not used or hidden in a function)
            if not_used_variables is not None:
                if var2 in not_used_variables:
                    continue
            if name_mapping and var in name_mapping:
                var2 = name_mapping[var]


            if var1 == "__file__" or var2 == "__file__":
                continue

            if var in name_mapping.values():
                continue

            if var1 not in group1:
                logging.warning(f"Variable '{var1}' is missing in group '{group1_name}'")
                differences += 1
                continue

            if var2 not in group2:
                logging.warning(f"Variable '{var2}' is missing in group '{group2_name}'")
                differences += 1
                continue

            data1 = group1[var1][()]
            data2 = group2[var2][()]


            if not compare_func(data1, data2, var1, var2):
                #logging.warning(f"Data mismatch for variable '{var1}' (group '{group1_name}') vs '{var2}' (group '{group2_name}')")
                differences += 1
        logging.warning(f"Number of differences: {differences}")

# simple storage routine for the droplets only
def store_droplet_array(filename:str, data_droplets:np.ndarray, dataset_name:str):
    with h5py.File(f"{filename}.h5", "a") as f:
        f.create_dataset(dataset_name, data=data_droplets)

# simple read function
def read_droplet_array(filename:str, dataset_name:str):
    with h5py.File(f"{filename}.h5", "r") as f:
        # Access the dataset by name
        data = f[dataset_name][:]
    return data

def test_function():
    array_eq = np.asarray([[1e-3, 1e-3, 2.3e-3], [1e-4, -4.3e-4, 5.4e-4]])
    float_number = 3.1415
    integer_number = 1024
    string_test = "This is my test string"

    return vars()

def test_function2():
    array_eq = np.asarray([[1e-3, 2e-3, 2.3e-3], [1e-4, -4.3e-4, 5.4e-4]])
    float_number = 3.1415
    integer_number = 1025
    string_test2 = "This is my test string"

    return vars()

if __name__ == "__main__":
    # Example usage

    vars1 = test_function()
    vars2 = test_function2()

    print(os.getcwd())

    # save_data_to_hdf5(vars1, dict(), "GroupA")
    # save_data_to_hdf5(vars2, dict(), "GroupB")
    compare_hdf5_groups(
        file_path="data.h5",
        group1_name="GroupA",
        group2_name="GroupB",
        compare_func=compare_data,
        name_mapping={"string_test" : "string_test2"},
        not_used_variables={"adapt_t"}
    )
