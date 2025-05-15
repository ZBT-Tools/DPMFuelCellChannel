import h5py
import numpy as np
import git
import datetime as dt
import os
import logging
from typing import Any, Callable, Dict, Optional

def save_dict_to_hdf5(group, data_dict, attributes=None):
    """
    Save selected types from a dictionary into an HDF5 group.
    
    Parameters:
    - group (h5py.Group): The HDF5 group to store data in.
    - data_dict (dict): Dictionary containing the data to save.
    - attributes (dict, optional): Metadata attributes to add to the group.
    """
    for key, value in data_dict.items():
        if isinstance(value, (int, float, str)):
            group.create_dataset(key, data=value)
        elif isinstance(value, np.ndarray):
            group.create_dataset(key, data=value)
        else:
            print(f"Skipping key '{key}' with unsupported type: {type(value)}")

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




# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(message)s")

def compare_data(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    """
    Compare two data elements (int, float, string, or numpy array) with robustness to floating point errors.
    """
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.shape != b.shape:
            logging.debug(f"Shape mismatch: {a.shape} vs {b.shape}")
            return False
        if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
            return np.allclose(a, b, atol=float_tol, rtol=0)
        else:
            return np.array_equal(a, b)
    elif isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) <= float_tol
    else:
        return a == b

def compare_hdf5_groups(
    file_path: str,
    group1_name: str,
    group2_name: str,
    compare_func: Callable[[Any, Any], bool],
    name_mapping: Optional[Dict[str, str]] = None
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

            if name_mapping and var in name_mapping:
                var2 = name_mapping[var]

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

            if not compare_func(data1, data2):
                logging.warning(f"Data mismatch for variable '{var1}' (group '{group1_name}') vs '{var2}' (group '{group2_name}')")
                differences += 1
        logging.warning(f"Number of differences: {differences}")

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
        name_mapping={"string_test" : "string_test2"}
    )
