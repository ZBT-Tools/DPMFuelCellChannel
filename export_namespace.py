#!/usr/bin/python
import json
import numpy as np


def export_namespace_to_json(filename, namespace=None):
    """
    Exports the current namespace (or a provided namespace) to a JSON file.

    Args:
        filename (str): The name of the JSON file to save to.
        namespace (dict, optional): The namespace to export. 
                                     Defaults to the current local namespace.
    
    Example usage:
        a = 10
        b = [1, 2, 3]
        export_namespace_to_json('namespace.json', locals())
    """
    if namespace is None:
        raise ValueError("Namespace must be provided (e.g., use locals() or globals()).")
    
    # Filter out non-serializable objects
    serializable_namespace = {}
    for key, value in namespace.items():
        if isinstance(value, np.ndarray):
            np_dict = {"np_array" : True,
                        'data': value.tolist(),
                        'dtype': str(value.dtype),
                        'shape': value.shape}
            value = np_dict
        try:
            # Try encoding the value to ensure it's serializable
            json.dumps(value)
            serializable_namespace[key] = value
        except TypeError:
            serializable_namespace[key] = str(value)  # Convert to string for unsupported types
    
    # Write the serializable namespace to the file
    with open(filename, 'w') as json_file:
        json.dump(serializable_namespace, json_file, indent=4)
    
