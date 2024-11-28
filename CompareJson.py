#!/usr/bin/python3
import logging
import argparse
import json
import numpy as np

def setup_logger(name: str, log_file: str, level=logging.INFO) -> logging.Logger:
    """
    Sets up a logger with file and console handlers.
    
    Parameters:
        name (str): Name of the logger.
        log_file (str): File path for the log file.
        level (int): Logging level (e.g., logging.INFO, logging.DEBUG).
    
    Returns:
        logging.Logger: Configured logger.
    """
    # Create a custom logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Create file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # Define formatter using `{` style
    formatter = logging.Formatter(
        "{asctime} - {name} - {levelname} - {message}",
        style='{',  # Specify the format style
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Attach the formatter to handlers
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

class JsonCompare():

    def __init__(self, python_file_path, matlab_file_path, logger):
        self.python_file_path = python_file_path
        self.matlab_file_path = matlab_file_path
        self.logger = logger
        self.atol = 1e-12       # absolute tolerance for the comparision of arrays
        self.rtol = 1e-7        # relative tolerance for the comparisoin of arrays

        self.logger.info(f"Start to read the python file {self.python_file_path}")
        self.read_python_file()
        self.logger.info(f"Start to read the matlab file {self.matlab_file_path}")
        self.read_matlab_file()
        self.logger.info("Files successfully read")
        self.prepare_python_file()
        self.prepare_matlab_file()

    def read_python_file(self):

        with open(self.python_file_path) as py_file:
            self.json_python = json.load(py_file)

    def read_matlab_file(self):
        with open(self.matlab_file_path) as matlab_file:
            self.json_matlab = json.load(matlab_file)

    def prepare_python_file(self):
        # set to store the keys for deletion
        keys_to_delete = set()
        for key, val in self.json_python.items():
            # clean special variables
            if key.startswith("__"):
                keys_to_delete.add(key)
            if isinstance(val, str):
                if "<function" or "<module" in val:
                    keys_to_delete.add(key)
        # delete key
        for key in keys_to_delete:
            self.json_python.pop(key, None)

        # load numpy arrays
        numpy_arrays = dict()
        for key, val in self.json_python.items():
            if isinstance(val, dict):
                if "np_array" in val:
                    arr = np.array(val["data"])
                    numpy_arrays[key] = arr
        # delete the unused key val pairs          
        for key in numpy_arrays.keys():
            self.json_python.pop(key, None)

        # merge numpy arrays
        self.json_python = self.json_python | numpy_arrays


    def prepare_matlab_file(self):
        # dictionary to store the arrays
        numpy_arrays = dict()

        # convert the list of lists as numpy arrays
        # not checking the data type
        for key, val in self.json_matlab.items():
            if isinstance(val, list):
                try: 
                    arr = np.asarray(val)
                    numpy_arrays[key] = arr
                except Exception as e:
                    self.logger.warning(f"Exception occured while converting matlab's array to numpy arrays: {e}")
        
        # delete the dictionaries from the matlab arrays
        # and merge it with the converted arrays
        for key in numpy_arrays.keys():
            self.json_matlab.pop(key, None)

        self.json_matlab = self.json_matlab | numpy_arrays

    def compare_files(self):
        self._check_keys()
        self._check_values()
    
    def _check_values(self):
        for key in set(self.json_matlab.keys()) & set(self.json_python.keys()):
            if type(self.json_matlab[key]) == type(self.json_python[key]):
                if isinstance(self.json_matlab[key], np.ndarray) and isinstance(self.json_python[key], np.ndarray):
                    # check the shape of the array
                    shape_python = self.json_python[key].shape
                    shape_matlab = self.json_matlab[key].shape

                    if shape_matlab != shape_python:
                        self.logger.warning(f"Different shapes of arrays detected for variable {key}.\n Shape Python: {shape_python}\n Shape Matlab: {shape_matlab}")
                    
                    if not np.allclose(self.json_matlab[key], self.json_python[key], 
                    atol= self.atol, rtol=self.rtol, equal_nan=True):
                        self.logger.warning(f"Different values in the Arrays {key}")
                else:
                    if self.json_matlab[key] != self.json_python[key]:
                        self.logger.warning(f"Different values for the variable {key}\n Value for Python variable {self.json_python[key]}\n Value for Matlab variable {self.json_matlab[key]}")
            else:
                self.logger.warning(f"Different types for the variables {key}")
                # Type comparision is different, since Python evaluates 1 == True as True

    def _check_keys(self):
        # Check if the keys are different from each other
        # First: Check if keys exsits in json_matlab which are not in json_python
        keys_matlab = set(self.json_matlab)
        keys_python = set(self.json_python)

        keys_matlab_not_python = keys_matlab - keys_python
        if keys_matlab_not_python:
            self.logger.warning(f"There are variables in the matlab environment which are not in the Python name space! {keys_matlab_not_python}")

        keys_python_not_matlab = keys_python - keys_matlab
        if keys_python_not_matlab:
            self.logger.warning(f"There are variables in the Python namespace which are not in the Matlab Workspace! {keys_python_not_matlab}")

        if keys_matlab <= keys_python and keys_python <= keys_matlab:
            self.logger.info("All variables found in the other workspace / namespace!")


def main():
    # parser = argparse.ArgumentParser(description="Compares the JSON files")
    
    # # #add arguemtns for the two file paths
    # parser.add_argument("python_file", type=str, help="Path to the JSON File from the Python namespace")
    # parser.add_argument("matlab_file", type=str, help="Path to the JSON File from the Matlab Workspace")

    # args = parser.parse_args()

    logger = setup_logger("test_logger", "test.log")
    # compare = JsonCompare(args.python_file, args.matlab_file, logger)
    compare = JsonCompare("./data.json", "./matlabtest.json", logger=logger)
    compare.compare_files()

    # print(f"python File Path {args.python_file}")
    # print(f"Matlab file path {args.matlab_file}")

if __name__== "__main__":
    main()