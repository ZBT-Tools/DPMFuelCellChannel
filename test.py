#!/usr/bin/python
from export_namespace import export_namespace_to_json
import numpy as np

x = 3.14
y = {"pi": x}
arr = np.asarray([[1.5, 2.4], [-1.3, -2.0]])
sindata = np.sin(arr)
a = 11
export_namespace_to_json('data.json', locals())

