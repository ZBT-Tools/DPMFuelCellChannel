import numpy as np
D_org = np.loadtxt('D_org.csv', delimiter=',')
D_ref = np.loadtxt('D_ref.csv', delimiter=',')

result =np.sum((D_org - D_ref) ** 2.0)
print(result)