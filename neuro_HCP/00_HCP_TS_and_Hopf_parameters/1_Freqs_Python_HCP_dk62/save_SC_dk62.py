import scipy.io as sio
import numpy as np

mat = sio.loadmat('SC_dk62HARDIFULL.mat')
SC_dk62 = mat['SC_dk62HARDI']

sio.savemat('SC_dk62HARDI.mat', {'SC_dk62': SC_dk62})
np.save('SC_dk62HARDI.npy', SC_dk62)
np.savetxt('SC_dk62HARDI.csv', SC_dk62, delimiter=',')