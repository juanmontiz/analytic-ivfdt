import scipy.io as sio                                                                 
import numpy as np                                                                     

### Subject to extract (1-based)###
sub_numbers = [1]
TASKS = ['GAMBLING', 'REST1']
###################################

for TASK in TASKS:
    for sub_number in sub_numbers:
        inpath  = f'TS_prepro_{TASK}_dk62.mat'
        outpath = f'TS_prepro_{TASK}_sub_{sub_number:03}_dk62.mat'

        mat = sio.loadmat(inpath)
        sub_idx    = sub_number - 1  # 0-based

        ts_sub     = mat['ts_task_prepro'][sub_idx, :, :]  # shape (62, 1200)
        subject_id = mat['subject_ids'][0, sub_idx]

        sio.savemat(outpath, {
            'ts_task_prepro': ts_sub,
            'subject_index':  np.array([[sub_number]]),
            'subject_id':     np.array([[subject_id]]),
            'prepro_readme':  mat['prepro_readme'],
        })

        npy_path = outpath.replace('.mat', '.npy')
        np.save(npy_path, ts_sub)

        csv_path = outpath.replace('.mat', '.csv')
        np.savetxt(csv_path, ts_sub, delimiter=',')