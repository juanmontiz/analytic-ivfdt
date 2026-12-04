"""Usage (from this folder): python3 run_reference_only.py

Run only the stationary-reference step of Covariance_Stability_Checks.ipynb (HCP):
executes the notebook's own setup/helper cells (1, 3, 4, 6), then the reference loop and
the save code of cell 7. T per task is taken from the existing per-subject CSV."""
import json
import matplotlib
matplotlib.use('Agg')
nb = json.load(open('Covariance_Stability_Checks.ipynb'))
g = {}
for i in (1, 3, 4, 6):
    exec(''.join(nb['cells'][i]['source']), g)
exec('''
T_of = pd.read_csv(OUT_DIR / 'covariance_stability_per_subject.csv').groupby('task')['T'].first()
ref_q05, ref_T = {}, {}
for task in TASKS:
    T = int(T_of[task])
    ref = np.array(Parallel(n_jobs=N_JOBS)(delayed(_ref_beta)(T, rep) for rep in range(N_REF)))
    ref_q05[task] = np.nanpercentile(ref, 5, axis=0)
    ref_T[task] = T
    print(f'[{task}] T={T}: stationary beta q05 = {np.round(ref_q05[task], 4)}', flush=True)
''', g)
# save code: identical to the end of cell 7
save = ''.join(nb['cells'][7]['source']).split('# stationary reference')[1]
exec('# stationary reference' + save, g)
