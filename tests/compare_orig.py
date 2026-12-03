import sys, numpy as np, pandas as pd, time
sys.path.insert(0, '.')
from rmctools.rmc6f import read_rmc6f
from rmctools import wc, clapp
cfg = read_rmc6f('/tmp/orig/cfg.rmc6f')
t=time.time(); r = wc.calculate(cfg, 5, 'fcc'); print('wc time', round(time.time()-t,2), 'shell sizes', r.shell_sizes)
labels, a_orig = wc.read_wc_dat('/tmp/orig/cfg_WC.dat')
print('max |alpha diff| vs original WC_calc:', np.abs(a_orig - r.alpha).max())
# histograms: compare shell 1 table
t=time.time(); c = clapp.calculate(cfg); print('clapp time', round(time.time()-t,2), 'skipped', c.n_skipped)
# original EF table: whitespace columns, header row starts with 'CC'
lines = open('/tmp/orig/cfg_EF.clapp').read().splitlines()
h = next(i for i,l in enumerate(lines) if l.startswith('CC'))
o = pd.read_csv('/tmp/orig/cfg_EF.clapp', sep=r'\s+', skiprows=h)
o = o.set_index('CC')
m = c.ef[1]
print('counts equal:', (o['2_1n_A'].values==m['n_A'].values).all(), (o['2_1n_B'].values==m['n_B'].values).all())
print('max EF diff:', max(np.abs(o['2_1EF_A'].values-m['EF_A'].values).max(), np.abs(o['2_1EF_B'].values-m['EF_B'].values).max(), np.abs(o['2_1EF_Tot'].values-m['EF_Tot'].values).max()))
po = pd.read_csv('/tmp/orig/cfg.clapp', sep=r'\s+', skiprows=next(i for i,l in enumerate(open('/tmp/orig/cfg.clapp').read().splitlines()) if l.startswith('X ')))
print('per-atom CC equal:', (po['2_1C'].values == c.per_atom['2_1C'].values).all(), ' full config equal:', (po['2C'].values==c.per_atom['2C'].values).all())
