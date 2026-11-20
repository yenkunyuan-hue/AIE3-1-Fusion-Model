import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from collections import OrderedDict
import numpy as np
import joblib

data = pd.read_csv('/ceph/home/student.aau.dk/fy14pi/feature-fusion/data_weight.csv')
input = data[['ntu_avg', 'light_level']]
output = data['camera_weight']
exp_id = data['Exp_id']

kfold = GroupKFold(n_splits=5)
seed = 10086
loss = OrderedDict()
loss_real = OrderedDict()
model = RandomForestRegressor(n_estimators=300, 
                              min_samples_leaf=50,
                              random_state=seed)

for idx, (train_idx, test_idx) in enumerate (kfold.split(input, output, exp_id)):
    #split the same experiment into same set 
    model.fit(input.iloc[train_idx], output.iloc[train_idx])
    predict = model.predict(input.iloc[test_idx])
    loss[idx] = mean_absolute_error(predict, output.iloc[test_idx])
    # real rows only (synthetic_light == 0, light_level = 1.0)
    real = (data['synthetic_light'].iloc[test_idx] == 0).to_numpy()
    loss_real[idx] = mean_absolute_error(output.iloc[test_idx][real], predict[real])
print(loss)
print('mean MAE (all rows):', np.mean(list(loss.values())))
print(loss_real)
print('mean MAE (real rows):', np.mean(list(loss_real.values())))
model.fit(input, output)
joblib.dump(model, 'camera_weight_rf.joblib')