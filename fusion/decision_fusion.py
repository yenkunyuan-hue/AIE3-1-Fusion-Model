import joblib
pack = joblib.load('/ceph/home/student.aau.dk/fy14pi/feature-fusion/camera_weight_rf.joblib')
model = pack['model']
#input - {ntu（1.04 – 58.3）, light_level(0-1)}


