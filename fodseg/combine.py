import numpy as np
import glob

subjects =['687163', '685058', '683256', '680957', '679568', '677968', '673455', '672756', '665254', '654754', '645551', '644044', '638049', '627549', '623844', '622236', '620434', '613538', '601127', '599671', '599469']

all_subjects = []

# Dice similarity function
def dice(pred, truen, k = 1.0):
    intersection = np.sum(pred[truen==k]) * 2.0
    dice = intersection / (np.sum(pred) + np.sum(truen))
    return dice

for subject in subjects:
    axial = np.empty((144,144,144))
    saggital = np.empty((144,144,144))
    coronal = np.empty((144,144,144))

    axial_true = np.empty((144,144,144))
    saggital_true = np.empty((144,144,144))
    coronal_true = np.empty((144,144,144))

    for i in range(0,144):
        axial[:,:,i] = np.load("output/"+subject+"_ms_xy_"+str(i)+".npy")[0,:,:]
        axial_true[:,:,i] = np.load('output/'+subject+"_ms_xy_"+str(i)+".npy_gt.npy") 

        saggital[i,:,:] = np.load("output/"+subject+"_ms_yz_"+str(i)+".npy")[0,:,:]
        saggital_true[i,:,:] = np.load('output/'+subject+"_ms_yz_"+str(i)+".npy_gt.npy")
    
        coronal[:,i,:] = np.load("output/"+subject+"_ms_xz_"+str(i)+".npy")[0,:,:]
        coronal_true[:,i,:] = np.load('output/'+subject+"_ms_xz_"+str(i)+".npy_gt.npy")

    add_all = axial + saggital + coronal
    pred = add_all / 3.0
    pred[pred >=0.5] = 1.0
    pred[pred < 0.5] = 0.0
    

    add_gt = axial_true + saggital_true + coronal_true
    gt = add_gt / 3.0
    gt[gt>=0.5] = 1.0
    gt[gt<0.5] = 0.0


    dice_subject = dice(gt,pred, k=1.0)
    all_subjects.append(dice_subject)    
    print(dice_subject)

print(np.mean(all_subjects))
    



