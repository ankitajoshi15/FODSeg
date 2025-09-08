"""
This script computes Dice, Volumetric Overlap, Volumetric Overreach,  Precision, Recall, Jaccard, Sensitivity and Specificity for segmentation results
It also includes some functions for post processing of segmentation results.

If using any part of this script, please cite TractSeg and FODSeg work (citation given in Readme file)
"""



import numpy as np
import glob
import nibabel as nib
import SimpleITK as sitk
import psutil
from scipy import ndimage
from scipy.ndimage import binary_dilation
from dipy.align.imaffine import AffineMap



subjects =['687163', '685058', '683256', '680957', '679568', '677968', '673455', '672756', '665254', '654754', '645551', '644044', '638049', '627549', '623844', '622236', '620434', '613538', '601127', '599671', '599469']

all_dice = []
all_overlap = []
all_overreach = []
all_precision = []
all_recall = []
all_jaccard = []
all_sensitivity = []
all_specificity = []


# Dice similarity function
def dice(pred, truen, k = 1.0):
    intersection = np.sum(pred[truen==k]) * 2.0
    dice = intersection / (np.sum(pred) + np.sum(truen))
    return dice


import numpy as np

def overlap(pred_mask, gt_mask):
    """
    Computes Volumetric Overlap Percentage (VOP)

    Parameters:
    pred_mask (numpy.ndarray): Binary predicted mask (3D)
    gt_mask (numpy.ndarray): Binary ground truth mask (3D)

    Returns:
    array: Volumetric Overlap Percentage (VOP) 
    """
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    gt_volume = gt_mask.sum()
    pred_volume = pred_mask.sum()

    # Volumetric Overlap Percentage (VOP)
    vop = (intersection / gt_volume) * 100 if gt_volume > 0 else 0
    return vop

def overreach(pred_mask, gt_mask):
    """
    Computes Volumetric Overreach (VO) 

    Parameters:
    pred_mask (numpy.ndarray): Binary predicted mask (3D)
    gt_mask (numpy.ndarray): Binary ground truth mask (3D)

    Returns:
    array: Volumetric Overreach Percentage (VO)
    """
    intersection = np.logical_and(pred_mask, gt_mask).sum()
    gt_volume = gt_mask.sum()
    pred_volume = pred_mask.sum()

    # Volumetric Overreach (VO)
    overreach = np.logical_and(pred_mask, np.logical_not(gt_mask)).sum()
    vo = (overreach / gt_volume) * 100 if gt_volume > 0 else 0

    return vo

def postprocess_segmentations(data, blob_thr=50, hole_closing=None):
    """
    Postprocessing of segmentations. Fill holes and remove small blobs.

    hole_closing is deactivated per default because it incorrectly fills up the gyri (e.g. in AF).
    """
    skip_hole_closing = ["CST_right", "CST_left", "MCP"]
    increased_hole_closing = []  # not needed anymore because already done in bundle-specific postprocessing

    data_new = []
    data_single = data

    #Fill holes
    if hole_closing is not None and bundle not in skip_hole_closing:
        size = hole_closing  # Working as expected (size 2-3 good value)
        if bundle in increased_hole_closing:
            size *= 2
        data_single = ndimage.binary_closing(data_single, structure=np.ones((size, size, size))).astype(data_single.dtype)

    # Remove small blobs
    if blob_thr is not None:
        data_single = remove_small_blobs(data_single, threshold=blob_thr, debug=False)

    return data_single

def remove_small_blobs(img, threshold=1, debug=True):
    """
    Find blobs/clusters of same label. Only keep blobs with more than threshold elements.
    This can be used for postprocessing.
    """
    # Also considers diagonal elements for determining if a element belongs to a blob
    # mask, number_of_blobs = ndimage.label(img, structure=np.ones((3, 3, 3)))
    mask, number_of_blobs = ndimage.label(img)
    if debug:
        print('Number of blobs before: ' + str(number_of_blobs))
    counts = np.bincount(mask.flatten())  # number of pixels in each blob

    #If only one blob (only background) abort because nothing to remove
    if len(counts) <= 1:
        return img

    # Find largest blob, to make sure we do not remove everything
    #   Largest blob is actually the second largest, because largest is the background
    second_largest_blob_value = np.sort(counts)[-2]
    second_largest_blob_idx = np.where(counts==second_largest_blob_value)[0][0]
    if debug:
        print(counts)

    remove = counts <= threshold
    remove_idx = np.nonzero(remove)[0]

    for idx in remove_idx:
        if idx != second_largest_blob_idx:  # make sure to keep at least one blob
            mask[mask == idx] = 0  # set blobs we remove to 0
    mask[mask > 0] = 1  # set everything else to 1

    if debug:
        mask_after, number_of_blobs_after = ndimage.label(mask)
        print('Number of blobs after: ' + str(number_of_blobs_after))

    return mask



filenames = ['af_left','af_right','atr_left','atr_right','ca','cc1','cc2','cc3','cc4','cc5','cc6','cc7','cg_left','cg_right','cst_left','cst_right','mlf_left','mlf_right','fpt_left','fpt_right','fx_left','fx_right','icp_left','icp_right','ifo_left','ifo_right','ilf_left','ilf_right','mcp','or_left','or_right','popt_left','popt_right','scp_left','scp_right','slf_1_left','slf_1_right','slf_2_left','slf_2_right','slf_3_left','slf_3_right','str_left','str_right','uf_left','uf_right','cc','t_pref_left','t_pref_right','t_prem_left','t_prem_right','t_prec_left','t_prec_right','t_postc_left','t_postc_right','t_par_left','t_par_right','t_occ_left','t_occ_right','st_fo_left','st_fo_right','st_pref_left','st_pref_right','st_prem_left','st_prem_right','st_prec_left','st_prec_right','st_postc_left','st_postc_right','st_par_left','st_par_right','st_occ_left','st_occ_right']



for subject in subjects:
    print("\nsubject:",subject)
    dice_subject_pertract = []
    vop_pertract = []
    vo_pertract = []
    precision_pertract = []
    recall_pertract = []
    jaccard_pertract = []
    sensitivity_pertract = []
    specificity_pertract = []



    axial = np.empty((144,144,144))
    saggital = np.empty((144,144,144))
    coronal = np.empty((144,144,144))

    axial_true = np.empty((144,144,144))
    saggital_true = np.empty((144,144,144))
    coronal_true = np.empty((144,144,144))

    
    for tract in range(0,len(filenames)):
        for i in range(0,144):
            axial[:,:,i] = np.load(filenames[tract]+"/output_ds/"+subject+"_ms_xy_"+str(i)+".npy")[0,:,:]
            axial_true[:,:,i] = np.load(filenames[tract]+'/output_ds/'+subject+"_ms_xy_"+str(i)+".npy_gt.npy")

            saggital[i,:,:] = np.load(filenames[tract]+"/output_ds/"+subject+"_ms_yz_"+str(i)+".npy")[0,:,:]
            saggital_true[i,:,:] = np.load(filenames[tract]+'/output_ds/'+subject+"_ms_yz_"+str(i)+".npy_gt.npy")

            coronal[:,i,:] = np.load(filenames[tract]+"/output_ds/"+subject+"_ms_xz_"+str(i)+".npy")[0,:,:]
            coronal_true[:,i,:] = np.load(filenames[tract]+'/output_ds/'+subject+"_ms_xz_"+str(i)+".npy_gt.npy")

        add_all = axial + saggital + coronal
        pred = add_all / 3.0

        pred_new = postprocess_segmentations(pred)

        add_gt = axial_true + saggital_true + coronal_true
        gt = add_gt / 3.0
        gt[gt>=0.5] = 1.0
        gt[gt<0.5] = 0.0

        pred[pred >=0.5] = 1.0
        pred[pred < 0.5] = 0.0

        dice_subjectn = dice(gt, pred_new, k=1.0)
        dice_subject = dice(gt, pred, k=1.0)

        if dice_subject > dice_subjectn:
            TP = np.logical_and(pred, gt).sum()
            FP = np.logical_and(pred, np.logical_not(gt)).sum()
            FN = np.logical_and(np.logical_not(pred), gt).sum()
            TN = np.logical_and(np.logical_not(pred), np.logical_not(gt)).sum()
            precision_pertract.append(TP / (TP + FP) if (TP + FP) > 0 else 0)
            recall_pertract.append(TP / (TP + FN) if (TP + FN) > 0 else 0)
            jaccard_pertract.append(TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0)
            sensitivity_pertract.append(TP / (TP + FN) if (TP + FN) else 0)
            specificity_pertract.append(TN / (TN + FP) if (TN + FP) else 0)

            dice_subject_pertract.append(dice_subject)
            vop_pertract.append(overlap(pred, gt))
            vo_pertract.append(overreach(pred, gt))

        else:
            TP = np.logical_and(pred_new, gt).sum()
            FP = np.logical_and(pred_new, np.logical_not(gt)).sum()
            FN = np.logical_and(np.logical_not(pred_new), gt).sum()
            TN = np.logical_and(np.logical_not(pred_new), np.logical_not(gt)).sum()
            precision_pertract.append(TP / (TP + FP) if (TP + FP) > 0 else 0)
            recall_pertract.append(TP / (TP + FN) if (TP + FN) > 0 else 0)
            jaccard_pertract.append(TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0)
            sensitivity_pertract.append(TP / (TP + FN) if (TP + FN) else 0)
            specificity_pertract.append(TN / (TN + FP) if (TN + FP) else 0)

            dice_subject_pertract.append(dice_subjectn)
            vop_pertract.append(overlap(pred_new, gt))
            vo_pertract.append(overreach(pred_new, gt))

    
    all_dice.append(dice_subject_pertract)
    all_overlap.append(vop_pertract)
    all_overreach.append(vo_pertract)
    all_precision.append(precision_pertract)
    all_recall.append(recall_pertract)
    all_jaccard.append(jaccard_pertract)
    all_sensitivity.append(sensitivity_pertract)
    all_specificity.append(specificity_pertract)



np.save("all_dice_ds",all_dice)
np.save("all_overlap_ds", all_overlap)
np.save("all_overreach_ds",all_overreach)
np.save("all_precision_ds", all_precision)
np.save("all_recall_ds", all_recall)
np.save("all_jaccard_ds", all_jaccard)
np.save("all_sensitivity_ds", all_sensitivity)
np.save("all_specificity_ds", all_specificity)



print("ALLL DICE:*******************************")
print(np.mean(all_dice))
print("ALL OVERLAP:*****************************")
print(np.mean(all_overlap))
print("ALL OVERREACH:***************************")
print(np.mean(all_overreach))
print("ALLL PRECISION:*******************************")
print(np.mean(all_precision))
print("ALL RECALL:*****************************")
print(np.mean(all_recall))
print("ALL JACCARD:*****************************")
print(np.mean(all_jaccard))
print("ALL SENSITIVITY***************************")
print(np.mean(all_sensitivity))
print("ALL SPECIFICITY***************************")
print(np.mean(all_specificity))





