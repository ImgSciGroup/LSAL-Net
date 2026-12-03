import cv2
import scipy.io as sio
import torch
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt


def std_norm(image):  # input tensor image size with CxHxW
    image = image.permute(1, 2, 0).numpy()
    trans = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(torch.tensor(image).mean(dim=[0, 1]), torch.tensor(image).std(dim=[0, 1]))
    ])  # (x - mean(x))/std(x) normalize to mean: 0, std: 1

    return trans(image)


path = 'D:\RS_dataset'


def get_dataset(dataset):
    data_T1 = []
    data_T2 = []
    gt = []
    val_ratio = 0
    class_count = 0
    learning_rate = 0
    max_epoch = 0
    trainloss_result = []
    dataset_name = ''

    if dataset == 1:
        dataset_name = 'China'
        data_1 = sio.loadmat(path + '/wet/farm06.mat')['imgh'].astype('float32')
        data_2 = sio.loadmat(path + '/wet/farm07.mat')['imghl'].astype('float32')
        data_T1 = std_norm(torch.from_numpy(data_1).permute(2, 0, 1))
        data_T2 = std_norm(torch.from_numpy(data_2).permute(2, 0, 1))

        gt = sio.loadmat(path + '/wet/label.mat')['label']
        class_count = 2
        val_ratio = 0.01
        learning_rate = 2e-4
        max_epoch = 600
        trainloss_result = np.zeros([max_epoch + 1, 1])
        pass

    if dataset == 2:
        dataset_name = 'USA'
        dataset_name = 'USA'
        # data_T1 = sio.loadmat(r'D:\RS_dataset\The River Data Set\river_before.mat')['river_before'].astype('float32')
        # data_T2 = sio.loadmat(r'D:\RS_dataset\The River Data Set\river_after.mat')['river_after'].astype('float32')
        # gt = sio.loadmat(r'D:\RS_dataset\The River Data Set\groundtruth.mat')['lakelabel_v1']

        data_T1 = sio.loadmat(r'D:\RS_dataset\USA\Sa1.mat')['T1'].astype('float32')
        data_T2 = sio.loadmat(r'D:\RS_dataset\USA\Sa2.mat')['T2'].astype('float32')

        data_T1 = std_norm(torch.from_numpy(data_T1).permute(2, 0, 1))
        data_T2 = std_norm(torch.from_numpy(data_T2).permute(2, 0, 1))
        gt = sio.loadmat(r'D:\RS_dataset\USA\SaGT.mat')['GT']
        gt = 2 - gt
        class_count = 2

        val_ratio = 0.01
        learning_rate = 2e-4
        max_epoch = 600
        trainloss_result = np.zeros([max_epoch + 1, 1])
        pass
    if dataset == 3:
        dataset_name = 'USA'
        dataset_name = 'River'
        data_T1 = sio.loadmat(r'D:\RS_dataset\The River Data Set\river_before.mat')['river_before'].astype('float32')
        data_T2 = sio.loadmat(r'D:\RS_dataset\The River Data Set\river_after.mat')['river_after'].astype('float32')
        gt = sio.loadmat(r'D:\RS_dataset\The River Data Set\groundtruth.mat')['lakelabel_v1']
        gt[gt == 255] = 1
        # data_T1 = sio.loadmat(r'D:\RS_dataset\USA\Sa1.mat')['T1'].astype('float32')
        # data_T2 = sio.loadmat(r'D:\RS_dataset\USA\Sa2.mat')['T2'].astype('float32')

        data_T1 = std_norm(torch.from_numpy(data_T1).permute(2, 0, 1))
        data_T2 = std_norm(torch.from_numpy(data_T2).permute(2, 0, 1))
        # gt = sio.loadmat(r'D:\RS_dataset\USA\SaGT.mat')['GT']
        class_count = 2

        val_ratio = 0.01
        learning_rate = 2e-4
        max_epoch = 500
        trainloss_result = np.zeros([max_epoch + 1, 1])
        pass
    if dataset == 4:
        dataset_name = 'USA'
        data_1 = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\Hermiston\hermiston2004.mat')[
            'HypeRvieW'].astype('float32')
        data_1 = np.concatenate((data_1[:, :, 7:57], data_1[:, :, 76:224]), axis=2)
        data_2 = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\Hermiston\hermiston2007.mat')[
            'HypeRvieW'].astype('float32')
        data_2 = np.concatenate((data_2[:, :, 7:57], data_2[:, :, 76:224]), axis=2)
        gt = cv2.imread('D:/text_all/GroundTrueth/Hermiston_GT.bmp', 0)
        gt[gt > 0] = 1
        data_T1 = std_norm(torch.from_numpy(data_1).permute(2, 0, 1))
        data_T2 = std_norm(torch.from_numpy(data_2).permute(2, 0, 1))

        # gt = sio.loadmat(path + '/wet/label.mat')['label']
        class_count = 2
        val_ratio = 0.01
        learning_rate = 2e-4
        max_epoch = 600
        trainloss_result = np.zeros([max_epoch + 1, 1])
    if dataset == 5:
        dataset_name = 'USA'
        data_1 = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\bayArea\mat\Bay_Area_2013.mat')[
            'HypeRvieW'].astype('float32')
        # data_1 = np.concatenate((data_1[:, :, 7:57], data_1[:, :, 76:224]), axis=2)
        data_2 = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\bayArea\mat\Bay_Area_2015.mat')[
            'HypeRvieW'].astype('float32')
        # data_2 = np.concatenate((data_2[:, :, 7:57], data_2[:, :, 76:224]), axis=2)
        gt = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\bayArea\mat\bayArea_gtChangesolf')['HypeRvieW']
        gt[gt == 0] = 3
        gt = gt - 1
        data_T1 = std_norm(torch.from_numpy(data_1).permute(2, 0, 1))
        data_T2 = std_norm(torch.from_numpy(data_2).permute(2, 0, 1))

        # gt = sio.loadmat(path + '/wet/label.mat')['label']
        class_count = 2
        val_ratio = 0.01
        learning_rate = 2e-4
        max_epoch = 600
        trainloss_result = np.zeros([max_epoch + 1, 1])

        pass
    if dataset == 6:
        dataset_name = 'USA'
        data_1 = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\santaBarbara\mat\barbara_2013.mat')[
            'HypeRvieW'].astype('float32')
        # data_1 = np.concatenate((data_1[:, :, 7:57], data_1[:, :, 76:224]), axis=2)
        data_2 = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\santaBarbara\mat\barbara_2014.mat')[
            'HypeRvieW'].astype('float32')
        # data_2 = np.concatenate((data_2[:, :, 7:57], data_2[:, :, 76:224]), axis=2)
        gt = sio.loadmat(r'D:\RS_dataset\ChangeDetectionDataset-master\santaBarbara\mat\barbara_gtChanges')['HypeRvieW']
        gt[gt == 0] = 3
        gt = gt - 1
        data_T1 = std_norm(torch.from_numpy(data_1).permute(2, 0, 1))
        data_T2 = std_norm(torch.from_numpy(data_2).permute(2, 0, 1))

        # gt = sio.loadmat(path + '/wet/label.mat')['label']
        class_count = 2
        val_ratio = 0.01
        learning_rate = 2e-4
        max_epoch = 600
        trainloss_result = np.zeros([max_epoch + 1, 1])

        pass
    return [data_T1, data_T2, gt, val_ratio, class_count,
            learning_rate, max_epoch, dataset_name, trainloss_result]
