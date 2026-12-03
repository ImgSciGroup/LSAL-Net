# 这是一个示例 Python 脚本。
import random
import numpy as np
import networkx as nx
import time
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.utils
import torch.nn as nn


def construct_sample(img1, img2, windowsize=5):
    _, height, width = img1.shape
    # padding
    pad = nn.ReplicationPad2d(int(windowsize // 2))
    pad_img1 = pad(img1.unsqueeze(0)).squeeze(0)
    pad_img2 = pad(img2.unsqueeze(0)).squeeze(0)

    # 坐标
    coordinates = torch.zeros((height * width, 4), dtype=torch.long)
    t = 0
    for h in range(height):
        for w in range(width):
            coordinates[t, :] = torch.tensor([h, h + windowsize, w, w + windowsize])
            t += 1
    # print("coordinates")
    # print(coordinates,coordinates.shape)
    return pad_img1, pad_img2, coordinates


def get_train_test_set(img1, img2, gt, w_s1, w_s2, alpha, patch_size=9):
    # current_dataset = cfg['current_dataset']
    # img1 = torch.from_numpy(img1)
    # img2 = torch.from_numpy(img2)
    gt = torch.from_numpy(gt)

    img_gt = gt
    aug_img1 = np.zeros((img1.shape[0], img_gt.shape[0], img_gt.shape[1]))
    aug_img2 = np.zeros((img1.shape[0], img_gt.shape[0], img_gt.shape[1]))

    img1_pad, img2_pad, patch_coordinates = construct_sample(img1, img2, patch_size)
    rank = round(alpha * img1.shape[0])

    for i in range(img_gt.shape[0]):
        # print(i)
        for j in range(img_gt.shape[1]):
            index_1 = w_s1[i, j].argsort()[-rank:]
            aug_img1[index_1, i, j] = img1[index_1, i, j]
            index_2 = w_s2[i, j].argsort()[-rank:]
            aug_img1[index_2, i, j] = img1[index_2, i, j]
            aug_img2[index_1, i, j] = img2[index_1, i, j]
            aug_img2[index_2, i, j] = img2[index_2, i, j]

    # aug_img1 = img1*(w_s1.permute(2, 0, 1))
    # aug_img2=  img2*(w_s2.permute(2, 0, 1))
    # postive_img1 = np.zeros((alpha,img_gt.shape[0],img_gt.shape[1]))
    # postive_img2 = np.zeros(( alpha,img_gt.shape[0], img_gt.shape[1]))
    # nagetive_img1 = np.zeros((alpha,img_gt.shape[0], img_gt.shape[1]))
    # nagetive_img2 = np.zeros((alpha,img_gt.shape[0], img_gt.shape[1]))
    # for i in range(img_gt.shape[0]):
    #     # print(i)
    #     for j in range(img_gt.shape[1]):
    #         postive_img1[:,i,j] = img1[(w_s1[i, j]+w_s2[i,j]).argsort()[-alpha:],i, j]
    #         postive_img2[:,i,j] = img2[(w_s1[i, j] + w_s2[i, j]).argsort()[-alpha:],i, j]
    #         nagetive_img1[:,i,j] = img1[(w_s1[i, j]+w_s2[i,j]).argsort()[0:alpha],i, j]
    #         nagetive_img2[:,i,j] = img2[(w_s1[i, j] + w_s2[i, j]).argsort()[0:alpha],i, j]
    # postive_img1 = torch.tensor(postive_img1)
    # postive_img2 = torch.tensor(postive_img2)
    # nagetive_img1 = torch.tensor(nagetive_img1)
    # nagetive_img2 = torch.tensor(nagetive_img2)
    aug_img1 = torch.tensor(aug_img1.astype('float32'))
    aug_img2 = torch.tensor(aug_img2.astype('float32'))

    pos_img1_pad, pos_img2_pad, patch_coordinates = construct_sample(aug_img1, aug_img2, patch_size)
    #    nag_img1_pad, nag_img2_pad, patch_coordinates = construct_sample(nagetive_img1, nagetive_img2, patch_size)
    #     data_sample =select_sample(img_gt,[0.03, 0.1])
    data_sample = select_sample(img_gt, [0.01, 0.1])
    data_sample['img1_pad'] = img1_pad
    data_sample['img2_pad'] = img2_pad
    data_sample['pos_img_pad1'] = pos_img1_pad
    data_sample['pos_img_pad2'] = pos_img2_pad
    data_sample['patch_coordinates'] = patch_coordinates
    data_sample['img_gt'] = img_gt  #
    data_sample['ori_gt'] = gt
    return data_sample


def select_sample(gt, ntr):  # input tensor data with NxCxHxW, tensor gt with HxW
    gt_vector = gt.reshape(-1, 1).squeeze(1)
    label = torch.unique(gt)

    first_time = True

    for each in range(len(label)):  # bay+1
        indices_vector = torch.where(gt_vector == label[each])
        indices = torch.where(gt == label[each])

        indices_vector = indices_vector[0]
        indices_row = indices[0]
        indices_column = indices[1]

        class_num = torch.tensor(len(indices_vector))
        ntr_trl = ntr[0]
        ntr_tru = ntr[1]

        # get select_num
        if ntr_trl < 1:
            select_num_trl = int(ntr_trl * class_num)
        else:
            select_num_trl = int(ntr_trl)

        if ntr_tru < 1:
            select_num_tru = int(ntr_tru * class_num)
        else:
            select_num_tru = int(ntr_tru)

        select_num_trl = torch.tensor(select_num_trl)  # River 不变0->20377, 变化1->1939
        select_num_tru = torch.tensor(select_num_tru)

        # disorganize
        rand_indices0 = torch.randperm(class_num)
        rand_indices = indices_vector[rand_indices0]

        # Divide train and test
        trl_ind0 = rand_indices0[0:select_num_trl]  # trl train label 训练集，有标记样本
        tru_ind0 = rand_indices0[select_num_trl:select_num_trl + select_num_tru]  # tru train unlabel 训练集，无标记样本
        te_ind0 = rand_indices0[select_num_trl + select_num_tru:]  # test 测试集
        trl_ind = rand_indices[0:select_num_trl]
        tru_ind = rand_indices[select_num_trl:select_num_trl + select_num_tru]
        te_ind = rand_indices[select_num_trl + select_num_tru:]

        # index+Sample center coordinate
        # train label
        select_trl_ind = torch.cat([trl_ind.unsqueeze(1),
                                    indices_row[trl_ind0].unsqueeze(1),
                                    indices_column[trl_ind0].unsqueeze(1)],
                                   dim=1
                                   )  # torch.Size([x, 3])
        # train unlabel
        select_tru_ind = torch.cat([tru_ind.unsqueeze(1),
                                    indices_row[tru_ind0].unsqueeze(1),
                                    indices_column[tru_ind0].unsqueeze(1)],
                                   dim=1
                                   )
        # test
        select_te_ind = torch.cat([te_ind.unsqueeze(1),
                                   indices_row[te_ind0].unsqueeze(1),
                                   indices_column[te_ind0].unsqueeze(1)],
                                  dim=1
                                  )

        if first_time:
            first_time = False

            trainl_sample_center = select_trl_ind
            trainl_sample_num = select_num_trl.unsqueeze(0)

            trainu_sample_center = select_tru_ind
            trainu_sample_num = select_num_tru.unsqueeze(0)

            test_sample_center = select_te_ind
            test_sample_num = (class_num - select_num_trl - select_num_tru).unsqueeze(0)

        else:
            trainl_sample_center = torch.cat([trainl_sample_center, select_trl_ind], dim=0)
            trainl_sample_num = torch.cat([trainl_sample_num, select_num_trl.unsqueeze(0)])

            trainu_sample_center = torch.cat([trainu_sample_center, select_tru_ind], dim=0)
            trainu_sample_num = torch.cat([trainu_sample_num, select_num_tru.unsqueeze(0)])

            test_sample_center = torch.cat([test_sample_center, select_te_ind], dim=0)
            test_sample_num = torch.cat(
                [test_sample_num, (class_num - select_num_trl - select_num_tru).unsqueeze(0)])

        rand_trl_ind = torch.randperm(trainl_sample_num.sum())
        trainl_sample_center = trainl_sample_center[rand_trl_ind,]
        rand_tru_ind = torch.randperm(trainu_sample_num.sum())
        trainu_sample_center = trainu_sample_center[rand_tru_ind,]
        rand_te_ind = torch.randperm(test_sample_num.sum())
        test_sample_center = test_sample_center[rand_te_ind,]

    data_sample = {'trainl_sample_center': trainl_sample_center, 'trainl_sample_num': trainl_sample_num,
                   'trainu_sample_center': trainu_sample_center, 'traitest_sample_numnu_sample_num': trainu_sample_num,
                   'test_sample_center': test_sample_center, '': test_sample_num,
                   }
    return data_sample
