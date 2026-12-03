# 这是一个示例 Python 脚本。
import random
import numpy as np
import networkx as nx
import time
import matplotlib.pyplot as plt
import scipy.io
import torch
import torch.nn.functional as F
import torch.utils
import scipy.io as sio
import datetime
import h5py
import torch.optim as optim
import os
from data_process import get_dataset
import GModel
import utils
import configs as cfg
import cv2
import dataset
from sklearn import preprocessing
from skimage.segmentation import slic, mark_boundaries, felzenszwalb, quickshift, random_walker
from sklearn.decomposition import PCA
import math
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.cluster import KMeans
from scipy.sparse import coo_matrix

import contract_learning
from performance_metrics import (
    ComplexityRecorder,
    start_clock,
    end_clock,
    profile_prediction_dataset
)
from flops_all_metrics import produce_four_metrics

dataset_src = 2
dataset_tar = 1
n_segments_init_src = 2000
n_segments_init_tar = 2000
h_img = 0
w_img = 0
c_img = 0


def SegmentsLabelProcess(labels):
    '''
    对labels做后处理，防止出现label不连续现象
    '''
    labels = np.array(labels, np.int64)
    H, W = labels.shape
    ls = list(set(np.reshape(labels, [-1]).tolist()))

    dic = {}
    for i in range(len(ls)):
        dic[ls[i]] = i

    new_labels = labels
    for i in range(H):
        for j in range(W):
            new_labels[i, j] = dic[new_labels[i, j]]
    return new_labels


class SLIC(object):
    def __init__(self, HSI, n_segments=1000, compactness=20, max_iter=20, sigma=0, min_size_factor=0.3,
                 max_size_factor=2):
        self.n_segments = n_segments
        self.compactness = compactness
        self.max_iter = max_iter
        self.min_size_factor = min_size_factor
        self.max_size_factor = max_size_factor
        self.sigma = sigma
        # 数据standardization标准化,即提前全局BN
        height, width, bands = HSI.shape  # 原始高光谱数据的三个维度
        data = np.reshape(HSI, [height * width, bands])
        minMax = preprocessing.StandardScaler()
        data = minMax.fit_transform(data)
        self.data = np.reshape(data, [height, width, bands])

    def get_Q_and_S_and_Segments(self):
        # 执行 SLIC 并得到Q(nxm),S(m*b)
        img = self.data
        (h, w, d) = img.shape
        # 计算超像素S以及相关系数矩阵Q

        # segments = slic(img, n_segments=self.n_segments, compactness=self.compactness, max_iter=self.max_iter,
        #                 convert2lab=False, sigma=self.sigma, enforce_connectivity=True,
        #                 min_size_factor=self.min_size_factor, max_size_factor=self.max_size_factor,
        #                 slic_zero=False, start_label=1)

        segments = slic(img, n_segments=self.n_segments, compactness=self.compactness,
                        convert2lab=False, sigma=self.sigma, enforce_connectivity=True,
                        min_size_factor=self.min_size_factor, max_size_factor=self.max_size_factor,
                        slic_zero=False, start_label=1)

        # segments = felzenszwalb(img, scale=1,sigma=0.5,min_size=25)

        # segments = quickshift(img,ratio=1,kernel_size=5,max_dist=4,sigma=0.8, convert2lab=False)

        # segments=LSC_superpixel(img,self.n_segments)

        # segments=SEEDS_superpixel(img,self.n_segments)

        # 判断超像素label是否连续,否则予以校正
        if segments.max() + 1 != len(list(set(np.reshape(segments, [-1]).tolist()))):
            segments = SegmentsLabelProcess(segments)
        self.segments = segments
        superpixel_count = segments.max() + 1
        self.superpixel_count = superpixel_count
        print("superpixel_count", superpixel_count)

        # ######################################显示超像素图片
        out = mark_boundaries(img[:, :, [0, 1, 2]], segments)
        # out = (img[:, :, [0, 1, 2]]-np.min(img[:, :, [0, 1, 2]]))/(np.max(img[:, :, [0, 1, 2]])-np.min(img[:, :, [0, 1, 2]]))

        # plt.figure()
        # plt.imshow(out)     # 读取out，但不显示
        # plt.show()      # 显示

        segments = np.reshape(segments, [-1])
        S = np.zeros([superpixel_count, d], dtype=np.float32)
        Q = np.zeros([w * h, superpixel_count], dtype=np.float32)
        x = np.reshape(img, [-1, d])

        for i in range(superpixel_count):
            idx = np.where(segments == i)[0]
            count = len(idx)
            pixels = x[idx]
            superpixel = np.sum(pixels, 0) / count
            S[i] = superpixel
            Q[idx, i] = 1

        self.S = S
        self.Q = Q

        return Q, S, self.segments

    def get_A(self, sigma: float):
        '''
         根据 segments 判定邻接矩阵
        :return:
        '''
        A = np.zeros([self.superpixel_count, self.superpixel_count], dtype=np.float32)
        (h, w) = self.segments.shape
        for i in range(h - 2):
            for j in range(w - 2):
                sub = self.segments[i:i + 2, j:j + 2]
                sub_max = np.max(sub).astype(np.int32)
                sub_min = np.min(sub).astype(np.int32)
                # if len(sub_set)>1:
                if sub_max != sub_min:
                    idx1 = sub_max
                    idx2 = sub_min
                    if A[idx1, idx2] != 0:
                        continue

                    pix1 = self.S[idx1]
                    pix2 = self.S[idx2]
                    diss = np.exp(-np.sum(np.square(pix1 - pix2)) / sigma ** 2)
                    A[idx1, idx2] = A[idx2, idx1] = diss

        return A


class data_SLIC(object):
    def __init__(self, data, n_component):
        self.data = data
        self.curr_data = data
        self.n_component = n_component
        self.height, self.width, self.bands = data.shape
        self.x_flatt = np.reshape(data, [self.width * self.height, self.bands])

    def SLIC_Process(self, img, n_segments):
        n_segments_init = n_segments
        print("n_segments_init", n_segments_init)
        myslic = SLIC(img, n_segments=n_segments_init, compactness=5, sigma=1, min_size_factor=0.1, max_size_factor=2)
        Q, S, Segments = myslic.get_Q_and_S_and_Segments()
        A = myslic.get_A(sigma=10)
        return Q, S, A, Segments

    def simple_superpixel(self, n_segments):
        Q, S, A, Seg = self.SLIC_Process(self.data, n_segments=n_segments)
        return Q, S, A, Seg


def print_hi(name):
    # 在下面的代码行中使用断点来调试脚本。
    print(f'Hi, {name}')  # 按 Ctrl+F8 切换断点。


# 按间距中的绿色按钮以运行脚本。

def sparse2tensor(matrix):
    sparse_mx = matrix.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape).to(device)


def get_all_feature(trl_data, tru_data, test_data, model, device, Q_src):
    index = []
    f1 = []
    f2 = []
    f3 = []
    map = []
    # for batch_idx, batch_sample in enumerate(trl_data):
    #     img1, img2, gt, indices = batch_sample
    #     img1 = img1.to(device)
    #     img2 = img2.to(device)
    #     with torch.no_grad():
    #         prediction, _, _, _, tf1, tf2, tf3 = model(abs(img1 - img2),abs(img1 - img2))
    #         index.append([indices])
    #         f1.append(tf1.cpu())
    #         f2.append(tf2.cpu())
    #         f3.append(tf3.cpu())
    #         map.append(torch.cat([indices, prediction[:,0].reshape(-1,1)],dim=1))
    # for batch_idx, batch_sample in enumerate(tru_data):
    #     img1, img2, gt, indices = batch_sample
    #     img1 = img1.to(device)
    #     img2 = img2.to(device)
    #     with torch.no_grad():
    #         prediction, _, _, _, tf1, tf2, tf3 = model_conv(abs(img1 - img2),abs(img1 - img2))
    #         index.append([indices])
    #         f1.append(tf1.cpu())
    #         f2.append(tf2.cpu())
    #         f3.append(tf3.cpu())
    #         map.append(torch.cat([indices, prediction[:,0].reshape(-1,1)],dim=1))
    # for batch_idx, batch_sample in enumerate(test_data):
    #     img1, img2, gt, indices = batch_sample
    #     img1 = img1.to(device)
    #     img2 = img2.to(device)
    #     with torch.no_grad():
    #         prediction, _, _, _, tf1, tf2, tf3 = model_conv(abs(img1 - img2),abs(img1 - img2))
    #         index.append([indices])
    #         f1.append(tf1.cpu())
    #         f2.append(tf2.cpu())
    #         f3.append(tf3.cpu())
    #         map.append(torch.cat([indices, prediction[:,0].reshape(-1,1)],dim=1))
    # feature1 = np.zeros((450, 140, 155))
    # feature2 = np.zeros((450, 140, 155))
    # feature3 = np.zeros((450, 140, 155))
    #
    predict_img = torch.zeros((h_img, w_img))
    # map=torch.cat(map,dim=0)
    # num = map.shape[0]  # 111583
    # for i in range(num):
    #     x = int(map[i][1])
    #     y = int(map[i][2])
    #     l = map[i][3]
    #     predict_img[x][y] = l
    #
    #
    # for i in range(len(index)):
    #
    #     array_index =np.squeeze(index[i][0])
    #
    #     array_f1 = np.squeeze(f1[i])
    #     array_f1 = array_f1.reshape((array_f1.shape[0],array_f1.shape[1],-1)).mean(axis=2)
    #
    #     array_f2 = np.squeeze(f2[i])
    #     array_f2 = array_f2.reshape((array_f2.shape[0], array_f2.shape[1], -1)).mean(axis=2)
    #
    #     array_f3 = np.squeeze(f3[i])
    #     array_f3 = array_f3.reshape((array_f3.shape[0], array_f3.shape[1], -1)).mean(axis=2)
    #
    #     for j in range(array_index.shape[0]):
    #         index_i,index_j = array_index[j][1],array_index[j][2]
    #         feature1[index_i,index_j,:]=array_f1[j,:]
    #         feature2[index_i, index_j, :] = array_f2[j, :]
    #         feature3[index_i, index_j, :] = array_f3[j, :]
    feature1 = abs(data_T1_src - data_T2_src)
    feature2 = abs(data_T1_src - data_T2_src)
    feature3 = abs(data_T1_src - data_T2_src)

    norm_col_Q = Q_src / (np.sum(Q_src, axis=0))
    norm_col_Q = norm_col_Q.T

    norm_col_Q_sparse = coo_matrix(norm_col_Q)
    norm_col_Q = sparse2tensor(norm_col_Q_sparse)

    guide_feature1 = torch.mm(norm_col_Q.cpu(), torch.tensor(feature1.reshape(-1, c_img)).float())
    guide_feature1 = guide_feature1.detach().cpu().numpy()

    guide_feature2 = torch.mm(norm_col_Q.cpu(), torch.tensor(feature2.reshape(-1, c_img)).float())
    guide_feature2 = guide_feature2.detach().cpu().numpy()

    guide_feature3 = torch.mm(norm_col_Q.cpu(), torch.tensor(feature3.reshape(-1, c_img)).float())
    guide_feature3 = guide_feature3.detach().cpu().numpy()
    return guide_feature1, guide_feature2, guide_feature3, predict_img


def final_train(trl_data, tru_data, test_data, model_conv, device, model_Graph, T1_edge, T2_edge, T1_amset, T2_amset,
                optimizer_1, optimizer_2, Q_src):
    model_conv = model_conv.to(device)
    model_Graph = model_Graph.to(device)
    model_conv.train()
    start_epoch = 0
    num_workers = 0
    save_folder = './weight'
    save_name = 'h1'
    lr = 5e-3
    lr_adjust = True
    epoch_size = 100
    batch_size_l = 64
    batch_size_u = 256
    batch_size_t = 256
    batch_num = math.ceil(len(trl_data) / batch_size_l) - 1
    print('start training...')
    loss_fun_ce = torch.nn.CrossEntropyLoss()
    loss_fun_mse = torch.nn.MSELoss()
    batch_datat = DataLoader(test_data, batch_size_t, shuffle=True, num_workers=num_workers, pin_memory=True,
                             drop_last=True)
    gap_1 = [20, 60, 80, 100]
    gap_1_index = 0
    # gap_2 = [40,80,120]
    epoch_graph = 0
    epoch_conv = 0
    for epoch in range(start_epoch + 1, epoch_size):
        if (epoch % 20 == 0):
            torch.save(model_conv, "aaa_conv_Final.pth")
        epoch_time0 = time.time()
        predict_correct = 0
        label_num = 1
        epoch_loss, epoch_loss_res, epoch_loss_ce = 0, 0, 0
        batch_datal = DataLoader(trl_data, batch_size_l, shuffle=True, num_workers=num_workers, pin_memory=True,
                                 drop_last=True)
        batch_datau = DataLoader(tru_data, batch_size_u, shuffle=True, num_workers=num_workers, pin_memory=True,
                                 drop_last=True)

        if (gap_1_index != len(gap_1) and epoch == gap_1[gap_1_index]):
            gfeature_1, gfeature_2, gfeature_3, _ = get_all_feature(batch_datal, batch_datau, batch_datat, model_conv,
                                                                    device, Q_src)
            # print(gfeature_2.shape)
            # print(gfeature_3.shape)
            for _epoch in range(10):  # args.epoch-
                epoch_graph += 1
                for _iter in range(img_seg.max() + 1):
                    node_t1 = T1_edge[_iter]  # np.expand_dims(node_set_t1[_iter], axis=0)
                    adj_t1, norm_adj_t1 = T1_amset[_iter]  # np.expand_dims(am_set_t1[_iter], axis=0)
                    node_t1 = torch.from_numpy(node_t1).float().to(device)
                    adj_t1 = torch.from_numpy(adj_t1).float().to(device)
                    norm_adj_t1 = torch.from_numpy(norm_adj_t1).float().to(device)

                    node_t2 = T2_edge[_iter]  # np.expand_dims(node_set_t1[_iter], axis=0)
                    adj_t2, norm_adj_t2 = T2_amset[_iter]  # np.expand_dims(am_set_t1[_iter], axis=0)
                    node_t2 = torch.from_numpy(node_t2).float().to(device)
                    adj_t2 = torch.from_numpy(adj_t2).float()
                    norm_adj_t2 = torch.from_numpy(norm_adj_t2).float().to(device)
                    gfeature_1_vector = torch.tensor(gfeature_1[_iter, :]).to(device)
                    gfeature_2_vector = torch.tensor(gfeature_2[_iter, :]).to(device)
                    gfeature_3_vector = torch.tensor(gfeature_3[_iter, :]).to(device)
                    feat_t1, feat_t2, weight1, weight2, _, _ = model_Graph(node_t1, node_t2, norm_adj_t1, norm_adj_t2,
                                                                           gfeature_1_vector, gfeature_2_vector,
                                                                           gfeature_3_vector)

                    recon_adj_1 = torch.matmul(feat_t1, feat_t1.T)
                    recon_adj_2 = torch.matmul(feat_t2, feat_t2.T)

                    loss_res_m_t1 = F.mse_loss(input=recon_adj_1, target=norm_adj_t1) / adj_t1.size()[0]
                    loss_res_m_t2 = F.mse_loss(input=recon_adj_2, target=norm_adj_t2) / adj_t2.size()[0]
                    loss_res_m = loss_res_m_t1 + loss_res_m_t2
                    loss_res_f_t1 = F.mse_loss(input=feat_t1, target=node_t1) / node_t1.size()[0]
                    loss_res_f_t2 = F.mse_loss(input=feat_t2, target=node_t2) / node_t2.size()[0]
                    loss_res_f = loss_res_f_t2 + loss_res_f_t1
                    total_loss = loss_res_m + loss_res_f
                    optimizer_2.zero_grad()
                    total_loss.backward()
                    optimizer_2.step()
                    print(f'Epoch {epoch_graph},  iter is {_iter},  mse_m = {loss_res_m}   ,mse_f = {loss_res_f}')
            data = "farm"
            torch.save(model_Graph, 'graph_res.pth')
            gap_1_index += 1
            continue

        for batch_idx, data in enumerate(zip(batch_datal, batch_datau)):
            batch_time0 = time.time()
            xl1, xl2, _, _, gtl, indicesl = data[0]
            xu1, xu2, _, _, gtu, indicesu = data[1]
            # xt1,xt2,gtt,indicet=data[2]
            diff_l = abs(xl2 - xl1).to(device)
            diff_u = abs(xu2 - xu1).to(device)
            # diff_t = abs(xt1-xt2).to(device)
            # xl1, xl2, xu1, xu2 = xl1.to(device), xl2.to(device), xu1.to(device), xu2.to(device)
            gtl = gtl.to(device)
            out, diff_1_label, diff_2_label, diff_3_label, diff_1_un_label, diff_2_un_label, diff_3_un_label = model_conv(
                diff_l, diff_u)

            epoch_loss_ce = loss_fun_ce(out, gtl)
            epoch_loss_res = loss_fun_mse(diff_l, diff_3_label) + loss_fun_mse(diff_u, diff_3_un_label)
            total_loss = 0.5 * epoch_loss_res + epoch_loss_ce

            optimizer_1.zero_grad()
            total_loss.backward()
            optimizer_1.step()
            predict_label = out.detach().argmax(dim=1, keepdim=True)
            predict_correct += predict_label.eq(gtl.view_as(predict_label)).sum().item()
            label_num += len(gtl)

            # estimated time of Arrival
            batch_time = time.time() - batch_time0
            batch_eta = batch_time * (batch_num - batch_idx)
            epoch_eta = int(batch_time * (epoch - epoch) * batch_num + batch_eta)
            epoch_loss += total_loss.item()
            # epoch_loss_ce += L_cl.item()
            # epoch_unsup_loss += L_unsup.item()

        epoch_time = time.time() - epoch_time0
        epoch_eta = int(epoch_time * (epoch_size - epoch))
        train_acc = 100 * predict_correct / label_num
        print('Epoch: {}/{} || lr: {} || loss: {} || Train acc: {:.2f}% || '
              'Epoch time: {:.4f}s || Epoch ETA: {}'
              .format(epoch, epoch_size, lr, epoch_loss / batch_num, train_acc,
                      epoch_time, str(datetime.timedelta(seconds=epoch_eta))))
        print('Epoch: {}/{} || lr: {} || total_loss: {:.4f} xxx: {:.4f} ce_loss ：{:.4f} res_loss ：{:.4f} || '
              'Epoch time: {:.4f}s || Epoch ETA: {}'
              .format(epoch, epoch_size, lr, epoch_loss / batch_num, epoch / batch_num,
                      epoch_loss_ce / batch_num, epoch_loss_res / batch_num,
                      epoch_time, str(datetime.timedelta(seconds=epoch_eta))))


def aaa(trl_data, tru_data, test_data, device, model_conv, model_Graph, T1_edge, T2_edge, T1_amset, T2_amset, Q_src,
        obj_nums, optimizer_2):
    epoch_size = 100
    batch_size_l = 64
    batch_size_u = 256
    batch_size_t = 256
    num_workers = 12
    batch_datal = 1  # DataLoader(trl_data, batch_size_l, shuffle=True, num_workers=num_workers, pin_memory=True,
    # drop_last=True)
    batch_datau = 1  # DataLoader(tru_data, batch_size_u, shuffle=True, num_workers=num_workers, pin_memory=True,
    # drop_last=True)
    batch_datat = 1  # DataLoader(test_data, batch_size_t, shuffle=True, num_workers=num_workers, pin_memory=True,
    # drop_last=True)
    model_conv.eval()
    # model_Graph.eval()

    gfeature_1, gfeature_2, gfeature_3, img__1 = get_all_feature(batch_datal, batch_datau, batch_datat, model_conv,
                                                                 device, Q_src)
    # print(gfeature_2.shape)
    # print(gfeature_3.shape)
    for _epoch in range(epoch_size):  # args.epoch-
        print("epoch:", _epoch)
        epoch_time0 = time.time()
        for _iter in range(img_seg.max() + 1):
            node_t1 = T1_edge[_iter]  # np.expand_dims(node_set_t1[_iter], axis=0)
            adj_t1, norm_adj_t1 = T1_amset[_iter]  # np.expand_dims(am_set_t1[_iter], axis=0)
            node_t1 = torch.from_numpy(node_t1).float().to(device)
            adj_t1 = torch.from_numpy(adj_t1).float().to(device)
            norm_adj_t1 = torch.from_numpy(norm_adj_t1).float().to(device)

            node_t2 = T2_edge[_iter]  # np.expand_dims(node_set_t1[_iter], axis=0)
            adj_t2, norm_adj_t2 = T2_amset[_iter]  # np.expand_dims(am_set_t1[_iter], axis=0)
            node_t2 = torch.from_numpy(node_t2).float().to(device)
            adj_t2 = torch.from_numpy(adj_t2).float()
            norm_adj_t2 = torch.from_numpy(norm_adj_t2).float().to(device)
            gfeature_1_vector = torch.tensor(gfeature_1[_iter, :]).to(device)
            gfeature_2_vector = torch.tensor(gfeature_2[_iter, :]).to(device)
            gfeature_3_vector = torch.tensor(gfeature_3[_iter, :]).to(device)
            feat_t1, feat_t2, weight1, weight2, fea1, fea2 = model_Graph(node_t1, node_t2, norm_adj_t1, norm_adj_t2,
                                                                         gfeature_1_vector, gfeature_2_vector,
                                                                         gfeature_3_vector)

            recon_adj_1 = torch.matmul(feat_t1, feat_t1.T)
            recon_adj_2 = torch.matmul(feat_t2, feat_t2.T)

            loss_res_m_t1 = F.mse_loss(input=recon_adj_1, target=norm_adj_t1) / adj_t1.size()[0]
            loss_res_m_t2 = F.mse_loss(input=recon_adj_2, target=norm_adj_t2) / adj_t2.size()[0]
            loss_res_m = loss_res_m_t1 + loss_res_m_t2
            loss_res_f_t1 = F.mse_loss(input=feat_t1, target=node_t1) / node_t1.size()[0]
            loss_res_f_t2 = F.mse_loss(input=feat_t2, target=node_t2) / node_t2.size()[0]
            loss_res_f = loss_res_f_t2 + loss_res_f_t1
            total_loss = loss_res_m  # + loss_res_f*001
            optimizer_2.zero_grad()
            total_loss.backward()
            optimizer_2.step()
        epoch_time = time.time() - epoch_time0
        epoch_eta = int(epoch_time * (epoch_size - _epoch))
        # train_acc = 100 * predict_correct / label_num
        print(
            'Epoch: {}/{} || || ''Epoch time: {:.4f}s || Epoch ETA: {} || Epoch Loss: {}|| Epoch res_m: {}, Epoch res_F: {}'.format(
                _epoch, epoch_size, epoch_time, str(datetime.timedelta(seconds=epoch_eta)), total_loss, loss_res_m,
                loss_res_f * 0.2))
        # print(f'Epoch {_epoch},  iter is {_iter},  mse_m = {loss_res_m}   ,mse_f = {loss_res_f}')
    data = "farm"
    torch.save(model_Graph, 'usa11.27_epoch_100_graph_res.pth')


def train(trl_data, tru_data, model_conv, device,
          optimizer):  # graph_local_edge_matrix,graph_local_a_matrix,test_data,model_graph_local):
    model_conv.train()
    start_epoch = 0
    num_workers = 12
    save_folder = './weight'
    save_name = 'h1'
    lr = 5e-3
    lr_adjust = True
    epoch_size = 500
    batch_size_l = 64
    batch_size_u = 256
    batch_num = math.ceil(len(trl_data) / batch_size_l) - 1
    print('start training...')
    loss_fun_ce = torch.nn.CrossEntropyLoss()
    loss_fun_mse = torch.nn.MSELoss()
    for epoch in range(start_epoch + 1, epoch_size):
        epoch_time0 = time.time()
        predict_correct = 0
        label_num = 0
        epoch_loss, epoch_loss_res, epoch_loss_ce = 0, 0, 0
        batch_datal = DataLoader(trl_data, batch_size_l, shuffle=True, num_workers=num_workers, pin_memory=True,
                                 drop_last=True)
        batch_datau = DataLoader(tru_data, batch_size_u, shuffle=True, num_workers=num_workers, pin_memory=True,
                                 drop_last=True)
        for batch_idx, data in enumerate(zip(batch_datal, batch_datau)):
            batch_time0 = time.time()

            xl1, xl2, posl1, posl2, gtl, indicesl = data[0]
            xu1, xu2, posu1, posu2, gtu, indicesu = data[1]
            diff_l = abs(xl2 - xl1).to(device)
            diff_u = abs(xu2 - xu1).to(device)
            # xl1, xl2, xu1, xu2 = xl1.to(device), xl2.to(device), xu1.to(device), xu2.to(device)
            gtl = gtl.to(device)
            out, diff_1_label, diff_2_label, diff_3_label, diff_1_un_label, diff_2_un_label, diff_3_un_label = model_conv(
                diff_l, diff_u)

            epoch_loss_ce = loss_fun_ce(out, gtl)
            epoch_loss_res = loss_fun_mse(diff_l, diff_3_label) + loss_fun_mse(diff_u, diff_3_un_label)
            total_loss = 0.3 * epoch_loss_res + epoch_loss_ce
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            predict_label = out.detach().argmax(dim=1, keepdim=True)
            predict_correct += predict_label.eq(gtl.view_as(predict_label)).sum().item()
            label_num += len(gtl)

            # estimated time of Arrival
            batch_time = time.time() - batch_time0
            batch_eta = batch_time * (batch_num - batch_idx)
            epoch_eta = int(batch_time * (epoch - epoch) * batch_num + batch_eta)
            epoch_loss += total_loss.item()
            # epoch_loss_ce += L_cl.item()
            # epoch_unsup_loss += L_unsup.item()

        epoch_time = time.time() - epoch_time0
        epoch_eta = int(epoch_time * (epoch_size - epoch))
        train_acc = 100 * predict_correct / label_num
        print('Epoch: {}/{} || lr: {} || loss: {} || Train acc: {:.2f}% || '
              'Epoch time: {:.4f}s || Epoch ETA: {}'
              .format(epoch, epoch_size, lr, epoch_loss / batch_num, train_acc,
                      epoch_time, str(datetime.timedelta(seconds=epoch_eta))))
        print('Epoch: {}/{} || lr: {} || total_loss: {:.4f} xxx: {:.4f} ce_loss ：{:.4f} res_loss ：{:.4f} || '
              'Epoch time: {:.4f}s || Epoch ETA: {}'
              .format(epoch, epoch_size, lr, epoch_loss / batch_num, epoch / batch_num,
                      epoch_loss_ce / batch_num, epoch_loss_res / batch_num,
                      epoch_time, str(datetime.timedelta(seconds=epoch_eta))))


def test_1(trl_data, tru_data, test_data, device, model_conv, model_Graph, T1_edge, T2_edge, T1_amset, T2_amset, Q_src,
           obj_nums):
    epoch_size = 100
    batch_size_l = 64
    batch_size_u = 256
    batch_size_t = 256
    num_workers = 12
    batch_datal = 1
    batch_datau = 1
    batch_datat = 1
    model_conv.eval()
    model_Graph.eval()

    gfeature_1, gfeature_2, gfeature_3, img_pre = get_all_feature(batch_datal, batch_datau, batch_datat, model_conv,
                                                                  device, Q_src)

    weight_1_m = np.zeros((obj_nums, c_img))
    weight_2_m = np.zeros((obj_nums, c_img))
    matrix_t1 = np.zeros((obj_nums, 3))
    matrix_t2 = np.zeros((obj_nums, 3))
    matrix_t3 = np.zeros((obj_nums, 8))
    matrix_t4 = np.zeros((obj_nums, 8))
    for _iter in range(obj_nums):
        node_t1 = T1_edge[_iter]
        adj_t1, norm_adj_t1 = T1_amset[_iter]  # np.expand_dims(am_set_t1[_iter], axis=0)
        node_t1 = torch.from_numpy(node_t1).float().to(device)
        adj_t1 = torch.from_numpy(adj_t1).float().to(device)
        norm_adj_t1 = torch.from_numpy(norm_adj_t1).float().to(device)

        node_t2 = T2_edge[_iter]
        adj_t2, norm_adj_t2 = T2_amset[_iter]
        node_t2 = torch.from_numpy(node_t2).float().to(device)
        adj_t2 = torch.from_numpy(adj_t2).float()
        norm_adj_t2 = torch.from_numpy(norm_adj_t2).float().to(device)
        gfeature_1_vector = torch.tensor(gfeature_1[_iter, :]).to(device)
        gfeature_2_vector = torch.tensor(gfeature_2[_iter, :]).to(device)
        gfeature_3_vector = torch.tensor(gfeature_3[_iter, :]).to(device)
        feat_t1, feat_t2, weight1, weight2, fe1, fe2 = model_Graph(node_t1, node_t2, norm_adj_t1, norm_adj_t2,
                                                                   gfeature_1_vector,
                                                                   gfeature_2_vector, gfeature_3_vector)
        weight_1_m[_iter, :] = weight1.reshape(-1).detach().numpy()
        weight_2_m[_iter, :] = weight2.reshape(-1).detach().numpy()
        matrix_t1[_iter, :] = np.mean(feat_t1.cpu().detach().numpy(), axis=0)
        matrix_t2[_iter, :] = np.mean(feat_t2.cpu().detach().numpy(), axis=0)
        matrix_t3[_iter, :] = np.mean(fe1.cpu().detach().numpy(), axis=0)
        matrix_t4[_iter, :] = np.mean(fe2.cpu().detach().numpy(), axis=0)

    print("hahaha")
    img_t1 = torch.matmul(torch.tensor(np.float64(Q_src)), torch.tensor(matrix_t3)).reshape((h_img, w_img, -1))
    img_t2 = torch.matmul(torch.tensor(np.float64(Q_src)), torch.tensor(matrix_t4)).reshape((h_img, w_img, -1))

    w_t1 = torch.matmul(torch.tensor(np.float64(Q_src)), torch.tensor(weight_1_m)).reshape((h_img, w_img, -1))
    w_t2 = torch.matmul(torch.tensor(np.float64(Q_src)), torch.tensor(weight_2_m)).reshape((h_img, w_img, -1))
    print("hahaha")
    return w_t1, w_t2, weight_1_m, weight_2_m


def Predict_Label2Img(predict_label, img_gt):
    predict_img = torch.zeros_like(img_gt)
    predict_img[:, :, ] = 155
    num = predict_label.shape[0]  # 111583

    for i in range(num):
        x = int(predict_label[i][1])
        y = int(predict_label[i][2])
        l = predict_label[i][3]
        predict_img[x][y] = l

    return predict_img


def diff_weigth(img_1, img_2, w_t1, w_t2, groud_truth):
    k = 15

    path = 'D:\RS_dataset'
    diff = np.zeros((img_1.shape[0], img_1.shape[1]))
    true_diff = abs(img_1 - img_2)
    true_rank = np.zeros((img_1.shape[0], img_1.shape[1], c_img))
    rank_1 = np.zeros((img_1.shape[0], img_1.shape[1], c_img))
    rank_2 = np.zeros((img_1.shape[0], img_1.shape[1], c_img))
    for i in range(img_1.shape[0]):
        # print(i)
        for j in range(img_1.shape[1]):
            # print(w_t1[i, j].argsort()[-k:])
            # print(w_t2[i, j].argsort()[-k:])
            rank_1[i, j, :] = w_t1[i, j].argsort()
            rank_2[i, j, :] = w_t2[i, j].argsort()
            diff[i, j] = np.sum(
                (img_1[i, j, (w_t1[i, j]).argsort()[-k:]] - img_2[i, j, (w_t1[i, j]).argsort()[-k:]]).astype(
                    float) ** 2) ** 0.5 \
                         + np.sum(
                (img_1[i, j, (w_t2[i, j]).argsort()[-k:]] - img_2[i, j, (w_t2[i, j]).argsort()[-k:]]).astype(
                    float) ** 2) ** 0.5 \
                # + np.sum((img_1[i, j, w_t1[i, j].argsort()[0:k]] - img_2[i, j, w_t1[i, j].argsort()[0:k]]).astype(float)**2)**0.5\
            #           + np.sum((img_1[i, j, w_t2[i, j].argsort()[0:k]]-img_2[i, j, w_t2[i, j].argsort()[0:k]]).astype(float)**2)**0.5
    th = utils.otsu(diff)
    diff[diff > th] = th + 1
    diffff = np.zeros((img_1.shape[0], img_1.shape[1]))

    diffff[diff >= th] = np.max(groud_truth)
    diffff[diff < th] = np.min(groud_truth)
    groud_truth[groud_truth == 1] = 255
    print(k, ':')
    print((diffff == groud_truth).sum() / (h_img * w_img))
    plt.imshow(diffff)
    plt.show(block=1)
    return diff


def super_diff_final(img1, img2, w_s1, w_s2, img_seg):
    nums = np.max(img_seg) + 1
    k = 15
    img_diff = np.zeros((img_seg.shape[0], img_seg.shape[1]))
    diff_sp = np.zeros(w_s1.shape[0])
    path = 'D:\RS_dataset'
    img_1 = sio.loadmat(path + '/wetland111/farm06.mat')['imgh']
    img_2 = sio.loadmat(path + '/wetland111/farm07')['imghl']
    groud_truth = sio.loadmat(path + '/wetland111/GT.mat')['GT']
    for i in range(nums):
        index = np.where(img_seg == i)
        diff_part1 = np.sum(
            np.mean(abs(img1[index][:, w_s1[i].argsort()[-k:]] - img2[index][:, w_s1[i].argsort()[-k:]]),
                    axis=0) ** 2) ** 0.5
        diff_part2 = np.sum(
            np.mean(abs(img1[index][:, w_s2[i].argsort()[-k:]] - img2[index][:, w_s2[i].argsort()[-k:]]),
                    axis=0) ** 2) ** 0.5
        diff_part3 = np.sum(
            np.mean(abs(img1[index][:, w_s1[i].argsort()[k:]] - img2[index][:, w_s1[i].argsort()[k:]]),
                    axis=0) ** 2) ** 0.5
        diff_part4 = np.sum(
            np.mean(abs(img1[index][:, w_s2[i].argsort()[k:]] - img2[index][:, w_s2[i].argsort()[k:]]),
                    axis=0) ** 2) ** 0.5
        diff_sp[i] = diff_part1 + diff_part2 + diff_part3 + diff_part4
    for i in range(nums):
        index = np.where(img_seg == i)
        img_diff[index] = diff_sp[i]
    th = utils.otsu(img_diff)
    img_diff[img_diff > th] = th + 1
    diffff = np.zeros((img_seg.shape[0], img_seg.shape[1]))
    diffff[img_diff >= th] = 255
    diffff[img_diff < th] = 2


def super_pixel_diff(super_1, super_2, w_s_1, w_s_2, Q_src, groud_truth):
    k = 10
    diff_super = np.zeros((super_1.shape[0], 1))
    for i in range(super_1.shape[0]):
        diff_part1 = np.sum((super_1[i, w_s_1[i].argsort()[-k:]] - super_2[i, w_s_1[i].argsort()[-k:]]) ** 2) ** (0.5)
        diff_part2 = np.sum((super_1[i, w_s_2[i].argsort()[-k:]] - super_2[i, w_s_2[i].argsort()[-k:]]) ** 2) ** (0.5)
        diff_super[i] = diff_part1 + diff_part2

    aaa = torch.matmul(torch.tensor(np.float64(Q_src)), torch.tensor(diff_super)).reshape((h_img, w_img, -1)).reshape(
        (h_img, w_img))
    diff = np.array(aaa)
    th = utils.otsu(diff)
    diff[diff > th] = th + 1
    diffff = np.zeros((h_img, w_img))

    diffff[diff >= th] = 255
    diffff[diff < th] = 0
    groud_truth[groud_truth == 1] = 255


def train_module2(trl_data, model, device,
                  optimizer):  # graph_local_edge_matrix,graph_local_a_matrix,test_data,model_graph_local):
    model.train()
    start_epoch = 0
    num_workers = 12
    save_folder = './weight'
    save_name = 'h1'
    lr = 5e-3
    Loss_record = []
    lr_adjust = True
    epoch_size = 100
    batch_size_l = 64
    batch_size_u = 256
    batch_num = math.ceil(len(trl_data) / batch_size_l) - 1
    print('start training...')
    loss_fun_ce = torch.nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.8)
    # loss_fun_mse = torch.nn.MSELoss()
    for epoch in range(start_epoch + 1, epoch_size + 1):
        epoch_time0 = time.time()
        predict_correct_1 = 0
        predict_correct_2 = 0
        label_num = 0
        epoch_loss_ce_img, epoch_loss_ce_aug, epoch_loss_sim, epoch_loss = 0, 0, 0, 0
        batch_datal = DataLoader(trl_data, batch_size_l, shuffle=True, num_workers=num_workers, pin_memory=True,
                                 drop_last=True)
        for batch_idx, data in enumerate(batch_datal):
            batch_time0 = time.time()
            img1, img2, pos_img1, pos_img2, label_gt, index = data
            img1, img2, pos_img1, pos_img2 = img1.to(device), img2.to(device), pos_img1.to(device), pos_img2.to(device)
            gtl = label_gt.to(device)
            out_1, out_2, sim_loss = model(img1, img2, pos_img1, pos_img2)
            sim_loss = sim_loss.mean()
            loss_ce_img = loss_fun_ce(out_1, gtl)
            loss_ce_aug = loss_fun_ce(out_2, gtl)

            total_loss = 0.4 * loss_ce_img + 0.2 * sim_loss + 0.4 * loss_ce_aug
            optimizer.zero_grad()
            total_loss.backward(torch.ones_like(total_loss))
            optimizer.step()

            predict_label_1 = out_1.detach().argmax(dim=1, keepdim=True)
            predict_label_2 = out_2.detach().argmax(dim=1, keepdim=True)
            predict_correct_1 += predict_label_1.eq(gtl.view_as(predict_label_1)).sum().item()
            predict_correct_2 += predict_label_2.eq(gtl.view_as(predict_label_2)).sum().item()
            label_num += len(gtl)

            batch_time = time.time() - batch_time0
            batch_eta = batch_time * (batch_num - batch_idx)
            epoch_eta = int(batch_time * (epoch - epoch) * batch_num + batch_eta)
            epoch_loss_ce_aug += loss_ce_aug.item()
            epoch_loss_ce_img += loss_ce_img.item()
            epoch_loss_sim += sim_loss.item()
            epoch_loss += total_loss.item()
            Loss_record.append(epoch_loss)

        scheduler.step()
        epoch_time = time.time() - epoch_time0
        epoch_eta = int(epoch_time * (epoch_size - epoch))
        train_acc_1 = 100 * predict_correct_1 / label_num
        train_acc_2 = 100 * predict_correct_2 / label_num
        print('Epoch: {}/{} || lr: {} || loss: {} || Train acc_1: {:.2f}% || Train acc_2: {:.2f}% ||'
              'Epoch time: {:.4f}s || Epoch ETA: {}'
              .format(epoch, epoch_size, scheduler.get_last_lr()[0], epoch_loss / batch_num, train_acc_1, train_acc_2,
                      epoch_time, str(datetime.timedelta(seconds=epoch_eta))))
        print('Epoch: {}/{} || lr: {} || total_loss: {:.4f}  ce_loss_1 ：{:.4f} ,ce_loss_2 ：{:.4f},sim_loss ：{:.4f} || '
              'Epoch time: {:.4f}s || Epoch ETA: {}'
              .format(epoch, epoch_size, scheduler.get_last_lr()[0], epoch_loss, epoch_loss_ce_img / batch_num,
                      epoch_loss_ce_aug / batch_num, epoch_loss_sim / batch_num,
                      epoch_time, str(datetime.timedelta(seconds=epoch_eta))))
    torch.save(model, 'riv11_19.cfg')


def test_2(test_data, img_gt, model, device, cfg):
    batch_size = 256
    num_workers = 12
    # model = torch.load(model, cfg['model_weights'], device)
    model.eval()
    # Data load

    batch_data = DataLoader(test_data, batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)

    predict_correct = 0
    label_num = 0
    predict_label = []

    for batch_idx, batch_sample in enumerate(batch_data):
        img1, img2, pos_img1, pos_img2, gt, indices = batch_sample
        img1 = img1.to(device)
        img2 = img2.to(device)
        pos_img1 = pos_img1.to(device)
        pos_img2 = pos_img2.to(device)
        gt = gt.to(device)

        with torch.no_grad():
            prediction, _, _ = model(img1, img2, pos_img1, pos_img2)

        label = prediction.cpu().argmax(dim=1, keepdim=True)
        if gt.sum() > 0:
            predict_correct += label.eq(gt.cpu().view_as(label)).sum().item()
            label_num += len(gt)
        predict_label.append(torch.cat([indices, label], dim=1))

    predict_label = torch.cat(predict_label, dim=0)

    test_acc = 100 * predict_correct / label_num
    if label_num > 0:
        print('OA {:.2f}%'.format(test_acc))

    return predict_label, test_acc


import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.metrics import cohen_kappa_score


def accuracy_assessment(img_gt, changed_map):
    esp = 1e-6

    height, width = changed_map.shape
    changed_map_ = np.reshape(changed_map, (-1,))
    img_gt_ = np.reshape(img_gt, (-1,))

    cm = np.ones((height * width,))
    cm[changed_map_ == 1] = 2
    cm[changed_map_ == 0] = 1

    gt = np.zeros((height * width,))
    gt[img_gt_ == 1] = 2
    gt[img_gt_ == 0] = 1

    conf_mat = confusion_matrix(y_true=gt, y_pred=cm, labels=[1, 2])
    kappa_co = cohen_kappa_score(y1=gt, y2=cm, labels=[1, 2])

    # TN, FP, FN, TP
    TN, FP, FN, TP = conf_mat.ravel()
    P = TP / (TP + FP + esp)
    R = TP / (TP + FN + esp)
    F1 = 2 * P * R / (P + R + esp)
    acc = (TP + TN) / (TP + TN + FP + FN + esp)

    oa = np.sum(conf_mat.diagonal()) / np.sum(conf_mat)

    return conf_mat, oa, kappa_co, P, R, F1, acc


if __name__ == '__main__':
    [data_T1_src, data_T2_src, All_label_src, val_ratio_src, class_count_src, learning_rate_src,
     max_epoch_src, dataset_name_src, trainloss_result_src] = get_dataset(dataset_src)
    c_img, h_img, w_img = data_T1_src.shape
    img_x1 = data_T1_src
    img_x2 = data_T2_src
    data_sets = utils.get_train_test_set(data_T1_src, data_T2_src, All_label_src)
    cfg_data = cfg.data
    trl_data = utils.HSI_data1(data_sets, cfg_data['trl_data'])
    tru_data = utils.HSI_data1(data_sets, cfg_data['tru_data'])
    test_data = utils.HSI_data1(data_sets, cfg_data['test_data'])

    data_T1_src = data_T1_src.permute(1, 2, 0)
    data_T2_src = data_T2_src.permute(1, 2, 0)
    height_src, width_src, bands_src = data_T1_src.shape

    [Q_src, _, S_src, seg_src] = utils.get_superpixels(data_T1_src - data_T2_src, n_segments_init_src)
    #  # [Q_tar, _, S_tar, seg_tar] = utils.get_superpixels(data_cat_tar, n_segments_init_tar)
    #  data_sp_T1_src = utils.pixel2superpixel(data_T1_src, Q_src)
    #  data_sp_T2_src = utils.pixel2superpixel(data_T2_src,Q_src)
    #  use_cuda = torch.cuda.is_available()
    device = torch.device('cpu')  # 'cuda' if use_cuda else 'cpu')
    img_seg = seg_src.copy()
    T1_edge = utils.constuct_local_edge_matrix(data_T1_src, img_seg, 0.1)
    T1_am_set = utils.construct_affinity_matrix1(data_T1_src, img_seg, 0.1)
    T1_Global_a_matrix = S_src

    T2_edge = utils.constuct_local_edge_matrix(data_T2_src, img_seg, 0.1)
    T2_am_set = utils.construct_affinity_matrix1(data_T2_src, img_seg, 0.1)
    T2_Global_a_matrix = S_src
    Graph_model = GModel.Local_Spectral_feature_extraction(3)
    # Graph_model=torch.load('9.13_new_graph_res.pth',map_location='cpu')
    optimizer2 = torch.optim.AdamW(Graph_model.parameters(), lr=5e-3, weight_decay=1e-6)
    Graph_model.to(device)
    Graph_model.train()

    # 初始化计算复杂度统计
    complexity = ComplexityRecorder(
        root='parameter',
        dataset_name=f'dataset_{dataset_src}',
        device=device,
        bands=bands_src,
        num_superpixels=int(np.max(img_seg)) + 1
    )

    model_conv = GModel.Conv_Guide_Network(bands_src).to(device)  # torch.load('aaa_conv_Final.pth',map_location='cpu')

    optimizer1 = torch.optim.SGD(model_conv.parameters(), lr=5e-3, momentum=0.9, weight_decay=1e-3)
    # ========== Params ==========
    complexity.record_params(Graph_model, model_conv)

    # ========== Graph FLOPs ==========
    try:
        node1 = torch.as_tensor(
            T1_edge[0], dtype=torch.float32, device=device
        )
        node2 = torch.as_tensor(
            T2_edge[0], dtype=torch.float32, device=device
        )

        adj1 = torch.as_tensor(
            T1_am_set[0][1], dtype=torch.float32, device=device
        )
        adj2 = torch.as_tensor(
            T2_am_set[0][1], dtype=torch.float32, device=device
        )

        guide = torch.zeros(
            node1.shape[0], dtype=torch.float32, device=device
        )

        complexity.record_forward(
            'LASWL_graph',
            Graph_model,
            (node1, node2, adj1, adj2, guide, guide, guide)
        )

    except Exception as e:
        print("Graph FLOPs统计失败:", e)

    # ========== Conv Guide FLOPs ==========
    try:
        patch = torch.zeros(
            (1, bands_src, 9, 9),
            dtype=torch.float32,
            device=device
        )

        complexity.record_forward(
            'Conv_guide',
            model_conv,
            (patch, patch),
            batch=1
        )

    except Exception as e:
        print("Conv Guide FLOPs统计失败:", e)
    clock = start_clock(device)

    aaa(
        trl_data, tru_data, test_data, device,
        model_conv, Graph_model, T1_edge, T2_edge,
        T1_am_set, T2_am_set, Q_src,
        np.max(img_seg) + 1, optimizer2
    )

    complexity.record_time(
        'graph_train',
        end_clock(clock, device)
    )

    w1 = sio.loadmat(r'D:\11.1\weight\usa1.mat')['img'].astype('float32')
    w2 = sio.loadmat(r'D:\11.1\weight\usa2.mat')['img'].astype('float32')
    for alhpa in [1]:
        print(alhpa)
        model_2 = GModel.MainModule(bands_src).to(device)
        # 统计三个模块的总参数量
        complexity.record_params(
            Graph_model,
            model_conv,
            model_2
        )
        # torch.save(model_2,'test.cfg')
        optimizer3 = optim.SGD(model_2.parameters(), lr=5e-3, momentum=0.9, weight_decay=5e-3)
        datasets = contract_learning.get_train_test_set(img_x1, img_x2, All_label_src, torch.tensor(w1),
                                                        torch.tensor(w2), alhpa)

        trl_data = utils.HSI_data(datasets, cfg_data['trl_data'])
        tru_data = utils.HSI_data(datasets, cfg_data['tru_data'])
        test_data = utils.HSI_data(datasets, cfg_data['test_data'])

        # ========== MainModule FLOPs ==========
        try:
            sample = trl_data[0]

            inputs = tuple(
                torch.as_tensor(x, device=device).unsqueeze(0)
                for x in sample[:4]
            )

            complexity.record_forward(
                'MainModule',
                model_2,
                inputs,
                batch=1
            )

        except Exception as e:
            print("MainModule FLOPs统计失败:", e)

        # ========== MainModule训练时间 ==========
        clock = start_clock(device)

        train_module2(trl_data, model_2, device, optimizer3)

        complexity.record_time(
            'MainModule_train',
            end_clock(clock, device)
        )

        clock = start_clock(device)
        pred_train_label, pred_train_acc = test_2(
            trl_data, 1, model_2, device, cfg
        )
        t1 = end_clock(clock, device)

        clock = start_clock(device)
        pred_train_label1, pred_train_acc2 = test_2(
            tru_data, 1, model_2, device, cfg
        )
        t2 = end_clock(clock, device)

        clock = start_clock(device)
        pred_test_label, pred_test_acc = test_2(
            test_data, 1, model_2, device, cfg
        )
        t3 = end_clock(clock, device)

        complexity.record_time('predict_train_l', t1)
        complexity.record_time('predict_train_u', t2)
        complexity.record_time('predict_test_split', t3)

        complexity.record_time(
            'total_prediction',
            t1 + t2 + t3
        )
        predict_label = torch.cat([pred_train_label, pred_train_label1, pred_test_label], dim=0)
        clock = start_clock(device)

        final_train(
            trl_data, tru_data, test_data, model_conv,
            device, Graph_model, T1_edge, T2_edge,
            T1_am_set, T2_am_set, optimizer1, optimizer2, Q_src
        )

        complexity.record_time(
            'final_train',
            end_clock(clock, device)
        )

        for split_name, split_data in (
                ('train_labeled', trl_data),
                ('train_unlabeled', tru_data),
                ('test_split', test_data)
        ):
            prof_result = profile_prediction_dataset(
                model_2,
                split_data,
                device,
                batch_size=256
            )

            complexity.record_prediction_flops(
                split_name,
                prof_result
            )

            print(
                '[FLOPs] {}: {}'.format(
                    split_name,
                    prof_result
                )
            )

        try:
            produce_four_metrics(
                main_model=model_2,
                graph_model=Graph_model,
                conv_model=model_conv,
                main_inputs=inputs,
                edge_t1=T1_edge,
                edge_t2=T2_edge,
                affin_t1=T1_am_set,
                affin_t2=T2_am_set,
                num_pixels=height_src * width_src,
                num_predictions=len(trl_data) + len(tru_data) + len(test_data),
                recorder=complexity,
                dataset_id=dataset_src,
                out_dir='parameter'
            )
        except Exception as exc:
            print('[FOUR_METRICS] THOP统计失败：{}: {}'.format(
                type(exc).__name__, exc
            ))
            raise

        print("计算复杂度统计结果已保存至 parameter 文件夹")

        predict_img = Predict_Label2Img(predict_label, torch.tensor(All_label_src))
        conf_mat, oa, kappa_co, P, R, F1, acc = accuracy_assessment(All_label_src, predict_img)
        print(conf_mat, oa, kappa_co, P, R, F1, acc)
        predict_img[predict_img == 1] = 255

        cv2.imwrite(r'D:\11.1\img_oa_new\usa_alpha_{}.bmp'.format(alhpa), np.array(predict_img))
        with open(r"D:\11.1\img_oa_new\usa_alpha{}.txt".format(alhpa), "w") as f:
            f.writelines(
                'matrix' + str(conf_mat) + 'oa{}, kappa_co{}, P{}, R{}, F1{}, acc{}'.format(oa, kappa_co, P, R, F1,
                                                                                            acc))
            f.writelines("\n")
