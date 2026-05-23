from sklearn.preprocessing import MinMaxScaler
import numpy as np
from torch.utils.data import Dataset
import scipy.io
import torch
import os

class BDGP(Dataset):
    def __init__(self, path):
        data1 = scipy.io.loadmat(path+'BDGP.mat')['X1'].astype(np.float32)
        data2 = scipy.io.loadmat(path+'BDGP.mat')['X2'].astype(np.float32)
        labels = scipy.io.loadmat(path+'BDGP.mat')['Y'].transpose()
        self.x1 = data1
        self.x2 = data2
        self.y = labels

    def __len__(self):
        return self.x1.shape[0]

    def __getitem__(self, idx):
        return [torch.from_numpy(self.x1[idx]), torch.from_numpy(self.x2[idx])], torch.from_numpy(self.y[idx]), torch.from_numpy(np.array(idx)).long()

class Caltech(Dataset):
    def __init__(self, path, view):
        data = scipy.io.loadmat(path)
        scaler = MinMaxScaler()
        self.view1 = scaler.fit_transform(data['X1'].astype(np.float32))
        self.view2 = scaler.fit_transform(data['X2'].astype(np.float32))
        self.view3 = scaler.fit_transform(data['X3'].astype(np.float32))
        self.view4 = scaler.fit_transform(data['X4'].astype(np.float32))
        self.view5 = scaler.fit_transform(data['X5'].astype(np.float32))
        self.labels = scipy.io.loadmat(path)['Y'].transpose()
        self.view = view

    def __len__(self):
        return 1400

    def __getitem__(self, idx):
        if self.view == 2:
            return [torch.from_numpy(
                self.view1[idx]), torch.from_numpy(self.view2[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()
        if self.view == 3:
            return [torch.from_numpy(self.view1[idx]), torch.from_numpy(
                self.view2[idx]), torch.from_numpy(self.view5[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()
        if self.view == 4:
            return [torch.from_numpy(self.view1[idx]), torch.from_numpy(self.view2[idx]), torch.from_numpy(
                self.view5[idx]), torch.from_numpy(self.view4[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()
        if self.view == 5:
            return [torch.from_numpy(self.view1[idx]), torch.from_numpy(
                self.view2[idx]), torch.from_numpy(self.view5[idx]), torch.from_numpy(
                self.view4[idx]), torch.from_numpy(self.view3[idx])], torch.from_numpy(self.labels[idx]), torch.from_numpy(np.array(idx)).long()

class cifar_10():
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'cifar10.mat')
        self.Y = data['truelabel'][0][0].astype(np.int32).reshape(50000,)
        self.V1 = data['data'][0][0].T.astype(np.float32)
        self.V2 = data['data'][1][0].T.astype(np.float32)
        self.V3 = data['data'][2][0].T.astype(np.float32)
    def __len__(self):
        return 50000
    def __getitem__(self, idx):
        x1 = self.V1[idx]
        x2 = self.V2[idx]
        x3 = self.V3[idx]
        return [torch.from_numpy(x1), torch.from_numpy(x2), torch.from_numpy(x3)], self.Y[idx], torch.from_numpy(np.array(idx)).long()

class cifar_100():
    def __init__(self, path):
        data = scipy.io.loadmat(path + 'cifar100.mat')
        self.Y = data['truelabel'][0][0].astype(np.int32).reshape(50000,)
        self.V1 = data['data'][0][0].T.astype(np.float32)
        self.V2 = data['data'][1][0].T.astype(np.float32)
        self.V3 = data['data'][2][0].T.astype(np.float32)
    def __len__(self):
        return 50000
    def __getitem__(self, idx):
        x1 = self.V1[idx]
        x2 = self.V2[idx]
        x3 = self.V3[idx]

        return [torch.from_numpy(x1), torch.from_numpy(x2), torch.from_numpy(x3)],self.Y[idx], torch.from_numpy(np.array(idx)).long()

class NoisyMNIST(Dataset):
    def __init__(self, path):
        mat_data = scipy.io.loadmat(path + 'NoisyMNIST.mat')
        print(mat_data.keys())
        self.Y = scipy.io.loadmat(path + 'NoisyMNIST.mat')['trainLabel'].astype(np.int32).reshape(50000, )
        self.V1 = scipy.io.loadmat(path + 'NoisyMNIST.mat')['X1'].astype(np.float32)
        self.V2 = scipy.io.loadmat(path + 'NoisyMNIST.mat')['X2'].astype(np.float32)

    def __len__(self):
        return 50000

    def __getitem__(self, idx):
        x1 = self.V1[idx].reshape(784)
        x2 = self.V2[idx].reshape(784)
        return [torch.from_numpy(x1), torch.from_numpy(x2)], self.Y[idx], torch.from_numpy(np.array(idx)).long()



class YoutubeFaceDataset(Dataset):
    def __init__(self, path):
        full_path = os.path.join(path, 'YoutubeFace_sel_fea.mat')
        mat_data = scipy.io.loadmat(full_path, squeeze_me=True)
        print(f"YoutubeFace_sel_fea.mat: {list(mat_data.keys())}")
        self.Y = mat_data['Y'].astype(np.int32).reshape(-1)
        X_cell = mat_data['X']
        self.views = []
        for i in range(len(X_cell)):
            view_data = X_cell[i]
            view_data = view_data.astype(np.float32)
            self.views.append(view_data)
            print(f"  View{i + 1}: shape={view_data.shape}, dtype={view_data.dtype}")
        n_samples = len(self.Y)

    def __len__(self):
        return 101499

    def __getitem__(self, idx):
        xs = []
        for view in self.views:
            x = view[idx]
            xs.append(torch.from_numpy(x))

        return xs, self.Y[idx], torch.tensor(idx, dtype=torch.long)

class YoutubeDataset(Dataset):
    def __init__(self, path):
        full_path = os.path.join(path, 'Youtube.mat')
        mat_data = scipy.io.loadmat(full_path, squeeze_me=True)
        print(f"Youtube.mat: {list(mat_data.keys())}")
        self.Y = mat_data['Y'].astype(np.int32).reshape(-1)
        X_cell = mat_data['X']
        self.views = []
        for i in range(len(X_cell)):
            view_data = X_cell[i]
            view_data = view_data.astype(np.float32)
            self.views.append(view_data)
            print(f"  View{i + 1}: shape={view_data.shape}, dtype={view_data.dtype}")
        n_samples = len(self.Y)

    def __len__(self):
        return 2000

    def __getitem__(self, idx):
        xs = []
        for view in self.views:
            x = view[idx]
            xs.append(torch.from_numpy(x))

        return xs, self.Y[idx], torch.tensor(idx, dtype=torch.long)



def load_data(dataset):
    if dataset == "BDGP":
        dataset = BDGP('./data/')
        dims = [1750, 79]
        view = 2
        data_size = 2500
        class_num = 5
    elif dataset == "Caltech-2V":
        dataset = Caltech('data/Caltech-5V.mat', view=2)
        dims = [40, 254]
        view = 2
        data_size = 1400
        class_num = 7
    elif dataset == "Caltech-4V":
        dataset = Caltech('data/Caltech-5V.mat', view=4)
        dims = [40, 254, 928, 512]
        view = 4
        data_size = 1400
        class_num = 7
    elif dataset == "Cifar10":
        dataset = cifar_10('./data/')
        dims = [512, 2048, 1024]
        view = 3
        data_size = 50000
        class_num = 10
    elif dataset == "Cifar100":
        dataset = cifar_100('./data/')
        dims = [512, 2048, 1024]
        view = 3
        data_size = 50000
        class_num = 100
    elif dataset == "NoisyMNIST":
        dataset = NoisyMNIST('./data/')
        dims = [784, 784]
        view = 2
        data_size = 50000
        class_num = 10
    elif dataset == "YoutubeFace":
        dataset = YoutubeFaceDataset('./data/')
        dims = [64, 512, 64, 647, 838]
        view = 5
        class_num = 31
        data_size = 101499
    elif dataset == "Youtube":
        dataset = YoutubeDataset('./data/')
        dims = [2000, 1024, 64, 512, 64, 647]
        view = 6
        class_num = 10
        data_size = 2000
    else:
        raise NotImplementedError
    return dataset, dims, view, data_size, class_num