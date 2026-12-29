# Copyright 2021 Peng Cheng Laboratory ...
import os
from collections import defaultdict
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms

from .basic_dataset import FedDataset, BaseDataset, EnhancedDataset
from ...utils.dataset.functional import noniid_slicing  # 保留原法
from torchvision.datasets import ImageFolder


def dirichlet_slicing(labels, num_clients, alpha=10.0, seed=42, min_per_client=1):
    """按类别用 Dirichlet(alpha) 将样本索引分配到各客户端。
    alpha 越大越接近 IID；alpha 很小（如 0.1）时强 non-IID。
    返回: dict {client_id: [indices...]}
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    n_classes = int(labels.max()) + 1

    # 每类的样本索引池
    class_indices = [np.where(labels == c)[0] for c in range(n_classes)]
    for c in range(n_classes):
        rng.shuffle(class_indices[c])

    # 每类对应一个 Dirichlet 比例
    proportions = rng.dirichlet(alpha=np.full(num_clients, alpha), size=n_classes)

    client_indices = defaultdict(list)
    for c in range(n_classes):
        idxs = class_indices[c]
        n = len(idxs)
        frac = proportions[c]
        counts = np.floor(frac / frac.sum() * n).astype(int)
        while counts.sum() < n:
            counts[np.argmax(frac - counts / n)] += 1

        start = 0
        for k in range(num_clients):
            take = counts[k]
            if take > 0:
                client_indices[k].extend(idxs[start:start + take].tolist())
                start += take

    for k in range(num_clients):
        rng.shuffle(client_indices[k])
    need_fix = [k for k in range(num_clients) if len(client_indices[k]) < min_per_client]
    if need_fix:
        donors = sorted(range(num_clients), key=lambda x: len(client_indices[x]), reverse=True)
        for k in need_fix:
            need = max(0, min_per_client - len(client_indices[k]))
            i = 0
            while need > 0 and i < len(donors):
                d = donors[i]
                spare = len(client_indices[d]) - min_per_client
                if spare > 0:
                    mv = min(need, spare)
                    client_indices[k].extend(client_indices[d][-mv:])
                    del client_indices[d][-mv:]
                    need -= mv
                i += 1
        for k in range(num_clients):
            rng.shuffle(client_indices[k])

    return dict(client_indices)


class PathologicalMNIST(FedDataset):
    """FedAvg 的数据划分。支持原 pathological(shards) 与 Dirichlet 两种方式。

    Args:
        root (str): 原始数据下载路径
        path (str): 子数据集保存路径
        num_clients (int): 客户端数量
        shards (int): 使用 'shards' 划分时的份数
        enhancer (nn.Module): 增强器（可选）
        partition (str): 'shards' 或 'dirichlet'
        alpha (float): Dirichlet 的 alpha，越大越接近 IID
    """

    def __init__(
        self,
        root,
        path,
        num_clients=100,
        shards=200,
        download=True,
        preprocess=False,
        enhancer: nn.Module = None,
        partition: str = "shards",
        alpha: float = 10.0,
    ) -> None:
        self.root = os.path.expanduser(root)
        self.path = path
        self.num_clients = num_clients
        self.shards = shards
        self.enhancer = enhancer
        self.partition = partition.lower()
        self.alpha = alpha
        if preprocess:
            self.preprocess(download)

    def preprocess(self, download=True):
        self.download = download

        os.makedirs(self.path, exist_ok=True)
        os.makedirs(os.path.join(self.path, "train"), exist_ok=True)
        os.makedirs(os.path.join(self.path, "var"), exist_ok=True)
        os.makedirs(os.path.join(self.path, "test"), exist_ok=True)

        # train
        mnist = torchvision.datasets.MNIST(
            self.root,
            train=True,
            download=self.download,
            transform=transforms.ToTensor(),
        )

        if self.partition == "dirichlet":
            labels_np = mnist.targets.numpy() if hasattr(mnist.targets, "numpy") else np.array(mnist.targets)
            data_indices = dirichlet_slicing(
                labels_np, self.num_clients, alpha=self.alpha, seed=42
            )
        else:
            data_indices = noniid_slicing(mnist, self.num_clients, self.shards)

        samples, labels = [], []
        for x, y in mnist:
            samples.append(x)
            labels.append(y)

        for cid, indices in data_indices.items():
            data, label = [], []
            for idx in indices:
                x, y = samples[idx], labels[idx]
                data.append(x)
                label.append(y)
            dataset = BaseDataset(data, label)
            torch.save(dataset, os.path.join(self.path, "train", f"data{cid}.pkl"))

        # test
        mnist_test = torchvision.datasets.MNIST(
            self.root,
            train=False,
            download=self.download,
            transform=transforms.ToTensor(),
        )
        test_samples, test_labels = [], []
        for x, y in mnist_test:
            test_samples.append(x)
            test_labels.append(y)
        test_dataset = BaseDataset(test_samples, test_labels)
        torch.save(test_dataset, os.path.join(self.path, "test", "test.pkl"))

    def get_dataset(self, id=None, type="train"):
        """Load subdataset for client with client ID ``cid`` from local file."""
        if type == "train":
            dataset = torch.load(os.path.join(self.path, type, f"data{id}.pkl"))
        else:
            dataset = torch.load(os.path.join(self.path, "test", "test.pkl"))
        return dataset


    def get_dataloader(self, id=None, batch_size=None, type="train",
                    shuffle=None, generator: torch.Generator | None = None):
        dataset = self.get_dataset(id, type)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type == "train")
        return DataLoader(dataset, batch_size=batch_size,
                        shuffle=shuffle, generator=generator,
                        num_workers=0, pin_memory=False)

    def get_enhanced_dataloader(self, id=None, batch_size=None, type="train",
                                shuffle=None, generator: torch.Generator | None = None):
        if self.enhancer is None:
            raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
        dataset = self.get_dataset(id, type)
        batch_size = len(dataset) if batch_size is None else batch_size
        data_enh = EnhancedDataset(dataset, self.enhancer)
        if shuffle is None:
            shuffle = (type == "train")
        return DataLoader(data_enh, batch_size=batch_size,
                        shuffle=shuffle, generator=generator,
                        num_workers=0, pin_memory=False)
    

class PathologicalMNIST_v1(FedDataset):
    def __init__(
        self,
        root,
        path,
        num_clients=100,
        shards=200,
        download=True,
        preprocess=False,
        enhancer: nn.Module = None,
        partition: str = "dirichlet",
        alpha: float = 10.0,

        global_frac: float = 0.2,
        personal_expand: float = 2.0,
        personal_min: int | None = None,
        extras_replace: bool = True,
        balance_extras: bool = False,
    ):
        self.root = os.path.expanduser(root)
        self.path = path
        self.num_clients = num_clients
        self.shards = shards
        self.enhancer = enhancer
        self.partition = partition.lower()
        self.alpha = alpha

        self.global_frac = float(global_frac)
        self.personal_expand = float(personal_expand)
        self.personal_min = None if personal_min is None else int(personal_min)
        self.extras_replace = bool(extras_replace)
        self.balance_extras = bool(balance_extras)

        if preprocess:
            self.preprocess(download)

    def preprocess(self, download=True):
        self.download = download

        os.makedirs(self.path, exist_ok=True)
        os.makedirs(os.path.join(self.path, "train_global"), exist_ok=True)
        os.makedirs(os.path.join(self.path, "train_personal"), exist_ok=True)
        os.makedirs(os.path.join(self.path, "test"), exist_ok=True)
        MNIST_MEAN = (0.1307,)
        MNIST_STD  = (0.3081,)

        tf_train = transforms.Compose([
            transforms.Resize(32),
            transforms.Grayscale(num_output_channels=1),
            
            # 关键：增加颜色抖动
            transforms.ColorJitter(
                brightness=0.2,  # 亮度变化
                contrast=0.2,    # 对比度变化
                saturation=0.1,  # 饱和度变化
            ),
            
            transforms.RandomAffine(
                degrees=15,      # 增加旋转角度
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),  # 增加缩放
            ),
            
            transforms.ToTensor(),
            
            # 关键：使用ImageNet标准化，和预训练权重匹配
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ])

        tf_test = transforms.Compose([
            transforms.Resize(32),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),  # 保持一致
        ])



        mnist_train = torchvision.datasets.MNIST(
            self.root, train=True, download=self.download, transform=tf_train
        )
        mnist_test = torchvision.datasets.MNIST(
            self.root, train=False, download=self.download, transform=tf_test
        )

        # ===== 2) 非 IID 划分 =====
        labels_np = np.array(mnist_train.targets)

        if self.partition == "dirichlet":
            train_indices = dirichlet_slicing(
                labels_np, self.num_clients, alpha=self.alpha, seed=42
            )
        else:
            train_indices = noniid_slicing(mnist_train, self.num_clients, self.shards)
        train_samples = [x for x, _ in mnist_train]
        train_labels = mnist_train.targets.tolist()
        all_indices = np.arange(len(train_labels))

        # ===== 3) 构建个性化训练集 =====
        for cid, indices in train_indices.items():
            indices = np.array(indices, dtype=int)

            data_p, label_p = [], []
            for idx in indices:
                data_p.append(train_samples[idx])
                label_p.append(train_labels[idx])

            base_sz = len(indices)
            target_sz = int(self.personal_expand * base_sz)
            if self.personal_min is not None:
                target_sz = max(target_sz, self.personal_min)

            num_extra = max(0, target_sz - base_sz)

            if num_extra > 0:
                if self.balance_extras:
                    n_classes = len(np.unique(train_labels))
                    per_class = num_extra // n_classes
                    remainder = num_extra - per_class * n_classes
                    extras = []

                    for c in range(n_classes):
                        pool = np.where(labels_np == c)[0]
                        if len(pool) == 0 or per_class == 0:
                            continue
                        if self.extras_replace:
                            picked = np.random.choice(pool, per_class, replace=True)
                        else:
                            avail = np.setdiff1d(pool, indices)
                            picked = np.random.choice(
                                avail if len(avail) else pool,
                                per_class,
                                replace=len(avail) < per_class,
                            )
                        extras.extend(picked.tolist())

                    if remainder > 0:
                        extras.extend(
                            np.random.choice(all_indices, remainder, replace=True).tolist()
                        )

                    extras = np.array(extras, dtype=int)
                else:
                    pool = all_indices if self.extras_replace else np.setdiff1d(all_indices, indices)
                    extras = np.random.choice(pool, num_extra, replace=len(pool) < num_extra)

                for idx in extras:
                    data_p.append(train_samples[int(idx)])
                    label_p.append(train_labels[int(idx)])

            personal_ds = BaseDataset(data_p, label_p)
            torch.save(personal_ds, os.path.join(self.path, "train_personal", f"data{cid}.pkl"))

            # ===== 4) 全局小集 =====
            n_personal = len(personal_ds)
            n_sel = max(1, int(self.global_frac * n_personal))
            sel_idx = np.random.choice(n_personal, n_sel, replace=False)

            data_g = [personal_ds[i][0] for i in sel_idx]
            label_g = [personal_ds[i][1] for i in sel_idx]

            torch.save(
                BaseDataset(data_g, label_g),
                os.path.join(self.path, "train_global", f"data{cid}.pkl"),
            )

        # ===== 5) 测试集 =====
        test_samples = [x for x, _ in mnist_test]
        test_labels = np.array(mnist_test.targets)

        test_indices = dirichlet_slicing(
            test_labels, self.num_clients, alpha=self.alpha, seed=43
        )

        for cid, indices in test_indices.items():
            data_t = [test_samples[i] for i in indices]
            label_t = [int(test_labels[i]) for i in indices]
            torch.save(
                BaseDataset(data_t, label_t),
                os.path.join(self.path, "test", f"data{cid}.pkl"),
            )

        torch.save(
            BaseDataset(test_samples, test_labels.tolist()),
            os.path.join(self.path, "global_test.pkl"),
        )
    
    def get_dataset(self, id=None, type="train_global"):
        """获取数据集：默认返回全局训练小集；个性化用 train_personal。"""
        if type == "train_global":
            return torch.load(os.path.join(self.path, "train_global", f"data{id}.pkl"), weights_only=False)
        elif type == "train_personal":
            return torch.load(os.path.join(self.path, "train_personal", f"data{id}.pkl"), weights_only=False)
        elif type == "test":
            return torch.load(os.path.join(self.path, "test", f"data{id}.pkl"), weights_only=False)
        elif type == "global_test":
            return torch.load(os.path.join(self.path, "global_test.pkl"), weights_only=False)
        else:
            raise ValueError(f"未知的数据集类型: {type}")

    def get_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        dataset = self.get_dataset(id, type)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

    def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        if self.enhancer is None:
            raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
        dataset = self.get_dataset(id, type)
        data_enh = EnhancedDataset(dataset, self.enhancer)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(data_enh, batch_size=batch_size, shuffle=shuffle, generator=generator)






# 分布式微调与本地个性化模型使用不同的数据集
class PathologicalCIFAR10(FedDataset):
    def __init__(
        self,
        root,
        path,
        num_clients=100,
        shards=200,
        download=True,
        preprocess=False,
        enhancer: nn.Module = None,
        partition: str = "dirichlet",
        alpha: float = 10.0,
        # 新增：个性化配置
        personal_frac: float = 0.9,
        personal_strategy: str = "global",  # "global" or "expand_own"
        seed: int = 42,
    ) -> None:
        self.root = os.path.expanduser(root)
        self.path = path
        self.num_clients = num_clients
        self.shards = shards
        self.enhancer = enhancer
        self.partition = partition.lower()
        self.alpha = alpha
        self.personal_frac = float(personal_frac)
        self.personal_strategy = personal_strategy.lower()
        self.seed = seed
        if preprocess:
            self.preprocess(download)

    def preprocess(self, download=True):
        self.download = download
        g = np.random.default_rng(self.seed)

        # --- 路径 ---
        os.makedirs(self.path, exist_ok=True)
        for sub in ["train_fed", "adapt", "test_client"]:
            os.makedirs(os.path.join(self.path, sub), exist_ok=True)

        # --- 数据 & 变换 ---
        tf_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ])
        tf_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
        ])

        cifar_train = torchvision.datasets.CIFAR10(self.root, train=True,
                                                   download=self.download, transform=tf_train)
        cifar_test  = torchvision.datasets.CIFAR10(self.root, train=False,
                                                   download=self.download, transform=tf_test)

        # --- 统一缓存“样本张量”和“标签” ---
        train_samples = [x for x, _ in cifar_train]        # list[Tensor]
        train_labels  = np.array(cifar_train.targets)      # (50000,)
        test_samples  = [x for x, _ in cifar_test]
        test_labels   = np.array(cifar_test.targets)

        all_train_idx = np.arange(len(train_labels))

        # --- 1) 联邦训练划分（非IID/Dirichlet 或 shards） ---
        if self.partition == "dirichlet":
            train_fed_indices = dirichlet_slicing(train_labels, self.num_clients,
                                                  alpha=self.alpha, seed=self.seed)
        else:
            train_fed_indices = noniid_slicing(cifar_train, self.num_clients, self.shards)

        # 保存联邦训练子集
        for cid, idxs in train_fed_indices.items():
            data = [train_samples[i] for i in idxs]
            label = [int(train_labels[i]) for i in idxs]
            torch.save(BaseDataset(data, label),
                       os.path.join(self.path, "train_fed", f"data{cid}.pkl"))

        # --- 2) 每客户端本地测试集（个性化评估） ---
        test_indices = dirichlet_slicing(test_labels, self.num_clients, alpha=self.alpha, seed=self.seed+1)
        for cid, idxs in test_indices.items():
            data = [test_samples[i] for i in idxs]
            label = [int(test_labels[i]) for i in idxs]
            torch.save(BaseDataset(data, label),
                       os.path.join(self.path, "test_client", f"data{cid}.pkl"))

        # --- 3) 全局测试集（统一评估） ---
        torch.save(BaseDataset(test_samples, test_labels.tolist()),
                   os.path.join(self.path, "global_test.pkl"))

        # --- 4) 个性化适配集（adapt）：给每个客户端“几乎全部”的训练数据 ---
        # 目标大小
        target_adapt_size = int(self.personal_frac * len(all_train_idx))
        if target_adapt_size < 1:
            raise ValueError("personal_frac 太小了；建议 0.8~0.95。")

        # 为了避免把“全局测试”混入个性化适配集，我们只从训练集里采样
        for cid in range(self.num_clients):
            if self.personal_strategy == "expand_own":
                # 先拿该客户端的联邦子集，再从剩余训练集中补齐到 target_adapt_size
                own = np.array(sorted(list(train_fed_indices[cid])))
                remain = np.setdiff1d(all_train_idx, own, assume_unique=True)
                need = max(0, target_adapt_size - len(own))
                extra = g.choice(remain, size=need, replace=False) if need > 0 else np.array([], dtype=int)
                idxs = np.concatenate([own, extra])
            else:
                # "global"：直接从全体训练集均匀抽样，形成更“大”的本地适配集 
                idxs = g.choice(all_train_idx, size=target_adapt_size, replace=False)

            data = [train_samples[i] for i in idxs]
            label = [int(train_labels[i]) for i in idxs]
            torch.save(BaseDataset(data, label),
                       os.path.join(self.path, "adapt", f"data{cid}.pkl"))

    # -------- 取数接口 --------
    def get_dataset(self, id=None, type="train_fed"):
        tp = type.lower()
        if tp == "train_fed":
            return torch.load(os.path.join(self.path, "train_fed", f"data{id}.pkl"), weights_only=False)
        elif tp == "adapt":
            return torch.load(os.path.join(self.path, "adapt", f"data{id}.pkl"), weights_only=False)
        elif tp == "test_client":
            return torch.load(os.path.join(self.path, "test_client", f"data{id}.pkl"), weights_only=False)
        elif tp == "global_test":
            return torch.load(os.path.join(self.path, "global_test.pkl"), weights_only=False)
        else:
            raise ValueError(f"未知的数据集类型: {type}")
    
    def get_dataloader(self, id=None, batch_size=None, type="train_fed",
                   shuffle=None, generator=None, sampler=None, drop_last=False):
        dataset = self.get_dataset(id, type)
        batch_size = len(dataset) if batch_size is None else batch_size
        if sampler is not None:
            shuffle = False  # 有 sampler 时必须关闭 shuffle
        elif shuffle is None:
            shuffle = (type in ["train_fed", "adapt"])
        return DataLoader(dataset, batch_size=batch_size,
                        shuffle=shuffle, sampler=sampler,
                        drop_last=drop_last, generator=generator)

    def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_fed",
                                shuffle=None, generator=None, sampler=None, drop_last=False):
        if self.enhancer is None:
            raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
        dataset = self.get_dataset(id, type)
        data_enh = EnhancedDataset(dataset, self.enhancer)
        batch_size = len(dataset) if batch_size is None else batch_size
        if sampler is not None:
            shuffle = False
        elif shuffle is None:
            shuffle = (type in ["train_fed", "adapt"])
        return DataLoader(data_enh, batch_size=batch_size,
                        shuffle=shuffle, sampler=sampler,
                        drop_last=drop_last, generator=generator)


    # def get_dataloader(self, id=None, batch_size=None, type="train_fed", shuffle=None, generator=None):
    #     dataset = self.get_dataset(id, type)
    #     batch_size = len(dataset) if batch_size is None else batch_size
    #     if shuffle is None:
    #         shuffle = (type in ["train_fed", "adapt"])
    #     return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

    # def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_fed", shuffle=None, generator=None):
    #     if self.enhancer is None:
    #         raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
    #     dataset = self.get_dataset(id, type)
    #     data_enh = EnhancedDataset(dataset, self.enhancer)
    #     batch_size = len(dataset) if batch_size is None else batch_size
    #     if shuffle is None:
    #         shuffle = (type in ["train_fed", "adapt"])
    #     return DataLoader(data_enh, batch_size=batch_size, shuffle=shuffle, generator=generator)

# class PathologicalCIFAR10_v1(FedDataset):
#     def __init__(
#         self,
#         root,
#         path,
#         num_clients=100,
#         shards=200,
#         download=True,
#         preprocess=False,
#         enhancer: nn.Module = None,
#         partition: str = "dirichlet",
#         alpha: float = 10.0,
#         # 全局训练只取“本次划分的个性化训练集”的更小比例
#         global_frac: float = 0.2,
#     ) -> None:
#         self.root = os.path.expanduser(root)
#         self.path = path
#         self.num_clients = num_clients
#         self.shards = shards
#         self.enhancer = enhancer
#         self.partition = partition.lower()
#         self.alpha = alpha
#         self.global_frac = float(global_frac)
#         if preprocess:
#             self.preprocess(download)

#     def preprocess(self, download=True):
#         self.download = download

#         os.makedirs(self.path, exist_ok=True)
#         os.makedirs(os.path.join(self.path, "train_global"), exist_ok=True)    # 全局小集
#         os.makedirs(os.path.join(self.path, "train_personal"), exist_ok=True)  # 个性化大集（原“均分/扩充”思路）
#         os.makedirs(os.path.join(self.path, "test"), exist_ok=True)

#         # --- 加载原始数据 ---
#         trans_train = transforms.Compose([
#             transforms.RandomCrop(32, padding=4),
#             transforms.RandomHorizontalFlip(),
#             transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
#             transforms.ToTensor(),
#             transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
#         ])
#         trans_test = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
#         ])
#         cifar_train = torchvision.datasets.CIFAR10(
#             self.root, train=True, download=self.download, transform=trans_train
#         )
#         cifar_test = torchvision.datasets.CIFAR10(
#             self.root, train=False, download=self.download, transform=trans_test
#         )

#         # --- 1) 划分客户端训练索引（非IID/Dirichlet 或 shards） ---
#         if self.partition == "dirichlet":
#             train_labels_np = np.array(cifar_train.targets)
#             train_indices = dirichlet_slicing(train_labels_np, self.num_clients, alpha=self.alpha, seed=42)
#         else:
#             train_indices = noniid_slicing(cifar_train, self.num_clients, self.shards)

#         # 缓存样本与标签（注意：你当前实现是把张量落盘，这里保持一致）
#         train_samples = [x for x, _ in cifar_train]
#         train_labels_list = cifar_train.targets
#         all_indices = np.arange(len(train_labels_list))

#         # --- 2) 为每个客户端先构建“个性化训练集”（大集：本端切片 + 等量全局均匀抽样） ---
#         for cid, indices in train_indices.items():
#             indices = np.array(indices, dtype=int)

#             # 2a) 先收集本端切片
#             data_p, label_p = [], []
#             for idx in indices:
#                 data_p.append(train_samples[idx])
#                 label_p.append(train_labels_list[idx])

#             # 2b) 再从剩余样本里抽取“等量”补齐
#             available = np.setdiff1d(all_indices, indices, assume_unique=False)
#             num_extra = len(indices)
#             if num_extra > 0 and len(available) > 0:
#                 num_extra = min(num_extra, len(available))
#                 extra = np.random.choice(available, size=num_extra, replace=False)
#                 for idx in extra:
#                     data_p.append(train_samples[idx])
#                     label_p.append(train_labels_list[idx])

#             # 保存个性化训练集
#             personal_ds = BaseDataset(data_p, label_p)
#             torch.save(personal_ds, os.path.join(self.path, "train_personal", f"data{cid}.pkl"))

#             # --- 3) 全局训练集：从“本次生成的个性化训练集”里按比例抽取（global_frac） ---
#             n_personal = len(personal_ds)
#             n_sel = max(1, int(self.global_frac * n_personal))
#             sel_idx = np.random.choice(n_personal, size=n_sel, replace=False)

#             data_g = [personal_ds[i][0] for i in sel_idx]
#             label_g = [personal_ds[i][1] for i in sel_idx]
#             torch.save(BaseDataset(data_g, label_g),
#                        os.path.join(self.path, "train_global", f"data{cid}.pkl"))

#         # --- 4) 客户端测试集（个性化评估）---
#         test_samples = [x for x, _ in cifar_test]
#         test_labels_np = np.array(cifar_test.targets)
#         test_indices = dirichlet_slicing(test_labels_np, self.num_clients, alpha=self.alpha, seed=43)
#         for cid, indices in test_indices.items():
#             data_t, label_t = [], []
#             for idx in indices:
#                 data_t.append(test_samples[idx])
#                 label_t.append(int(test_labels_np[idx]))
#             torch.save(BaseDataset(data_t, label_t),
#                        os.path.join(self.path, "test", f"data{cid}.pkl"))

#         # --- 5) 全局测试集（统一评估） ---
#         global_test_dataset = BaseDataset(test_samples, test_labels_np.tolist())
#         torch.save(global_test_dataset, os.path.join(self.path, "global_test.pkl"))

#     def get_dataset(self, id=None, type="train_global"):
#         """获取数据集：默认返回全局训练小集；个性化用 train_personal。"""
#         if type == "train_global":
#             return torch.load(os.path.join(self.path, "train_global", f"data{id}.pkl"), weights_only=False)
#         elif type == "train_personal":
#             return torch.load(os.path.join(self.path, "train_personal", f"data{id}.pkl"), weights_only=False)
#         elif type == "test":
#             return torch.load(os.path.join(self.path, "test", f"data{id}.pkl"), weights_only=False)
#         elif type == "global_test":
#             return torch.load(os.path.join(self.path, "global_test.pkl"), weights_only=False)
#         else:
#             raise ValueError(f"未知的数据集类型: {type}")

#     def get_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
#         dataset = self.get_dataset(id, type)
#         batch_size = len(dataset) if batch_size is None else batch_size
#         if shuffle is None:
#             shuffle = (type in ["train_global", "train_personal"])
#         return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

#     def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
#         if self.enhancer is None:
#             raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
#         dataset = self.get_dataset(id, type)
#         data_enh = EnhancedDataset(dataset, self.enhancer)
#         batch_size = len(dataset) if batch_size is None else batch_size
#         if shuffle is None:
#             shuffle = (type in ["train_global", "train_personal"])
#         return DataLoader(data_enh, batch_size=batch_size, shuffle=shuffle, generator=generator)


class PathologicalCIFAR10_v1(FedDataset):
    def __init__(
        self,
        root,
        path,
        num_clients=100,
        shards=200,
        download=True,
        preprocess=False,
        enhancer: nn.Module = None,
        partition: str = "dirichlet",
        alpha: float = 10.0,
        # 全局训练只取“本次划分的个性化训练集”的更小比例
        global_frac: float = 0.2,
        # ===== 新增（最小改动）：控制“个性化训练集”规模与抽样策略 =====
        personal_expand: float = 2.0,     # 个性化目标规模≈ personal_expand × 本端切片
        personal_min: int | None = None,  # 若设定，则每端至少多少样本（优先级高于 expand）
        extras_replace: bool = True,      # 额外补齐是否允许“放回抽样”（可明显放大，但可能重复）
        balance_extras: bool = False,     # 额外样本是否按类别均衡补齐（建议 Dirichlet 很偏时开启）
    ) -> None:
        self.root = os.path.expanduser(root)
        self.path = path
        self.num_clients = num_clients
        self.shards = shards
        self.enhancer = enhancer
        self.partition = partition.lower()
        self.alpha = alpha
        self.global_frac = float(global_frac)

        RUN_ID = os.environ.get("RUN_ID", "run1")
        self.path = os.path.join(path, RUN_ID)   # 每个进程独立目录
        os.makedirs(self.path, exist_ok=True)

        # 新增策略参数
        self.personal_expand = float(personal_expand)
        self.personal_min = None if personal_min is None else int(personal_min)
        self.extras_replace = bool(extras_replace)
        self.balance_extras = bool(balance_extras)

        if preprocess:
            self.preprocess(download)

    def preprocess(self, download=True):
        self.download = download

        os.makedirs(self.path, exist_ok=True)
        os.makedirs(os.path.join(self.path, "train_global"), exist_ok=True)    # 全局小集
        os.makedirs(os.path.join(self.path, "train_personal"), exist_ok=True)  # 个性化大集
        os.makedirs(os.path.join(self.path, "test"), exist_ok=True)

        # --- 加载原始数据 ---
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        trans_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        cifar_train = torchvision.datasets.CIFAR10(
            self.root, train=True, download=self.download, transform=trans_train
        )
        cifar_test = torchvision.datasets.CIFAR10(
            self.root, train=False, download=self.download, transform=trans_test
        )

        # --- 1) 划分客户端训练索引（非IID/Dirichlet 或 shards） ---
        if self.partition == "dirichlet":
            train_labels_np = np.array(cifar_train.targets)
            train_indices = dirichlet_slicing(train_labels_np, self.num_clients, alpha=self.alpha, seed=42)
        else:
            train_indices = noniid_slicing(cifar_train, self.num_clients, self.shards)

        # 缓存样本与标签（保持与你当前实现一致：把张量落盘）
        train_samples = [x for x, _ in cifar_train]
        train_labels_list = cifar_train.targets
        all_indices = np.arange(len(train_labels_list))

        # ===== 新增：类别→全局索引表（用于均衡抽样） =====
        labels_np_all = np.array(train_labels_list)
        class_to_indices = {c: np.where(labels_np_all == c)[0] for c in np.unique(labels_np_all)}

        # --- 2) 为每个客户端构建“个性化训练集”（按目标规模补齐） ---
        for cid, indices in train_indices.items():
            indices = np.array(indices, dtype=int)

            # 2a) 先收集本端切片
            data_p, label_p = [], []
            for idx in indices:
                data_p.append(train_samples[idx])
                label_p.append(train_labels_list[idx])

            base_sz = len(indices)

            # ===== 新增：计算目标个性化规模 =====
            target_sz = int(self.personal_expand * base_sz)
            if self.personal_min is not None:
                target_sz = max(target_sz, self.personal_min)

            # 与原逻辑不同：不再“等量补齐”，而是“补到目标规模”
            num_extra = max(0, target_sz - base_sz)
            if num_extra > 0:
                if self.balance_extras:
                    # —— 按类别均衡抽样（更稳的类别覆盖）
                    n_classes = len(class_to_indices)
                    per_class = num_extra // n_classes
                    remainder = num_extra - per_class * n_classes
                    extras = []

                    # 先每类拿 per_class 个
                    for c, pool in class_to_indices.items():
                        take = per_class
                        if take <= 0:
                            continue
                        if self.extras_replace:
                            picked = np.random.choice(pool, size=take, replace=True)
                        else:
                            available_c = np.setdiff1d(pool, indices, assume_unique=False)
                            if len(available_c) == 0:
                                picked = np.random.choice(pool, size=take, replace=True)  # 兜底
                            else:
                                take = min(take, len(available_c))
                                picked = np.random.choice(available_c, size=take, replace=False)
                        extras.extend(picked.tolist())

                    # 再把余数随机分配给若干类
                    if remainder > 0:
                        cand_classes = np.random.choice(list(class_to_indices.keys()), size=remainder, replace=True)
                        for c in cand_classes:
                            pool = class_to_indices[c]
                            if self.extras_replace:
                                picked = np.random.choice(pool, size=1, replace=True)
                            else:
                                available_c = np.setdiff1d(pool, indices, assume_unique=False)
                                if len(available_c) == 0:
                                    picked = np.random.choice(pool, size=1, replace=True)
                                else:
                                    picked = np.random.choice(available_c, size=1, replace=False)
                            extras.append(int(picked[0]))

                    extras = np.array(extras, dtype=int)

                else:
                    # —— 简单快速抽样（不关心类别均衡）
                    if self.extras_replace:
                        pool = all_indices
                        replace = True
                    else:
                        pool = np.setdiff1d(all_indices, indices, assume_unique=False)
                        replace = (len(pool) < num_extra)  # 池子不够就退化为放回，避免报错
                    extras = np.random.choice(pool, size=num_extra, replace=replace)

                # 追加额外样本
                for idx in extras:
                    data_p.append(train_samples[int(idx)])
                    label_p.append(train_labels_list[int(idx)])

            # 保存个性化训练集（规模≈ target_sz）
            personal_ds = BaseDataset(data_p, label_p)
            torch.save(personal_ds, os.path.join(self.path, "train_personal", f"data{cid}.pkl"))

            # --- 3) 全局训练小集：仍从“个性化集”按比例抽取（global_frac） ---
            n_personal = len(personal_ds)
            n_sel = max(1, int(self.global_frac * n_personal))
            sel_idx = np.random.choice(n_personal, size=n_sel, replace=False)

            data_g = [personal_ds[i][0] for i in sel_idx]
            label_g = [personal_ds[i][1] for i in sel_idx]
            torch.save(BaseDataset(data_g, label_g),
                       os.path.join(self.path, "train_global", f"data{cid}.pkl"))

        # --- 4) 客户端测试集（个性化评估）---
        test_samples = [x for x, _ in cifar_test]
        test_labels_np = np.array(cifar_test.targets)
        test_indices = dirichlet_slicing(test_labels_np, self.num_clients, alpha=self.alpha, seed=43)
        for cid, indices in test_indices.items():
            data_t, label_t = [], []
            for idx in indices:
                data_t.append(test_samples[idx])
                label_t.append(int(test_labels_np[idx]))
            torch.save(BaseDataset(data_t, label_t),
                       os.path.join(self.path, "test", f"data{cid}.pkl"))

        # --- 5) 全局测试集（统一评估） ---
        global_test_dataset = BaseDataset(test_samples, test_labels_np.tolist())
        torch.save(global_test_dataset, os.path.join(self.path, "global_test.pkl"))

    def get_dataset(self, id=None, type="train_global"):
        """获取数据集：默认返回全局训练小集；个性化用 train_personal。"""
        if type == "train_global":
            return torch.load(os.path.join(self.path, "train_global", f"data{id}.pkl"), weights_only=False)
        elif type == "train_personal":
            return torch.load(os.path.join(self.path, "train_personal", f"data{id}.pkl"), weights_only=False)
        elif type == "test":
            return torch.load(os.path.join(self.path, "test", f"data{id}.pkl"), weights_only=False)
        elif type == "global_test":
            return torch.load(os.path.join(self.path, "global_test.pkl"), weights_only=False)
        else:
            raise ValueError(f"未知的数据集类型: {type}")

    def get_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        dataset = self.get_dataset(id, type)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

    def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        if self.enhancer is None:
            raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
        dataset = self.get_dataset(id, type)
        data_enh = EnhancedDataset(dataset, self.enhancer)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(data_enh, batch_size=batch_size, shuffle=shuffle, generator=generator)



# class PathologicalCIFAR10(FedDataset):
#     def __init__(
#         self,
#         root,
#         path,
#         num_clients=100,
#         shards=200,
#         download=True,
#         preprocess=False,
#         enhancer: nn.Module = None,
#         partition: str = "dirichlet",
#         alpha: float = 10.0,
#     ) -> None:
#         self.root = os.path.expanduser(root)
#         self.path = path
#         self.num_clients = num_clients
#         self.shards = shards
#         self.enhancer = enhancer
#         self.partition = partition.lower()
#         self.alpha = alpha
#         if preprocess:
#             self.preprocess(download)

#     def preprocess(self, download=True):
#         self.download = download

#         os.makedirs(self.path, exist_ok=True)
#         os.makedirs(os.path.join(self.path, "train"), exist_ok=True)
#         os.makedirs(os.path.join(self.path, "test"), exist_ok=True)

#         # 加载原始数据

#         trans_train = transforms.Compose([
#             transforms.RandomCrop(32, padding=4),          # CIFAR-10 32x32 随机裁剪
#             transforms.RandomHorizontalFlip(),             # 随机水平翻转
#             transforms.ColorJitter(brightness=0.2,        # 亮度
#                                 contrast=0.2,          # 对比度
#                                 saturation=0.2,       # 饱和度
#                                 hue=0.1),             # 色调
#             transforms.ToTensor(),                         # 转为 Tensor
#             transforms.Normalize((0.4914, 0.4822, 0.4465), # CIFAR-10 均值
#                                 (0.247, 0.243, 0.261))   # CIFAR-10 标准差
#                  ])

#         # 测试集只做归一化，不做增强
#         trans_test = transforms.Compose([
#             transforms.ToTensor(),
#             transforms.Normalize((0.4914, 0.4822, 0.4465), # CIFAR-10 均值
#                                 (0.247, 0.243, 0.261))   # CIFAR-10 标准差
#         ])
#         cifar_train = torchvision.datasets.CIFAR10(
#             self.root, train=True, download=self.download, transform=trans_train
#         )
#         cifar_test = torchvision.datasets.CIFAR10(
#             self.root, train=False, download=self.download, transform=trans_test
#         )

#         # 1. 划分客户端训练集
#         if self.partition == "dirichlet":
#             train_labels = np.array(cifar_train.targets)
#             train_indices = dirichlet_slicing(train_labels, self.num_clients, alpha=self.alpha, seed=42)
#         else:
#             train_indices = noniid_slicing(cifar_train, self.num_clients, self.shards)

#         # 保存客户端训练集
#         train_samples = [x for x, _ in cifar_train]
#         train_labels_list = cifar_train.targets
#         for cid, indices in train_indices.items():
#             data, label = [], []
#             for idx in indices:
#                 data.append(train_samples[idx])
#                 label.append(train_labels_list[idx])
#             dataset = BaseDataset(data, label)
#             num_extra = len(indices)
#             all_indices = np.arange(len(train_labels_list))
#             available = np.setdiff1d(all_indices, indices)  
#             extra_indices = np.random.choice(available, size=num_extra, replace=False)
#             for idx in extra_indices:
#                 data.append(train_samples[idx])
#                 label.append(train_labels_list[idx])
#             dataset = BaseDataset(data, label)  
        
#             torch.save(dataset, os.path.join(self.path, "train", f"data{cid}.pkl"))

#         # 2. 划分客户端测试集（个性化评估用）
#         test_samples = [x for x, _ in cifar_test]
#         test_labels = np.array(cifar_test.targets)
#         test_indices = dirichlet_slicing(test_labels, self.num_clients, alpha=self.alpha, seed=43)
        
#         for cid, indices in test_indices.items():
#             data, label = [], []
#             for idx in indices:
#                 data.append(test_samples[idx])
#                 label.append(test_labels[idx])
#             dataset = BaseDataset(data, label)
#             torch.save(dataset, os.path.join(self.path, "test", f"data{cid}.pkl"))

#         # 3. 保存全局测试集（全局模型评估用）
#         global_test_dataset = BaseDataset(test_samples, test_labels)
#         torch.save(global_test_dataset, os.path.join(self.path, "global_test.pkl"))

#     def get_dataset(self, id=None, type="train"):
#         """获取数据集"""
#         if type == "train":
#             # 客户端训练集
#             return torch.load(os.path.join(self.path, "train", f"data{id}.pkl"), weights_only=False)
#         elif type == "test":
#             # 客户端测试集（个性化评估）
#             return torch.load(os.path.join(self.path, "test", f"data{id}.pkl"), weights_only=False)
#         elif type == "global_test":
#             # 全局测试集（全局模型评估）
#             return torch.load(os.path.join(self.path, "global_test.pkl"), weights_only=False)
#         else:
#             raise ValueError(f"未知的数据集类型: {type}")

#     def get_dataloader(self, id=None, batch_size=None, type="train", shuffle=None, generator=None):
#         dataset = self.get_dataset(id, type)
#         batch_size = len(dataset) if batch_size is None else batch_size
#         if shuffle is None:
#             shuffle = (type == "train")
#         return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

#     def get_enhanced_dataloader(self, id=None, batch_size=None, type="train", shuffle=None, generator=None):
#         if self.enhancer is None:
#             raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
#         dataset = self.get_dataset(id, type)
#         batch_size = len(dataset) if batch_size is None else batch_size
#         data_enh = EnhancedDataset(dataset, self.enhancer)
#         if shuffle is None:
#             shuffle = (type == "train")
#         return DataLoader(data_enh, batch_size=batch_size, shuffle=shuffle, generator=generator)

# class PathologicalCIFAR10(FedDataset):
#     """FedAvg 的数据划分。支持原 pathological(shards) 与 Dirichlet 两种方式。

#     Args:
#         root (str): 原始数据下载路径
#         path (str): 子数据集保存路径
#         num_clients (int): 客户端数量
#         shards (int): 使用 'shards' 划分时的份数
#         enhancer (nn.Module): 增强器（可选）
#         partition (str): 'shards' 或 'dirichlet'
#         alpha (float): Dirichlet 的 alpha，越大越接近 IID
#     """

#     def __init__(
#         self,
#         root,
#         path,
#         num_clients=100,
#         shards=200,
#         download=True,
#         preprocess=False,
#         enhancer: nn.Module = None,
#         partition: str = "shards",
#         alpha: float = 10.0,
#     ) -> None:
#         self.root = os.path.expanduser(root)
#         self.path = path
#         self.num_clients = num_clients
#         self.shards = shards
#         self.enhancer = enhancer
#         self.partition = partition.lower()
#         self.alpha = alpha
#         if preprocess:
#             self.preprocess(download)

#     def preprocess(self, download=True):
#         self.download = download

#         os.makedirs(self.path, exist_ok=True)
#         os.makedirs(os.path.join(self.path, "train"), exist_ok=True)
#         os.makedirs(os.path.join(self.path, "var"), exist_ok=True)
#         os.makedirs(os.path.join(self.path, "test"), exist_ok=True)

#         # train
#         cifar = torchvision.datasets.CIFAR10(
#             self.root,
#             train=True,
#             download=self.download,
#             transform=transforms.ToTensor(),
#         )

#         if self.partition == "dirichlet":
#             labels_np = cifar.targets.numpy() if hasattr(cifar.targets, "numpy") else np.array(cifar.targets)
#             data_indices = dirichlet_slicing(
#                 labels_np, self.num_clients, alpha=self.alpha, seed=42
#             )
#         else:
#             data_indices = noniid_slicing(cifar, self.num_clients, self.shards)

#         samples, labels = [], []
#         for x, y in cifar:
#             samples.append(x)
#             labels.append(y)

#         for cid, indices in data_indices.items():
#             data, label = [], []
#             for idx in indices:
#                 x, y = samples[idx], labels[idx]
#                 data.append(x)
#                 label.append(y)
#             dataset = BaseDataset(data, label)
#             torch.save(dataset, os.path.join(self.path, "train", f"data{cid}.pkl"))

#         # test
#         cifar_test = torchvision.datasets.CIFAR10(
#             self.root,
#             train=False,
#             download=self.download,
#             transform=transforms.ToTensor(),
#         )
#         test_samples, test_labels = [], []
#         for x, y in cifar_test:
#             test_samples.append(x)
#             test_labels.append(y)
#         test_dataset = BaseDataset(test_samples, test_labels)
#         torch.save(test_dataset, os.path.join(self.path, "test", "test.pkl"))
#         global_test_dataset = BaseDataset(test_samples, test_labels)  # 完整测试集
#         torch.save(global_test_dataset, os.path.join(self.path, "global_test.pkl"))

#     def get_dataset(self, id=None, type="train"):
#         """Load subdataset for client with client ID ``cid`` from local file."""
#         if type == "train":
#             dataset = torch.load(os.path.join(self.path, type, f"data{id}.pkl"))
#         else:
#             dataset = torch.load(os.path.join(self.path, "test", "test.pkl"))
#         return dataset


#     def get_dataloader(self, id=None, batch_size=None, type="train",
#                     shuffle=None, generator: torch.Generator | None = None):
#         dataset = self.get_dataset(id, type)
#         batch_size = len(dataset) if batch_size is None else batch_size
#         if shuffle is None:
#             shuffle = (type == "train")
#         return DataLoader(dataset, batch_size=batch_size,
#                         shuffle=shuffle, generator=generator,
#                         num_workers=0, pin_memory=False)

#     def get_enhanced_dataloader(self, id=None, batch_size=None, type="train",
#                                 shuffle=None, generator: torch.Generator | None = None):
#         if self.enhancer is None:
#             raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
#         dataset = self.get_dataset(id, type)
#         batch_size = len(dataset) if batch_size is None else batch_size
#         data_enh = EnhancedDataset(dataset, self.enhancer)
#         if shuffle is None:
#             shuffle = (type == "train")
#         return DataLoader(data_enh, batch_size=batch_size,
#                         shuffle=shuffle, generator=generator,
#                         num_workers=0, pin_memory=False)


class PathologicalCIFAR100_v1(FedDataset):
    def __init__(
        self,
        root,
        path,
        num_clients=100,
        shards=200,
        download=True,
        preprocess=False,
        enhancer: nn.Module = None,
        partition: str = "dirichlet",
        alpha: float = 10.0,
        # 全局训练只取“本次划分的个性化训练集”的更小比例
        global_frac: float = 0.2,
        # ===== 新增（最小改动）：控制“个性化训练集”规模与抽样策略 =====
        personal_expand: float = 2.0,     # 个性化目标规模≈ personal_expand × 本端切片
        personal_min: int | None = None,  # 若设定，则每端至少多少样本（优先级高于 expand）
        extras_replace: bool = True,      # 额外补齐是否允许“放回抽样”（可明显放大，但可能重复）
        balance_extras: bool = False,     # 额外样本是否按类别均衡补齐（建议 Dirichlet 很偏时开启）
    ) -> None:
        self.root = os.path.expanduser(root)
        self.path = path
        self.num_clients = num_clients
        self.shards = shards
        self.enhancer = enhancer
        self.partition = partition.lower()
        self.alpha = alpha
        self.global_frac = float(global_frac)

        # 新增策略参数
        self.personal_expand = float(personal_expand)
        self.personal_min = None if personal_min is None else int(personal_min)
        self.extras_replace = bool(extras_replace)
        self.balance_extras = bool(balance_extras)

        if preprocess:
            self.preprocess(download)

    def preprocess(self, download=True):
        self.download = download

        os.makedirs(self.path, exist_ok=True)
        os.makedirs(os.path.join(self.path, "train_global"), exist_ok=True)    # 全局小集
        os.makedirs(os.path.join(self.path, "train_personal"), exist_ok=True)  # 个性化大集
        os.makedirs(os.path.join(self.path, "test"), exist_ok=True)

        # --- 加载原始数据 ---
        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        trans_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        cifar_train = torchvision.datasets.CIFAR100(
            self.root, train=True, download=self.download, transform=trans_train
        )
        cifar_test = torchvision.datasets.CIFAR100(
            self.root, train=False, download=self.download, transform=trans_test
        )

        # --- 1) 划分客户端训练索引（非IID/Dirichlet 或 shards） ---
        if self.partition == "dirichlet":
            train_labels_np = np.array(cifar_train.targets)
            train_indices = dirichlet_slicing(train_labels_np, self.num_clients, alpha=self.alpha, seed=42)
        else:
            train_indices = noniid_slicing(cifar_train, self.num_clients, self.shards)

        # 缓存样本与标签（保持与你当前实现一致：把张量落盘）
        train_samples = [x for x, _ in cifar_train]
        train_labels_list = cifar_train.targets
        all_indices = np.arange(len(train_labels_list))

        # ===== 新增：类别→全局索引表（用于均衡抽样） =====
        labels_np_all = np.array(train_labels_list)
        class_to_indices = {c: np.where(labels_np_all == c)[0] for c in np.unique(labels_np_all)}

        # --- 2) 为每个客户端构建“个性化训练集”（按目标规模补齐） ---
        for cid, indices in train_indices.items():
            indices = np.array(indices, dtype=int)

            # 2a) 先收集本端切片
            data_p, label_p = [], []
            for idx in indices:
                data_p.append(train_samples[idx])
                label_p.append(train_labels_list[idx])

            base_sz = len(indices)

            # ===== 新增：计算目标个性化规模 =====
            target_sz = int(self.personal_expand * base_sz)
            if self.personal_min is not None:
                target_sz = max(target_sz, self.personal_min)

            # 与原逻辑不同：不再“等量补齐”，而是“补到目标规模”
            num_extra = max(0, target_sz - base_sz)
            if num_extra > 0:
                if self.balance_extras:
                    # —— 按类别均衡抽样（更稳的类别覆盖）
                    n_classes = len(class_to_indices)
                    per_class = num_extra // n_classes
                    remainder = num_extra - per_class * n_classes
                    extras = []

                    # 先每类拿 per_class 个
                    for c, pool in class_to_indices.items():
                        take = per_class
                        if take <= 0:
                            continue
                        if self.extras_replace:
                            picked = np.random.choice(pool, size=take, replace=True)
                        else:
                            available_c = np.setdiff1d(pool, indices, assume_unique=False)
                            if len(available_c) == 0:
                                picked = np.random.choice(pool, size=take, replace=True)  # 兜底
                            else:
                                take = min(take, len(available_c))
                                picked = np.random.choice(available_c, size=take, replace=False)
                        extras.extend(picked.tolist())

                    # 再把余数随机分配给若干类
                    if remainder > 0:
                        cand_classes = np.random.choice(list(class_to_indices.keys()), size=remainder, replace=True)
                        for c in cand_classes:
                            pool = class_to_indices[c]
                            if self.extras_replace:
                                picked = np.random.choice(pool, size=1, replace=True)
                            else:
                                available_c = np.setdiff1d(pool, indices, assume_unique=False)
                                if len(available_c) == 0:
                                    picked = np.random.choice(pool, size=1, replace=True)
                                else:
                                    picked = np.random.choice(available_c, size=1, replace=False)
                            extras.append(int(picked[0]))

                    extras = np.array(extras, dtype=int)

                else:
                    # —— 简单快速抽样（不关心类别均衡）
                    if self.extras_replace:
                        pool = all_indices
                        replace = True
                    else:
                        pool = np.setdiff1d(all_indices, indices, assume_unique=False)
                        replace = (len(pool) < num_extra)  # 池子不够就退化为放回，避免报错
                    extras = np.random.choice(pool, size=num_extra, replace=replace)

                # 追加额外样本
                for idx in extras:
                    data_p.append(train_samples[int(idx)])
                    label_p.append(train_labels_list[int(idx)])

            # 保存个性化训练集（规模≈ target_sz）
            personal_ds = BaseDataset(data_p, label_p)
            torch.save(personal_ds, os.path.join(self.path, "train_personal", f"data{cid}.pkl"))

            # --- 3) 全局训练小集：仍从“个性化集”按比例抽取（global_frac） ---
            n_personal = len(personal_ds)
            n_sel = max(1, int(self.global_frac * n_personal))
            sel_idx = np.random.choice(n_personal, size=n_sel, replace=False)

            data_g = [personal_ds[i][0] for i in sel_idx]
            label_g = [personal_ds[i][1] for i in sel_idx]
            torch.save(BaseDataset(data_g, label_g),
                       os.path.join(self.path, "train_global", f"data{cid}.pkl"))

        # --- 4) 客户端测试集（个性化评估）---
        test_samples = [x for x, _ in cifar_test]
        test_labels_np = np.array(cifar_test.targets)
        test_indices = dirichlet_slicing(test_labels_np, self.num_clients, alpha=self.alpha, seed=43)
        for cid, indices in test_indices.items():
            data_t, label_t = [], []
            for idx in indices:
                data_t.append(test_samples[idx])
                label_t.append(int(test_labels_np[idx]))
            torch.save(BaseDataset(data_t, label_t),
                       os.path.join(self.path, "test", f"data{cid}.pkl"))

        # --- 5) 全局测试集（统一评估） ---
        global_test_dataset = BaseDataset(test_samples, test_labels_np.tolist())
        torch.save(global_test_dataset, os.path.join(self.path, "global_test.pkl"))

    def get_dataset(self, id=None, type="train_global"):
        """获取数据集：默认返回全局训练小集；个性化用 train_personal。"""
        if type == "train_global":
            return torch.load(os.path.join(self.path, "train_global", f"data{id}.pkl"), weights_only=False)
        elif type == "train_personal":
            return torch.load(os.path.join(self.path, "train_personal", f"data{id}.pkl"), weights_only=False)
        elif type == "test":
            return torch.load(os.path.join(self.path, "test", f"data{id}.pkl"), weights_only=False)
        elif type == "global_test":
            return torch.load(os.path.join(self.path, "global_test.pkl"), weights_only=False)
        else:
            raise ValueError(f"未知的数据集类型: {type}")

    def get_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        dataset = self.get_dataset(id, type)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

    def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        if self.enhancer is None:
            raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
        dataset = self.get_dataset(id, type)
        data_enh = EnhancedDataset(dataset, self.enhancer)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(data_enh, batch_size=batch_size, shuffle=shuffle, generator=generator)
    


class PathologicalImageNet32_v1(FedDataset):
    def __init__(
        self,
        root,
        path,
        num_clients=100,
        shards=200,
        download=True,
        preprocess=False,
        enhancer: nn.Module = None,
        partition: str = "dirichlet",
        alpha: float = 10.0,
        # 全局训练只取“本次划分的个性化训练集”的更小比例
        global_frac: float = 0.2,
        # ===== 新增（最小改动）：控制“个性化训练集”规模与抽样策略 =====
        personal_expand: float = 2.0,     # 个性化目标规模≈ personal_expand × 本端切片
        personal_min: int | None = None,  # 若设定，则每端至少多少样本（优先级高于 expand）
        extras_replace: bool = True,      # 额外补齐是否允许“放回抽样”（可明显放大，但可能重复）
        balance_extras: bool = False,     # 额外样本是否按类别均衡补齐（建议 Dirichlet 很偏时开启）
    ) -> None:
        self.root = os.path.expanduser(root)
        self.path = path
        self.num_clients = num_clients
        self.shards = shards
        self.enhancer = enhancer
        self.partition = partition.lower()
        self.alpha = alpha
        self.global_frac = float(global_frac)

        RUN_ID = os.environ.get("RUN_ID", "run1")
        self.path = os.path.join(path, RUN_ID)   # 每个进程独立目录
        os.makedirs(self.path, exist_ok=True)

        # 新增策略参数
        self.personal_expand = float(personal_expand)
        self.personal_min = None if personal_min is None else int(personal_min)
        self.extras_replace = bool(extras_replace)
        self.balance_extras = bool(balance_extras)

        if preprocess:
            self.preprocess(download)

    def preprocess(self, download=True):
        self.download = download

        os.makedirs(self.path, exist_ok=True)
        os.makedirs(os.path.join(self.path, "train_global"), exist_ok=True)    # 全局小集
        os.makedirs(os.path.join(self.path, "train_personal"), exist_ok=True)  # 个性化大集
        os.makedirs(os.path.join(self.path, "test"), exist_ok=True)

        # --- 加载原始数据 ---
        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std  = (0.229, 0.224, 0.225)

        trans_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])

        trans_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])

        train_root = "datasets/ImageNet32/train"
        test_root  = "datasets/ImageNet32/test"

        imagenet32_train = ImageFolder(
            root=train_root,
            transform=trans_train
        )

        imagenet32_test = ImageFolder(
            root=test_root,
            transform=trans_test)

        # --- 1) 划分客户端训练索引（非IID/Dirichlet 或 shards） ---
        if self.partition == "dirichlet":
            train_labels_np = np.array(imagenet32_train.targets)
            train_indices = dirichlet_slicing(train_labels_np, self.num_clients, alpha=self.alpha, seed=42)
        else:
            train_indices = noniid_slicing(imagenet32_train, self.num_clients, self.shards)

        # 缓存样本与标签（保持与你当前实现一致：把张量落盘）
        train_samples = [x for x, _ in imagenet32_train]
        train_labels_list = imagenet32_train.targets
        all_indices = np.arange(len(train_labels_list))

        # ===== 新增：类别→全局索引表（用于均衡抽样） =====
        labels_np_all = np.array(train_labels_list)
        class_to_indices = {c: np.where(labels_np_all == c)[0] for c in np.unique(labels_np_all)}

        # --- 2) 为每个客户端构建“个性化训练集”（按目标规模补齐） ---
        for cid, indices in train_indices.items():
            indices = np.array(indices, dtype=int)

            # 2a) 先收集本端切片
            data_p, label_p = [], []
            for idx in indices:
                data_p.append(train_samples[idx])
                label_p.append(train_labels_list[idx])

            base_sz = len(indices)

            # ===== 新增：计算目标个性化规模 =====
            target_sz = int(self.personal_expand * base_sz)
            if self.personal_min is not None:
                target_sz = max(target_sz, self.personal_min)

            # 与原逻辑不同：不再“等量补齐”，而是“补到目标规模”
            num_extra = max(0, target_sz - base_sz)
            if num_extra > 0:
                if self.balance_extras:
                    # —— 按类别均衡抽样（更稳的类别覆盖）
                    n_classes = len(class_to_indices)
                    per_class = num_extra // n_classes
                    remainder = num_extra - per_class * n_classes
                    extras = []

                    # 先每类拿 per_class 个
                    for c, pool in class_to_indices.items():
                        take = per_class
                        if take <= 0:
                            continue
                        if self.extras_replace:
                            picked = np.random.choice(pool, size=take, replace=True)
                        else:
                            available_c = np.setdiff1d(pool, indices, assume_unique=False)
                            if len(available_c) == 0:
                                picked = np.random.choice(pool, size=take, replace=True)  # 兜底
                            else:
                                take = min(take, len(available_c))
                                picked = np.random.choice(available_c, size=take, replace=False)
                        extras.extend(picked.tolist())

                    # 再把余数随机分配给若干类
                    if remainder > 0:
                        cand_classes = np.random.choice(list(class_to_indices.keys()), size=remainder, replace=True)
                        for c in cand_classes:
                            pool = class_to_indices[c]
                            if self.extras_replace:
                                picked = np.random.choice(pool, size=1, replace=True)
                            else:
                                available_c = np.setdiff1d(pool, indices, assume_unique=False)
                                if len(available_c) == 0:
                                    picked = np.random.choice(pool, size=1, replace=True)
                                else:
                                    picked = np.random.choice(available_c, size=1, replace=False)
                            extras.append(int(picked[0]))

                    extras = np.array(extras, dtype=int)

                else:
                    # —— 简单快速抽样（不关心类别均衡）
                    if self.extras_replace:
                        pool = all_indices
                        replace = True
                    else:
                        pool = np.setdiff1d(all_indices, indices, assume_unique=False)
                        replace = (len(pool) < num_extra)  # 池子不够就退化为放回，避免报错
                    extras = np.random.choice(pool, size=num_extra, replace=replace)

                # 追加额外样本
                for idx in extras:
                    data_p.append(train_samples[int(idx)])
                    label_p.append(train_labels_list[int(idx)])

            # 保存个性化训练集（规模≈ target_sz）
            personal_ds = BaseDataset(data_p, label_p)
            torch.save(personal_ds, os.path.join(self.path, "train_personal", f"data{cid}.pkl"))

            # --- 3) 全局训练小集：仍从“个性化集”按比例抽取（global_frac） ---
            n_personal = len(personal_ds)
            n_sel = max(1, int(self.global_frac * n_personal))
            sel_idx = np.random.choice(n_personal, size=n_sel, replace=False)

            data_g = [personal_ds[i][0] for i in sel_idx]
            label_g = [personal_ds[i][1] for i in sel_idx]
            torch.save(BaseDataset(data_g, label_g),
                       os.path.join(self.path, "train_global", f"data{cid}.pkl"))

        # --- 4) 客户端测试集（个性化评估）---
        test_samples = [x for x, _ in imagenet32_test]
        test_labels_np = np.array(imagenet32_test.targets)
        test_indices = dirichlet_slicing(test_labels_np, self.num_clients, alpha=self.alpha, seed=43)
        for cid, indices in test_indices.items():
            data_t, label_t = [], []
            for idx in indices:
                data_t.append(test_samples[idx])
                label_t.append(int(test_labels_np[idx]))
            torch.save(BaseDataset(data_t, label_t),
                       os.path.join(self.path, "test", f"data{cid}.pkl"))

        # --- 5) 全局测试集（统一评估） ---
        global_test_dataset = BaseDataset(test_samples, test_labels_np.tolist())
        torch.save(global_test_dataset, os.path.join(self.path, "global_test.pkl"))

    def get_dataset(self, id=None, type="train_global"):
        """获取数据集：默认返回全局训练小集；个性化用 train_personal。"""
        if type == "train_global":
            return torch.load(os.path.join(self.path, "train_global", f"data{id}.pkl"), weights_only=False)
        elif type == "train_personal":
            return torch.load(os.path.join(self.path, "train_personal", f"data{id}.pkl"), weights_only=False)
        elif type == "test":
            return torch.load(os.path.join(self.path, "test", f"data{id}.pkl"), weights_only=False)
        elif type == "global_test":
            return torch.load(os.path.join(self.path, "global_test.pkl"), weights_only=False)
        else:
            raise ValueError(f"未知的数据集类型: {type}")

    def get_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        dataset = self.get_dataset(id, type)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

    def get_enhanced_dataloader(self, id=None, batch_size=None, type="train_global", shuffle=None, generator=None):
        if self.enhancer is None:
            raise RuntimeError("必须先传入 enhancer 才能获取增强数据")
        dataset = self.get_dataset(id, type)
        data_enh = EnhancedDataset(dataset, self.enhancer)
        batch_size = len(dataset) if batch_size is None else batch_size
        if shuffle is None:
            shuffle = (type in ["train_global", "train_personal"])
        return DataLoader(data_enh, batch_size=batch_size, shuffle=shuffle, generator=generator)