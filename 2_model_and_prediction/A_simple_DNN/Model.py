from copy import deepcopy
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.nn import BCELoss, CrossEntropyLoss
from torch.utils.data import Dataset,DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau,CosineAnnealingLR


class MyDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]





class Net(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: Sequence[int],
        drop_out: Union[float, List[float]] = 0.1,
        activation: str = "ReLU",
        loss_name: str = "CrossEntropyLoss",
    ) -> None:
        super().__init__()

        layers: List[nn.Module] = []
        in_features = input_size

        if isinstance(drop_out, (int, float)):
            drop_out = [float(drop_out)] * len(hidden_size)

        for i, h in enumerate(hidden_size):
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(drop_out[i]))
            in_features = h

        layers.append(nn.Linear(in_features, output_size))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, verbose: bool = True) -> None:
        self.initial_patience = patience
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.best_score = float("inf")

    def step(self, value: float) -> Tuple[bool, bool]:
        is_best = value < self.best_score - self.min_delta

        if is_best:
            self.best_score = value
            self.patience = self.initial_patience
            if self.verbose:
                print(f"New best dev_loss: {value:.6f}")
        else:
            self.patience -= 1
            if self.verbose:
                print(f"EarlyStopping patience left: {self.patience}")

        should_stop = self.patience < 0
        if should_stop and self.verbose:
            print("Early stopping")

        return should_stop, is_best


class UnifiedModel:
    """
    统一的模型类，可同时用于 optuna 调参和 a_simple_DNN
    """

    def __init__(
        self,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 32,
        patience: int = 10,
        hidden_size: List[int] = None,
        epoch: int = 500,
        drop_out: Union[float, List[float]] = 0.1,
        predict_sys: str = None,
        min_delta: float = 1e-4,
        activation: str = "ReLU",
        loss_name: str = "CrossEntropyLoss",
        scheduler_type: str = "cosine",
        T_max_inv: int = 1,
        factor: float = 0.5,
        min_lr: float = 5e-5,
        early_stopping: bool = True,
        es_patience: int = 15,
        es_min_delta: float = 1e-4,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # 配置参数
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epoch = epoch
        self.hidden_size = hidden_size if hidden_size is not None else [128, 256, 256, 128]
        self.drop_out = drop_out
        self.predict_sys = predict_sys

        # 学习率衰减器配置
        self.scheduler_type = scheduler_type
        self.T_max_inv = T_max_inv
        self.patience = patience
        self.factor = factor
        self.min_lr = min_lr

        # 早停配置
        self.early_stopping = early_stopping
        self.es_patience = es_patience
        self.es_min_delta = es_min_delta

        # 模型组件
        self.net: Optional[nn.Module] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[object] = None
        self.early_stopper: Optional[EarlyStopping] = None

        # 损失函数
        self.loss_name = loss_name
        if loss_name == "CrossEntropyLoss":
            self.criterion = nn.CrossEntropyLoss
        elif loss_name == "BCELoss":
            self.criterion = nn.BCELoss
        else:
            raise ValueError(f"Unsupported loss: {loss_name}")

    def fit(
        self,
        x,
        y,
        x_dev=None,
        y_dev=None,
        x_test=None,
        y_test=None,
        verbose: bool = True,
    ) -> dict[str, list]:


        y_true = np.argmax(y, axis=1) + 1
        class_weight = np.unique_counts(y_true)[1]

        class_weight = y_true.shape[0] / class_weight

        class_weight = torch.Tensor(class_weight).to(self.device)


        input_size = x.shape[1]
        output_size = y.shape[1]

        x = torch.Tensor(x).to(self.device)
        y = torch.Tensor(y).to(self.device)

        # CrossEntropyLoss 需要 y 为类别索引
        # if isinstance(self.criterion, nn.CrossEntropyLoss):
        #     y = torch.argmax(y, dim=1).long()

        train_dl = DataLoader(
            MyDataset(x, y),
            batch_size=self.batch_size,
            shuffle=True,
        )

        # 验证集处理
        has_dev = x_dev is not None
        dev_dl = None
        dev_loss_lst: List[float] = []

        if has_dev:
            x_dev = torch.Tensor(x_dev).to(self.device)
            y_dev = torch.Tensor(y_dev).to(self.device)
            # if isinstance(self.criterion, nn.CrossEntropyLoss):
            #     y_dev = torch.argmax(y_dev, dim=1).long()
            dev_dl = DataLoader(
                MyDataset(x_dev, y_dev),
                batch_size=self.batch_size,
                shuffle=False,
            )

        # 测试集处理
        has_test = x_test is not None
        test_dl = None
        test_loss_lst: List[float] = []

        if has_test:
            x_test = torch.Tensor(x_test).to(self.device)
            y_test = torch.Tensor(y_test).to(self.device)
            # if isinstance(self.criterion, nn.CrossEntropyLoss):
            #     y_test = torch.argmax(y_test, dim=1).long()
            test_dl = DataLoader(
                MyDataset(x_test, y_test),
                batch_size=self.batch_size,
                shuffle=False,
            )

        # 初始化网络
        self.net = Net(
            input_size=input_size,
            output_size=output_size,
            hidden_size=self.hidden_size,
            drop_out=self.drop_out,
        ).to(self.device)

        # 初始化优化器
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # 初始化学习率衰减器
        if self.scheduler_type == "cosine":
            T_max = max(1, self.epoch // self.T_max_inv)
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=T_max,
                eta_min=self.min_lr,
            )
        elif self.scheduler_type == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                patience=self.patience,
                factor=self.factor,
                min_lr=self.min_lr
            )

        # 初始化早停
        if self.early_stopping and has_dev:
            self.early_stopper = EarlyStopping(
                patience=self.es_patience,
                min_delta=self.es_min_delta,
                verbose=verbose,
            )

        # 初始化损失函数
        self.criterion = self.criterion(weight=class_weight)

        train_loss_lst: List[float] = []
        best_state_dict = None

        for epoch_idx in range(self.epoch):
            # 训练
            self.net.train()
            train_loss = 0.0
            for xb, yb in train_dl:
                pred = self.net(xb)
                if self.loss_name == 'BCELoss':
                    pred = torch.sigmoid(pred)
                loss = self.criterion(pred, yb)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_dl)
            train_loss_lst.append(train_loss)

            current_dev_loss = None

            # 验证
            if has_dev and dev_dl is not None:
                self.net.eval()
                dev_loss = 0.0
                with torch.no_grad():
                    for xb, yb in dev_dl:
                        pred = self.net(xb)
                        loss = self.criterion(pred, yb)
                        dev_loss += loss.item()
                dev_loss /= len(dev_dl)
                dev_loss_lst.append(dev_loss)
                current_dev_loss = dev_loss



                if verbose:
                    print(
                        f"epoch {epoch_idx + 1}/{self.epoch} | "
                        f"train_loss: {train_loss:.6f} | dev_loss: {dev_loss:.6f}"
                    )

                # 早停检查
                if self.early_stopper is not None:
                    should_stop, is_best = self.early_stopper.step(dev_loss)
                    if is_best:
                        best_state_dict = deepcopy(self.net.state_dict())
                    if should_stop:
                        if verbose:
                            print(f"Early stopping triggered at epoch {epoch_idx + 1}")
                        break

            else:
                if verbose:
                    print(f"epoch {epoch_idx + 1}/{self.epoch} | train_loss: {train_loss:.6f}")

            # 测试
            if has_test and test_dl is not None:
                self.net.eval()
                test_loss = 0.0
                with torch.no_grad():
                    for xb, yb in test_dl:
                        pred = self.net(xb)
                        loss = self.criterion(pred, yb)
                        test_loss += loss.item()
                test_loss /= len(test_dl)
                test_loss_lst.append(test_loss)

            # 学习率衰减
            if self.scheduler_type == "cosine":
                self.scheduler.step()
            elif self.scheduler_type == "plateau":
                if current_dev_loss is not None:
                    self.scheduler.step(current_dev_loss)
                else:
                    self.scheduler.step(train_loss)

        # 加载最佳模型
        if has_dev and best_state_dict is not None:
            self.net.load_state_dict(best_state_dict)

        return {
            "train_loss": train_loss_lst,
            "dev_loss": dev_loss_lst,
            "test_loss": test_loss_lst,
        }

    def predict(self, x) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model is not fitted yet.")

        x = torch.Tensor(x).to(self.device)
        self.net.eval()

        with torch.no_grad():
            logits = self.net(x)
            prob = torch.softmax(logits, dim=1)

        return prob.detach().cpu().numpy()

    def save(self, path: str) -> None:
        if self.net is None:
            raise RuntimeError("Model is not fitted yet.")

        state = {
            "config": {
                "lr": self.lr,
                "weight_decay": self.weight_decay,
                "batch_size": self.batch_size,
                "epoch": self.epoch,
                "hidden_size": self.hidden_size,
                "drop_out": self.drop_out,
                "scheduler_type": self.scheduler_type,
                "T_max_inv": self.T_max_inv,
                "patience": self.patience,
                "factor": self.factor,
                "min_lr": self.min_lr,
                "early_stopping": self.early_stopping,
                "es_patience": self.es_patience,
                "es_min_delta": self.es_min_delta,
            },
            "model_state_dict": self.net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer else None,
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
        }
        torch.save(state, path)

    def load(self, path: str, input_size: int, output_size: int) -> None:
        state = torch.load(path, map_location=self.device)

        config = state.get("config", {})
        self.lr = config.get("lr", self.lr)
        self.weight_decay = config.get("weight_decay", self.weight_decay)
        self.batch_size = config.get("batch_size", self.batch_size)
        self.epoch = config.get("epoch", self.epoch)
        self.hidden_size = config.get("hidden_size", self.hidden_size)
        self.drop_out = config.get("drop_out", self.drop_out)
        self.scheduler_type = config.get("scheduler_type", self.scheduler_type)
        self.T_max_inv = config.get("T_max_inv", self.T_max_inv)
        self.patience = config.get("patience", self.patience)
        self.factor = config.get("factor", self.factor)
        self.min_lr = config.get("min_lr", self.min_lr)
        self.early_stopping = config.get("early_stopping", True)
        self.es_patience = config.get("es_patience", 15)
        self.es_min_delta = config.get("es_min_delta", 1e-4)

        self.net = Net(
            input_size=input_size,
            output_size=output_size,
            hidden_size=self.hidden_size,
            drop_out=self.drop_out,
        ).to(self.device)
        self.net.load_state_dict(state["model_state_dict"])
        self.net.eval()
    def __call__(self, *args, **kwargs):
        return self.predict(*args, **kwargs)


if __name__ == "__main__":
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt

    print("=" * 50)
    print("鸢尾花数据集测试 - UnifiedModel")
    print("=" * 50)

    # 加载数据
    iris = load_iris()
    X, y_raw = iris.data, iris.target
    num_classes = len(iris.target_names)

    # One-hot 编码标签
    y = np.eye(num_classes)[y_raw]

    # 划分训练集、验证集、测试集 (60/20/20)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y_raw
    )
    X_train, X_dev, y_train, y_dev = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=np.argmax(y_temp, axis=1)
    )

    # 标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_dev = scaler.transform(X_dev)
    X_test = scaler.transform(X_test)

    print(f"\n数据维度:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_dev:   {X_dev.shape}, y_dev:   {y_dev.shape}")
    print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    print(f"  类别数: {num_classes} ({iris.target_names.tolist()})")

    # 初始化并训练模型
    model = UnifiedModel(
        lr=1e-2,
        weight_decay=1e-3,
        batch_size=8,
        epoch=300,
        hidden_size=[8, 4],
        drop_out=0,
        scheduler_type="cosine",
        early_stopping=True,
        es_patience=20,
    )

    print("\n开始训练...")
    history = model.fit(
        X_train, y_train,
        x_dev=X_dev, y_dev=y_dev,
        verbose=True,
    )

    train_loss = history['train_loss']
    test_loss = history['test_loss']
    dev_loss = history['dev_loss']
    print(history)
    plt.plot(train_loss, label="Train Loss")
    plt.plot(test_loss, label="Test Loss")
    plt.plot(dev_loss, label="Dev Loss")
    plt.legend()
    plt.show()

    # 预测与评估
    y_prob = model.predict(X_test)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)

    accuracy = np.mean(y_pred == y_true)
    print(f"\n测试集准确率: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # 打印每个样本的预测结果
    print("\n预测详情 (前20条):")
    print(f"{'真实':>6} {'预测':>6} {'概率':>30}")
    for i in range(min(20, len(y_true))):
        prob_str = ", ".join(f"{p:.4f}" for p in y_prob[i])
        print(f"{iris.target_names[y_true[i]]:>6} {iris.target_names[y_pred[i]]:>6} [{prob_str}]")

    print("\n测试完成!")
