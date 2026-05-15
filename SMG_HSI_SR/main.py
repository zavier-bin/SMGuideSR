import torch
import torch.nn as nn
import time
import numpy as np
import os
import random
import scipy.io as sio
from model import load_config, Config, Model
from argparse import ArgumentParser


def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(args: Config, args_file_path):
    net = Model(args, args_file_path)
    for epoch in range(args.Training.maxEpochs):
        net.optimize_parameters(epoch)
        if epoch % args.Training.test_freq == 0: #满足一定的训练轮次 就通过Visdom可视化以及控制台输出结果
            start_time = time.time()
            net.test()
            end_time = time.time()
            print(f"Test time: {end_time - start_time:.4f} seconds")
        net.update_lr(epoch)


if __name__ == "__main__":
    parser = ArgumentParser(description='SMGSR Training')
    parser.add_argument("-a", "--args_file_path", default=r"config/neck.yaml")

    parsed = parser.parse_args()
    args_file_path = parsed.args_file_path
    args = load_config(args_file_path)
    seed_everything(args.Training.seed)
    main(args, args_file_path)
