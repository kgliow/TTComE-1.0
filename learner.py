import argparse
import os
import time
import numpy as np
import torch
from torch import optim
import matplotlib.pyplot as plt
import seaborn as sns
import psutil
import GPUtil
import argparse
from typing import Dict
import torch
from torch import optim
from datasets import TemporalDataset
from optimizers import TKBCOptimizer

from models import TTComE
from models import TCE_Offset_15

from regularizers import N3, Lambda3
import os

import time
from datetime import datetime

import psutil
import GPUtil

plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False

from datasets import TemporalDataset
from optimizers import TKBCOptimizer
from regularizers import N3, Lambda3

parser = argparse.ArgumentParser(description="TCompoundE")
parser.add_argument('--dataset', type=str, default='ICEWS14', help="Dataset name")
parser.add_argument('--model', default='TCompoundE', type=str, help="Model Name")
parser.add_argument('--max_epochs', default=200, type=int, help="Number of epochs.")
parser.add_argument('--valid_freq', default=5, type=int, help="Number of epochs between each valid.")
parser.add_argument('--rank', default=2000, type=int, help="Factorization rank.")
parser.add_argument('--batch_size', default=1000, type=int, help="Batch size.")
parser.add_argument('--learning_rate', default=1e-1, type=float, help="Learning rate")
parser.add_argument('--emb_reg', default=0., type=float, help="Embedding regularizer strength")
parser.add_argument('--time_reg', default=0., type=float, help="Timestamp regularizer strength")
parser.add_argument('--no_time_emb', default=False, action="store_true",
                    help="Use specific embedding for non-temporal relations")
parser.add_argument('--monitor_freq', default=1, type=int, help="Frequency of resource monitoring (epochs)")
parser.add_argument('--gpu_id', default=0, type=int, help="GPU ID to monitor")

args = parser.parse_args()


def avg_both(mrrs, hits):
    m = (mrrs['lhs'] + mrrs['rhs']) / 2.
    h = (hits['lhs'] + hits['rhs']) / 2.
    return {'MRR': m, 'hits@[1,3,10]': h}


def get_gpu_info(gpu_id=0):
    try:
        gpus = GPUtil.getGPUs()
        if not gpus or gpu_id >= len(gpus):
            return "GPU not available"
        gpu = gpus[gpu_id]
        return f"GPU {gpu.id}: {gpu.name}, Memory: {gpu.memoryUsed}/{gpu.memoryTotal} MB, Util: {gpu.load * 100:.1f}%"
    except Exception as e:
        return f"GPU info unavailable: {str(e)}"


def get_cpu_ram_info():
    cpu_percent = psutil.cpu_percent(interval=0.1)
    ram = psutil.virtual_memory()
    ram_percent = ram.percent
    return f"CPU: {cpu_percent:.1f}%, RAM: {ram_percent:.1f}% used ({ram.used / 1024 / 1024:.1f}/{ram.total / 1024 / 1024:.1f} MB)"


def parse_ram_percent(ram_info):
    try:
        return float(ram_info.split(',')[1].split(':')[1].split('%')[0].strip())
    except:
        try:
            return float(ram_info.split('%')[0].split(':')[1].strip())
        except:
            print(f"警告: 无法解析内存使用率信息: {ram_info}")
            return 0.0


def plot_weight_heatmaps(lhs_weights, rel_weights, save_path):
    epochs = np.arange(len(lhs_weights))

    fig, axes = plt.subplots(2, 1, figsize=(15, 10))

    ax = axes[0]
    sns.heatmap(
        np.array(lhs_weights).reshape(1, -1),
        annot=True,
        fmt=".6f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "权重值"},
        xticklabels=epochs[::max(1, len(epochs) // 20)]
    )
    ax.set_title("lhs_weight", fontsize=14)
    ax.set_xlabel("epoch", fontsize=12)
    ax.set_ylabel("weight", fontsize=12)
    ax.set_yticklabels(["lhs_weight"], rotation=0)

    ax = axes[1]
    sns.heatmap(
        np.array(rel_weights).reshape(1, -1),
        annot=True,
        fmt=".6f",
        cmap="YlGnBu",
        ax=ax,
        cbar_kws={"label": "权重值"},
        xticklabels=epochs[::max(1, len(epochs) // 20)]
    )
    ax.set_title("rel_weight", fontsize=14)
    ax.set_xlabel("epoch", fontsize=12)
    ax.set_ylabel("weight", fontsize=12)
    ax.set_yticklabels(["rel_weight"], rotation=0)

    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"权重热图已保存至: {save_path}")


def learn(model=args.model, dataset=args.dataset, rank=args.rank,
          learning_rate=args.learning_rate, batch_size=args.batch_size,
          emb_reg=args.emb_reg, time_reg=args.time_reg):

    datasetname = dataset

    root = f'results/{dataset}/{model}'
    PATH = os.path.join(root,
                        f'rank{rank}/lr{learning_rate:.4f}/batch{batch_size}/'
                        f'emb_reg{emb_reg:.5f}/time_reg{time_reg:.5f}/')

    os.makedirs(PATH, exist_ok=True)

    dataset = TemporalDataset(dataset)
    sizes = dataset.get_shape()

    model = {
        'TTComE': TTComE(sizes, rank, no_time_emb=args.no_time_emb),
        'TCE_Offset_15': TCE_Offset_15(sizes, rank, no_time_emb=args.no_time_emb),
    }[model]
    model = model.cuda()

    opt = optim.Adagrad(model.parameters(), lr=learning_rate)

    print(f"开始训练: {model.__class__.__name__} on {datasetname}, "
          f"rank={rank}, lr={learning_rate}, emb_reg={emb_reg}, time_reg={time_reg}")

    emb_reg = N3(emb_reg)
    time_reg = Lambda3(time_reg)

    lhs_weight_history = []
    rel_weight_history = []

    # 资源监控日志
    resource_log_file = os.path.join(PATH, 'resource_usage.log')
    with open(resource_log_file, 'w') as f:
        f.write("Epoch,Duration(s),CPU(%),RAM(%),GPU Memory(MB),GPU Util(%)\n")

    start_time = time.time()
    patience = 0
    best_mrr = 0

    for epoch in range(args.max_epochs):

        lhs_weight_history.append(model.lhs_weight.item())
        rel_weight_history.append(model.rel_weight.item())

        if epoch % args.monitor_freq == 0:
            start_cpu_ram = get_cpu_ram_info()
            start_gpu = get_gpu_info(args.gpu_id)
            print(f"[Epoch {epoch}]")
            print(f"资源使用: {start_cpu_ram} | {start_gpu}")

        model.train()
        examples = torch.from_numpy(dataset.get_train().astype('int64')).cuda()
        optimizer = TKBCOptimizer(model, emb_reg, time_reg, opt, batch_size=batch_size)
        optimizer.epoch(examples)

        if (epoch + 1) % args.valid_freq == 0:
            if dataset.interval:
                valid = avg_both(*dataset.eval(model, 'valid', -1))
                test = avg_both(*dataset.eval(model, 'test', -1))
                print(f"Valid MRR: {valid['MRR']:.4f}, Test MRR: {test['MRR']:.4f}")
            else:
                valid = avg_both(*dataset.eval(model, 'valid', -1))
                test = avg_both(*dataset.eval(model, 'test', -1))
                train = avg_both(*dataset.eval(model, 'train', 50000))
                print(f"Train MRR: {train['MRR']:.4f}, Valid MRR: {valid['MRR']:.4f}, Test MRR: {test['MRR']:.4f}")

            with open(os.path.join(PATH, 'result.txt'), 'a') as f:
                f.write(f"\n[Epoch {epoch}] Valid: {valid}, Test: {test}")

            if valid['MRR'] > best_mrr:
                best_mrr = valid['MRR']
                patience = 0
                torch.save(model.state_dict(), os.path.join(PATH, f'{model.__class__.__name__}.pkl'))
            else:
                patience += 1
                if patience >= 10:
                    break

        if epoch % args.monitor_freq == 0:
            epoch_duration = time.time() - start_time

            end_cpu_ram = get_cpu_ram_info()
            end_gpu = get_gpu_info(args.gpu_id)

            cpu_percent = float(end_cpu_ram.split(',')[0].split(':')[1].split('%')[0].strip())
            ram_percent = parse_ram_percent(end_cpu_ram)

            gpu_memory = 0
            gpu_util = 0
            if "GPU not available" not in end_gpu:
                parts = end_gpu.split(',')
                gpu_memory = float(parts[1].split(':')[1].split('/')[0].strip())
                gpu_util = float(parts[2].split(':')[1].split('%')[0].strip())

            # 写入日志
            with open(resource_log_file, 'a') as f:
                f.write(f"{epoch},{epoch_duration:.2f},{cpu_percent:.1f},"
                        f"{ram_percent:.1f},{gpu_memory:.1f},{gpu_util:.1f}\n")

    total_time = time.time() - start_time
    print(f"总训练时间: {total_time:.2f}秒")

    np.save(os.path.join(PATH, 'lhs_weight_history.npy'), np.array(lhs_weight_history))
    np.save(os.path.join(PATH, 'rel_weight_history.npy'), np.array(rel_weight_history))

    plot_weight_heatmaps(
        lhs_weights=np.array(lhs_weight_history),
        rel_weights=np.array(rel_weight_history),
        save_path=os.path.join(PATH, "weight_heatmaps.png")
    )

    model.load_state_dict(torch.load(os.path.join(PATH, f'{model.__class__.__name__}.pkl')))
    final_test = avg_both(*dataset.eval(model, 'test', -1))
    print(f"最终测试结果: {final_test}")
    with open(os.path.join(PATH, 'result.txt'), 'a') as f:
        f.write(f"\n最终测试结果: {final_test}")


if __name__ == '__main__':
    learn()