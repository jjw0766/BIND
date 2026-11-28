"""Run inference_bind on another split (dev) without editing BIND sources. usage: python infer_split.py SPLIT <inference_bind args>"""
import sys

import datasets
from torch.utils.data import DataLoader

import inference_bind as ib

split = sys.argv.pop(1)


def _dl(name, batch_size, categories=[], select=-1, from_disk=False):
    return DataLoader(datasets.load_dataset(name)[split], batch_size=batch_size)


ib.get_test_dataloader = _dl
args = ib.setup_parser().parse_args()
ib.main(args)
