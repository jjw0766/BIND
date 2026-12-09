"""BIND inference on the ORIGINAL ToxiBenchCN split (data/toxibenchcn_full/{split}.jsonl, unchanged pairs dropped).
BIND keeps the input length, so length-changing samples are output at input length. usage: python infer_full.py SPLIT <inference_bind args>"""
import os
import sys

import datasets
from torch.utils.data import DataLoader

import inference_bind as ib

split = sys.argv.pop(1)


def _dl(name, batch_size, categories=[], select=-1, from_disk=False):
    ds = datasets.load_dataset("json", data_files=f"{os.environ.get('BINDPLUS_DATA_ROOT', '/home/jinwoo/bindplus/data/toxibenchcn_full')}/{split}.jsonl")["train"]
    ds = ds.filter(lambda r: not r["unchanged"]).select_columns(["sentence", "sentence_noisy", "category"])
    return DataLoader(ds, batch_size=batch_size)


ib.get_test_dataloader = _dl
args = ib.setup_parser().parse_args()
ib.main(args)
