import os
import math
import random
import torch
import datasets

from glob import glob
from grapheme import graphemes, slice
from torch.utils.data import Dataset, DataLoader

from src.tokenizer.modeling_tokenizer import SentenceTokenizer
    
class TrainValCollateFn:
    def __init__(self, max_length, mode='train'):
        self.max_length=max_length
        self.mode=mode

    def sample(self, sentence_noisy, sentence, mode):
        if mode=='train':
            if self.max_length and (len(list(graphemes(sentence_noisy))) > self.max_length):
                start_indices = [i for i, char in enumerate(graphemes(sentence_noisy)) if char.isspace() and (i <= len(list(graphemes(sentence_noisy))) - self.max_length)]            
                if start_indices:
                    start_index = random.choice(start_indices)
                else:
                    start_index = random.randint(0, len(list(graphemes(sentence_noisy))) - self.max_length)
                # sentence_noisy = sentence_noisy[start_index:start_index + self.max_length]
                # sentence = sentence[start_index:start_index + self.max_length]
                sentence_noisy = slice(sentence_noisy, start_index, start_index + self.max_length)
                sentence = slice(sentence, start_index, start_index + self.max_length)
                
        elif mode=='valid':
            # sentence_noisy = sentence_noisy[:self.max_length]
            # sentence = sentence[:self.max_length]
            sentence_noisy = slice(sentence_noisy, 0, self.max_length)
            sentence = slice(sentence, 0, self.max_length)
        return sentence_noisy, sentence

    def __call__(self, examples):
        sentences_noisy = []
        sentences = []
        if examples and 'slots' in examples[0]:  # 12-13 identity layout: slots cut with the same input-grapheme window
            slots_b = []
            for example in examples:
                n, sl = self.sample_slots(example['sentence_noisy'], list(example['slots']))
                sentences_noisy.append(n)
                slots_b.append(sl)
                sentences.append(''.join(sl))
            return {'sentence_noisy': sentences_noisy, 'sentence': sentences, 'slots': slots_b}
        for example in examples:
            sentence_noisy, sentence = self.sample(example['sentence_noisy'], example['sentence'], mode=self.mode)
            sentences_noisy.append(sentence_noisy)
            sentences.append(sentence)
        return {
            'sentence_noisy': sentences_noisy,
            'sentence': sentences
        }

    def sample_slots(self, sentence_noisy, slots):
        g = list(graphemes(sentence_noisy))
        assert len(g) == len(slots)
        s0, s1 = 0, len(g)
        if self.max_length and len(g) > self.max_length:
            if self.mode == 'train':
                starts = [i for i, c in enumerate(g) if c.isspace() and i <= len(g) - self.max_length]
                s0 = random.choice(starts) if starts else random.randint(0, len(g) - self.max_length)
            s1 = s0 + self.max_length
        return ''.join(g[s0:s1]), slots[s0:s1]

def get_train_dataloader(dataset_name, batch_size, max_length, categories=[], select=-1, from_disk=False):
    if from_disk:
        ds = datasets.load_from_disk(dataset_name)
    else:
        ds = datasets.load_dataset(dataset_name)
    train_ds = ds['train']
    if select>0:
        train_ds = train_ds.select(range(select))
    if categories:
        train_ds = train_ds.filter(lambda example: example['category'] in categories)
    return DataLoader(train_ds, batch_size=batch_size, collate_fn=TrainValCollateFn(max_length=max_length, mode='train'), shuffle=True)

def get_dev_dataloader(dataset_name, batch_size, max_length, categories=[], select=-1, from_disk=False):
    if from_disk:
        ds = datasets.load_from_disk(dataset_name)
    else:
        ds = datasets.load_dataset(dataset_name)
    dev_ds = ds['dev']
    if select>0:
        dev_ds = dev_ds.select(range(select))
    if categories:
        dev_ds = dev_ds.filter(lambda example: example['category'] in categories)
    if 'slots' in dev_ds.column_names:  # 12-13 identity layout: validation only decodes the input and scores against the gold sentence
        dev_ds = dev_ds.remove_columns('slots')
    return DataLoader(dev_ds, batch_size=batch_size)

def get_test_dataloader(dataset_name, batch_size, categories=[], select=-1, from_disk=False):
    if from_disk:
        ds = datasets.load_from_disk(dataset_name)
    else:
        ds = datasets.load_dataset(dataset_name)
    test_ds = ds['test']
    if select>0:
        test_ds = test_ds.select(range(select))
    if categories:
        test_ds = test_ds.filter(lambda example: example['category'] in categories)
    if 'slots' in test_ds.column_names:
        test_ds = test_ds.remove_columns('slots')
    return DataLoader(test_ds, batch_size=batch_size)