import re
import torch

from collections import deque, Counter
from grapheme import graphemes, slice
from jamotools import split_syllables, join_jamos
from transformers import AutoTokenizer, Qwen2Tokenizer

class BINDTokenizer:    
    def __init__(self, base_tokenizer_name, n_tokens_per_char=4, input_chars=[], target_chars=[]):
        self.base_tokenizer_name = base_tokenizer_name
        self.n_tokens_per_char = n_tokens_per_char
        self.input_chars = input_chars
        self.target_chars = target_chars

        if input_chars == 'hanzi':
            self.input_chars = ([
                list(range(0x4E00, 0x9FFF)),       # 기본 한자
                list(range(0x3400, 0x4DBF)),       # 확장 A
                list(range(0xF900, 0xFAFF)),       # 호환 한자
                list(range(0x20000, 0x2A6DF)),     # 확장 B
                list(range(0x2A700, 0x2B73F)),     # 확장 C
                list(range(0x2B740, 0x2B81F)),     # 확장 D
                list(range(0x2B820, 0x2CEAF)),     # 확장 E
                list(range(0x2CEB0, 0x2EBEF)),     # 확장 F
            ])
            self.input_chars = sum(self.input_chars, [])
            print('Using hanzi chars as input chars.')
        if target_chars == 'hanzi':
            self.target_chars = ([
                list(range(0x4E00, 0x9FFF)),       # 기본 한자
                list(range(0x3400, 0x4DBF)),       # 확장 A
                list(range(0xF900, 0xFAFF)),       # 호환 한자
                list(range(0x20000, 0x2A6DF)),     # 확장 B
                list(range(0x2A700, 0x2B73F)),     # 확장 C
                list(range(0x2B740, 0x2B81F)),     # 확장 D
                list(range(0x2B820, 0x2CEAF)),     # 확장 E
                list(range(0x2CEB0, 0x2EBEF)),     # 확장 F
            ])
            self.target_chars = sum(self.target_chars, [])
            print('Using hanzi chars as target chars.')

        if input_chars == 'hangul_syllables':
            self.input_chars = list(range(0xAC00, 0xD7A4))  # 가~힣
            print('Using hangul syllables (가~힣) as input chars.')

        if target_chars == 'hangul_syllables':
            self.target_chars = list(range(0xAC00, 0xD7A4))  # 가~힣
            print('Using hangul syllables (가~힣) as target chars.')

        if input_chars == 'eng':
            self.input_chars = list(range(ord('A'), ord('Z') + 1)) + list(range(ord('a'), ord('z') + 1))
            print('Using English alphabets (A–Z, a–z) as input chars.')

        if target_chars == 'eng':
            self.target_chars = list(range(ord('A'), ord('Z') + 1)) + list(range(ord('a'), ord('z') + 1))
            print('Using English alphabets (A–Z, a–z) as target chars.')


        self.base_tokenizer = AutoTokenizer.from_pretrained(self.base_tokenizer_name)
        self.base_tokenizer.bos_token_id = self.base_tokenizer.encode('<|im_start|>', add_special_tokens=False)[-1]
        self.base_tokenizer.bos_token = '<|im_start|>'
        self.base_tokenizer.eos_token_id = self.base_tokenizer.encode('<|im_end|>', add_special_tokens=False)[-1]
        self.base_tokenizer.eos_token = '<|im_end|>'
        self.base_tokenizer.pad_token_id = 140783
        self.pad_token_id = 140783
        self.base_tokenizer.pad_token = self.base_tokenizer.decode(self.pad_token_id)
        self.space_token_id = self.base_tokenizer.encode(' ', add_special_tokens=False)[-1]
        self.input_chars_dict = {
            input_char:True for input_char in self.input_chars
        }
        self.target_chars_dict = {
            target_char:True for target_char in self.target_chars
        }

    def encode_char(self, sentence, chars_dict={}):
        # sentence = self.base_tokenizer.bos_token + sentence + self.base_tokenizer.eos_token
        encoded_ids = []
        token_type_ids = []
        for char in graphemes(sentence):
            encoded_id = self.base_tokenizer.encode(char, add_special_tokens=False)
            encoded_id = encoded_id + (self.n_tokens_per_char-len(encoded_id)) * [self.pad_token_id]
            encoded_id = encoded_id[:self.n_tokens_per_char]
            encoded_ids.extend(encoded_id)
            if chars_dict:
                if len(char)==1 and chars_dict.get(ord(char)):
                    token_type_ids.extend([1] * self.n_tokens_per_char)
                else:
                    token_type_ids.extend([0] * self.n_tokens_per_char)
            else:
                token_type_ids.extend([1] * self.n_tokens_per_char)
        encoded_ids = [self.base_tokenizer.bos_token_id] + encoded_ids + [self.base_tokenizer.eos_token_id]
        token_type_ids = [0] + token_type_ids + [0]
        return encoded_ids, token_type_ids
    
    def decode_char(self, encoded_ids, token_type_ids, source_ids=None, contain_bos_eos_token=True):
        if source_ids is None:
            source_ids = encoded_ids

        if contain_bos_eos_token:
            encoded_ids = encoded_ids[1:-1]
            token_type_ids = token_type_ids[1:-1]
            source_ids = source_ids[1:-1]

        encoded_ids = deque(encoded_ids)
        token_type_ids = deque(token_type_ids)
        source_ids = deque(source_ids)
        decoded = []
        while len(encoded_ids):
            ids = []
            for i in range(self.n_tokens_per_char):
                encoded_id = encoded_ids.popleft()
                token_type_id = token_type_ids.popleft()
                source_id = source_ids.popleft()
                if token_type_id==0:
                    encoded_id = source_id
                ids.append(encoded_id)
            char = slice(self.base_tokenizer.decode(ids), 0, 1)
            decoded.append(char)
        return ''.join(decoded)

    def batch_encode_char(self, sentences, chars_dict={}):
        input_ids = []
        attention_mask = []
        token_type_ids = []
        for sentence in sentences:
            input_ids_row, token_type_id = self.encode_char(sentence, chars_dict=chars_dict)
            input_ids.append(input_ids_row)
            token_type_ids.append(token_type_id)
        max_length = max(list(map(len, input_ids)))
        for i in range(len(sentences)):
            input_ids[i] = input_ids[i] + (max_length-len(input_ids[i])) * [self.base_tokenizer.eos_token_id]
            attention_mask.append([1 if input_id!=self.base_tokenizer.eos_token_id else 0 for input_id in input_ids[i]])
            token_type_ids[i] = token_type_ids[i] + (max_length-len(token_type_ids[i])) * [0]
        return (
            torch.LongTensor(input_ids),
            torch.LongTensor(attention_mask),
            torch.LongTensor(token_type_ids)
        )
    
    # 12-13 identity layout: one slot per input grapheme, slot target = '' / one char / several chars (<= n_tokens_per_char tokens)
    def encode_slots(self, slots):
        ids = []
        for sl in slots:
            e = self.base_tokenizer.encode(sl, add_special_tokens=False) if sl else []
            ids.extend((e + (self.n_tokens_per_char - len(e)) * [self.pad_token_id])[:self.n_tokens_per_char])
        return [self.base_tokenizer.bos_token_id] + ids + [self.base_tokenizer.eos_token_id], [0] + [1] * (len(slots) * self.n_tokens_per_char) + [0]

    def batch_encode_slots(self, slots_b):
        enc = [self.encode_slots(s) for s in slots_b]
        m = max(len(e[0]) for e in enc)
        ids = [e[0] + (m - len(e[0])) * [self.base_tokenizer.eos_token_id] for e in enc]
        tt = [e[1] + (m - len(e[1])) * [0] for e in enc]
        return torch.LongTensor(ids), torch.LongTensor(tt)

    def decode_slots(self, pred_ids):
        """pred_ids: n_slots * n_tokens_per_char ids (no bos/eos) -> list of slot strings (pad tokens dropped)."""
        K = self.n_tokens_per_char
        return [self.base_tokenizer.decode([t for t in pred_ids[i:i + K] if t != self.pad_token_id]) for i in range(0, len(pred_ids), K)]

    def get_batch_detect_label_slots(self, slots_b, sentences_noisy):
        lab = [[int(sl != c) for sl, c in zip(s, graphemes(n))] for s, n in zip(slots_b, sentences_noisy)]
        m = max(map(len, lab))
        return torch.LongTensor([x + (m - len(x)) * [-100] for x in lab])

    def get_detect_label(self, sentence, sentence_noisy):
        detect_label = []
        for char, char_noisy in zip(graphemes(sentence), graphemes(sentence_noisy)):
            if char!=char_noisy:
                detect_label.append(1)
            else:
                detect_label.append(0)
        return detect_label
    
    def get_batch_detect_label(self, sentences, sentences_noisy):
        detect_labels = []
        for sentence, sentence_noisy in zip(sentences, sentences_noisy):
            detect_labels.append(self.get_detect_label(sentence, sentence_noisy))
        max_length = max(list(map(len, detect_labels)))
        for i in range(len(detect_labels)):
            detect_labels[i] = detect_labels[i] + (max_length-len(detect_labels[i])) * [-100]
        return torch.LongTensor(detect_labels)

    
class CharEncoderTokenizer:
    def __init__(self, base_tokenizer_name, space_token, unk_token, pad_token, n_tokens_per_char=1, input_chars=[], target_chars=[]):
        self.base_tokenizer_name = base_tokenizer_name
        self.base_tokenizer = AutoTokenizer.from_pretrained(self.base_tokenizer_name)
        self.space_token = space_token
        self.space_token_id = self.base_tokenizer.encode(space_token, add_special_tokens=False)[0]
        self.unk_token = unk_token
        self.unk_token_id = self.base_tokenizer.encode(unk_token, add_special_tokens=False)[0]
        self.pad_token = pad_token
        self.pad_token_id = self.base_tokenizer.encode(pad_token, add_special_tokens=False)[0]
        self.n_tokens_per_char = n_tokens_per_char
        self.input_chars = input_chars
        self.target_chars = target_chars

        if input_chars == 'hanzi':
            self.input_chars = ([
                list(range(0x4E00, 0x9FFF)),       # 기본 한자
                list(range(0x3400, 0x4DBF)),       # 확장 A
                list(range(0xF900, 0xFAFF)),       # 호환 한자
                list(range(0x20000, 0x2A6DF)),     # 확장 B
                list(range(0x2A700, 0x2B73F)),     # 확장 C
                list(range(0x2B740, 0x2B81F)),     # 확장 D
                list(range(0x2B820, 0x2CEAF)),     # 확장 E
                list(range(0x2CEB0, 0x2EBEF)),     # 확장 F
            ])
            self.input_chars = sum(self.input_chars, [])
            print('Using hanzi chars as input chars.')
        if target_chars == 'hanzi':
            self.target_chars = ([
                list(range(0x4E00, 0x9FFF)),       # 기본 한자
                list(range(0x3400, 0x4DBF)),       # 확장 A
                list(range(0xF900, 0xFAFF)),       # 호환 한자
                list(range(0x20000, 0x2A6DF)),     # 확장 B
                list(range(0x2A700, 0x2B73F)),     # 확장 C
                list(range(0x2B740, 0x2B81F)),     # 확장 D
                list(range(0x2B820, 0x2CEAF)),     # 확장 E
                list(range(0x2CEB0, 0x2EBEF)),     # 확장 F
            ])
            self.target_chars = sum(self.target_chars, [])
            print('Using hanzi chars as target chars.')

        if input_chars == 'hangul_syllables':
            self.input_chars = list(range(0xAC00, 0xD7A4))  # 가~힣
            print('Using hangul syllables (가~힣) as input chars.')

        if target_chars == 'hangul_syllables':
            self.target_chars = list(range(0xAC00, 0xD7A4))  # 가~힣
            print('Using hangul syllables (가~힣) as target chars.')

        if input_chars == 'eng':
            self.input_chars = list(range(ord('A'), ord('Z') + 1)) + list(range(ord('a'), ord('z') + 1))
            print('Using English alphabets (A–Z, a–z) as input chars.')

        if target_chars == 'eng':
            self.target_chars = list(range(ord('A'), ord('Z') + 1)) + list(range(ord('a'), ord('z') + 1))
            print('Using English alphabets (A–Z, a–z) as target chars.')

        self.input_chars_dict = {
            input_char:True for input_char in self.input_chars
        }
        self.target_chars_dict = {
            target_char:True for target_char in self.target_chars
        }

    def encode_char(self, sentence, chars_dict={}):
        encoded_ids = []
        token_type_ids = []
        for char in graphemes(sentence):
            if char==' ':
                char = self.space_token
                encoded_id = [self.space_token_id]
                token_type_ids.extend([0] * self.n_tokens_per_char)
            else:
                if chars_dict:
                    if len(char)==1 and chars_dict.get(ord(char)):
                        token_type_ids.extend([1] * self.n_tokens_per_char)
                    else:
                        token_type_ids.extend([0] * self.n_tokens_per_char)
                else:
                    token_type_ids.extend([1] * self.n_tokens_per_char)
                encoded_id = self.base_tokenizer.encode(char, add_special_tokens=False)[:self.n_tokens_per_char]

            encoded_id = encoded_id + [self.unk_token_id] * (self.n_tokens_per_char - len(encoded_id))
            encoded_ids.extend(encoded_id)
        return encoded_ids, token_type_ids
    
    def decode_char(self, encoded_ids, token_type_ids, sentence):
        encoded_ids = deque(encoded_ids)
        token_type_ids = deque(token_type_ids)
        sentence_chars = list(graphemes(sentence))
        decoded = []
        idx = 0
        while len(encoded_ids):
            ids = []
            for i in range(self.n_tokens_per_char):
                encoded_id = encoded_ids.popleft()
                token_type_id = token_type_ids.popleft()
                ids.append(encoded_id)
            char = self.base_tokenizer.decode(ids)
            if (not char) or char==self.unk_token or char==self.pad_token or token_type_id==0:
                char = sentence_chars[idx]
            else:
                char = slice(char, 0, 1)
            decoded.append(char)
            idx+=1
        decoded = ''.join(decoded).replace(self.space_token, ' ')
        return decoded
    
    def batch_encode_char(self, sentences, chars_dict={}):
        input_ids = []
        attention_mask = []
        token_type_ids = []
        for sentence in sentences:
            input_ids_row, token_type_ids_row = self.encode_char(sentence, chars_dict)
            input_ids.append(input_ids_row)
            token_type_ids.append(token_type_ids_row)
        max_length = max(list(map(len, input_ids)))
        for i in range(len(sentences)):
            input_ids[i] = input_ids[i] + (max_length-len(input_ids[i])) * [self.base_tokenizer.pad_token_id]
            attention_mask.append([1 if input_id!=self.base_tokenizer.pad_token_id else 0 for input_id in input_ids[i]])
            token_type_ids[i] = token_type_ids[i] + (max_length-len(token_type_ids[i])) * [0]

        return (
            torch.LongTensor(input_ids),
            torch.LongTensor(attention_mask),
            torch.LongTensor(token_type_ids)
        )
    

class SentenceTokenizer:
    def __init__(
        self,
        min_length=32,
        max_length=64,
        n_overlap=3,
        roll=False
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.n_overlap = n_overlap
        self.roll = roll

    def split_text_into_sentences(self, text):
        split_text = text.split(' ')
        split_text = [split_text[i] + split_text[i + 1] for i in range(0, len(split_text) - 1, 2)] + ([split_text[-1]] if len(split_text) % 2 != 0 else [])

        return split_text

    def merge_chunks(self, chunks):
        merged_chunks = []
        buffer = ""

        for chunk in chunks:
            buffer += chunk
            if len(buffer) > self.min_length:  # If buffer meets the min length, finalize it
                merged_chunks.append(buffer)
                buffer = ""

        # Add any remaining buffer as the last chunk
        if buffer:
            merged_chunks.append(buffer)

        return merged_chunks

    def merge_chunks_reverse(self, chunks):
        chunks_reverse = []
        for chunk in chunks[::-1]:
            chunks_reverse.append(chunk[::-1])
            
        merged_chunks = []
        buffer = ""

        for chunk in chunks_reverse:
            buffer += chunk
            if len(buffer) > self.min_length:  # If buffer meets the min length, finalize it
                merged_chunks.append(buffer)
                buffer = ""

        # Add any remaining buffer as the last chunk
        if buffer:
            merged_chunks.append(buffer)

        res_merged_chunks = []
        for chunk in merged_chunks[::-1]:
            res_merged_chunks.append(chunk[::-1])

        return res_merged_chunks
        
    def split_text(self, text):
        words = self.split_space(text)
        
        # Step 2: Greedily merge words until the length of the merged text is shorter than max_length
        splitted_chunks = []
        buffer = []
        
        for word in words:
            buffer.append(word)  # Add the word to the buffer
            merged_text = ''.join(buffer)
            
            # If the merged text exceeds max_length, push the current buffer to the result
            if len(merged_text) > self.max_length:
                # Remove the last added word and save the current buffer as a chunk
                buffer.pop()
                splitted_chunks.append(''.join(buffer))
                buffer = [''+word]  # Start a new buffer with the current word
    
        # Step 3: Append the left over buffer
        if buffer:
            splitted_chunks.append(''.join(buffer))

        splitted_chunks = [splitted_chunk for splitted_chunk in splitted_chunks if splitted_chunk]
    
        return splitted_chunks

    def tokenize(self, text):
        splitted_chunks = []
        # Step 1: Split text into sentences
        sentences = self.split_text_into_sentences(text)
        for chunk in sentences:
            if len(chunk)>=self.max_length:
                splitted_chunks.extend(self.split_text(chunk))
            else:
                splitted_chunks.append(chunk)
        merged_chunks = self.merge_chunks(splitted_chunks)
        merged_chunks = self.merge_chunks_reverse(merged_chunks)

        return merged_chunks

    def split_space(self, text):
        split_text = re.split(r'(\s+)', text)  # Keep spaces as part of the split parts
        filtered_text = [s + sp for s, sp in zip(split_text[::2], split_text[1::2] + [''])] 
        return filtered_text
    
    def overlap(self, chunks):
        if not chunks:
            return []
        if self.roll:
            chunks = [chunks[-1]] + chunks + [chunks[0]]
        res = []
        total_idx = 0
        for chunk_idx in range(len(chunks)-1):
            chunk_a, chunk_b = chunks[chunk_idx], chunks[chunk_idx+1]
            chunk_a_words, chunk_b_words = self.split_space(chunk_a), self.split_space(chunk_b)
            chunk_a_overlap_length, chunk_b_overlap_length = len(chunk_a_words)//self.n_overlap, len(chunk_b_words)//self.n_overlap
            for overlap_idx in range(self.n_overlap):
                chunk_a_past, chunk_a_overlap, chunk_b_overlap = ''.join(chunk_a_words[:chunk_a_overlap_length*overlap_idx]), ''.join(chunk_a_words[chunk_a_overlap_length*overlap_idx:]), ''.join(chunk_b_words[:chunk_b_overlap_length*overlap_idx])
                overlap = chunk_a_overlap+chunk_b_overlap
                start = total_idx+len(chunk_a_past)
                end = start + len(overlap)
                res.append((start, end, overlap))
            total_idx += len(chunk_a)
        res.append((total_idx, total_idx+len(chunks[-1]), chunks[-1]))

        return res

    def decode_overlap(self, chunks):
        if not chunks:
            return ""
        
        # Determine total length based on the largest end index
        max_length = max(end for _, end, _ in chunks)
        
        # Dictionary to store characters at each index
        index_char_map = {i: [] for i in range(max_length)}
        
        # Populate index_char_map with characters from chunks
        for start, end, chunk in chunks:
            for i, char in enumerate(chunk):
                index = start + i
                if index < max_length:
                    index_char_map[index].append(char)
        
        # Reconstruct text using majority vote
        reconstructed_text = []
        for i in range(max_length):
            most_common_char, _ = Counter(index_char_map[i]).most_common(1)[0]
            reconstructed_text.append(most_common_char)
        res = "".join(reconstructed_text)
        if self.roll:
            res = res[len(chunks[0][2]):-len(chunks[-1][2])]
    
        return res