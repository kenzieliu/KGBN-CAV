#!/usr/bin/env python
# coding: utf-8

# ### 1、导包

import os
import time
from functools import partial
from tqdm import tqdm
# 导入paddle库
import paddle
import paddle.nn.functional as F
import paddle.nn as nn
from paddlenlp.transformers import BertModel
from paddle.io import DataLoader
# 导入paddlenlp的库
from paddlenlp.transformers import LinearDecayWithWarmup
# from paddlenlp.metrics import ChunkEvaluator
from paddlenlp.transformers import BertTokenizer, BertPretrainedModel
from paddlenlp.data import Stack, Tuple, Pad, Dict
import numpy as np

# 读取数据
from paddlenlp.datasets import load_dataset
from paddlenlp.layers.crf import LinearChainCrf, ViterbiDecoder, LinearChainCrfLoss

# 导入自定义的工具类
# 假设 utils 和 ChunkEvaluator 在当前目录下
from utils import *
from ChunkEvaluator import *

# 从dev.txt和train.txt文件生成dic
gernate_dic('../../data/dev.txt', '../../data/train.txt', 'data/tag.dic')
id2label, label2id, label_list = load_dicts('')
# 修复 label 字典
if 183 not in id2label:
    id2label[183] = 'no_entity'
label2id['no_entity'] = 183
label_list = [id2label[i] for i in sorted(id2label.keys())]
print("Label Size:", len(label_list))

# 输出所有的实体类别，分类评估时候会用到
entity_types = set([i.split('_')[1] for i in label_list if i != 'O' and len(i.split('_')) > 1])
print("Entity Types:", entity_types)

relation_types = set([i.split('_')[2] for i in label_list if i != 'O' and len(i.split('_')) > 2])
print("Relation Types:", relation_types)

# ### 2、把文本和label映射成id，处理成模型的输入的形式

label_map = label2id


def read(data_path):
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            try:
                words, labels = line.strip('\n').split('\t')
                words = words.split()
                labels = labels.split()
                labels = [label_map[item] for item in labels]
                yield {'tokens': words, 'labels': labels}
            except ValueError:
                continue  # 跳过空行或格式错误的行


# data_path为read()方法的参数
train_ds = load_dataset(read, data_path='../../data/train.txt', lazy=False)
dev_ds = load_dataset(read, data_path='../../data/dev.txt', lazy=True)


def convert_example_to_feature(example, tokenizer, no_entity_id, max_seq_len=128):
    labels = example['labels']
    example = example['tokens']
    tokenized_input = tokenizer(
        example,
        return_length=True,
        is_split_into_words=True,
        max_seq_len=max_seq_len)

    # -2 for [CLS] and [SEP]
    if len(tokenized_input['input_ids']) - 2 < len(labels):
        labels = labels[:len(tokenized_input['input_ids']) - 2]
    tokenized_input['labels'] = [no_entity_id] + labels + [no_entity_id]
    tokenized_input['labels'] += [no_entity_id] * (
            len(tokenized_input['input_ids']) - len(tokenized_input['labels']))
    return tokenized_input


# ### 3、加载数据集train_data_loader和dev_data_loader

max_seq_length = 128
batch_size = 16
label_num = len(label_list)
no_entity_id = 183

# --- 新模型参数配置 ---
# 增加 num_heads 参数用于 Multi-Head Attention
lstm_hidden_size = 384  # 设置为768的一半，因为双向会x2，方便对齐BERT维度
num_layers = 1
num_classes = len(list(id2label))
dropout = 0.1
attention_heads = 8  # 多头注意力的头数

model_name = 'bert-base-cased'
tokenizer = BertTokenizer.from_pretrained(model_name)

trans_func = partial(
    convert_example_to_feature,
    tokenizer=tokenizer,
    no_entity_id=no_entity_id,
    max_seq_len=max_seq_length)

train_ds = train_ds.map(trans_func)
dev_ds = dev_ds.map(trans_func)

ignore_label = 183

batchify_fn = lambda samples, fn=Dict({
    'input_ids': Pad(axis=0, pad_val=tokenizer.pad_token_id, dtype='int32'),
    'token_type_ids': Pad(axis=0, pad_val=tokenizer.pad_token_type_id, dtype='int32'),
    'seq_len': Stack(dtype='int64'),
    'labels': Pad(axis=0, pad_val=ignore_label, dtype='int64')
}): fn(samples)

train_batch_sampler = paddle.io.DistributedBatchSampler(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

train_data_loader = DataLoader(dataset=train_ds, collate_fn=batchify_fn, num_workers=0,
                               batch_sampler=train_batch_sampler,
                               return_list=True)
dev_data_loader = DataLoader(dataset=dev_ds, collate_fn=batchify_fn, num_workers=0, batch_size=batch_size,
                             return_list=True)


# ---------------------------------------------------------
# ### 4、定义新模型: BERT-BiLSTM-MHA-Res-CRF
# ---------------------------------------------------------

class Bert_BiLSTM_MHA_Res_CRF(BertPretrainedModel):
    """
    融合模型：BERT + BiLSTM + Multi-Head Attention + Residual Connection + LayerNorm + CRF
    """

    def __init__(self, bert, num_classes, lstm_hidden_size, num_layers, dropout, n_head=8):
        super(Bert_BiLSTM_MHA_Res_CRF, self).__init__()
        self.num_classes = num_classes
        self.bert = bert
        self.dropout = nn.Dropout(dropout)

        # 1. BiLSTM Layer
        # 输入维度是 bert.config["hidden_size"] (通常是768)
        self.lstm = nn.LSTM(
            input_size=self.bert.config["hidden_size"],
            hidden_size=lstm_hidden_size,
            num_layers=num_layers,
            direction='bidirectional',
            dropout=dropout if num_layers > 1 else 0
        )

        # BiLSTM 输出维度是 lstm_hidden_size * 2
        self.hidden_dim = lstm_hidden_size * 2

        # 2. Multi-Head Attention Layer
        # 使用 Paddle 内置的 MultiHeadAttention，更高效
        self.attention = nn.MultiHeadAttention(
            embed_dim=self.hidden_dim,
            num_heads=n_head,
            dropout=dropout
        )

        # 3. LayerNorm for Residual Connection
        self.layer_norm = nn.LayerNorm(self.hidden_dim)

        # 4. Linear Projection
        self.fc = nn.Linear(in_features=self.hidden_dim, out_features=self.num_classes)

        # 5. CRF Layer
        self.crf = LinearChainCrf(
            self.num_classes, crf_lr=1, with_start_stop_tag=False)

        self.crf_loss = LinearChainCrfLoss(self.crf)
        self.viterbi_decoder = ViterbiDecoder(
            self.crf.transitions, with_start_stop_tag=False)

    def forward(self, input_ids, token_type_ids, lengths=None, labels=None):
        # BERT Encoding
        sequence_out, _ = self.bert(input_ids, token_type_ids=token_type_ids)
        sequence_out = self.dropout(sequence_out)

        # BiLSTM Encoding
        # lstm_output shape: [batch_size, seq_len, lstm_hidden_size * 2]
        lstm_output, _ = self.lstm(sequence_out)

        # Multi-Head Attention with Residual Connection & LayerNorm
        # MultiHeadAttention expects inputs as [batch, seq, dim] if processing sequences directly
        # query=lstm_output, key=lstm_output, value=lstm_output (Self-Attention)
        attn_output = self.attention(lstm_output, lstm_output, lstm_output)

        # Residual Connection: Add BiLSTM output to Attention output
        # Fusion Strategy: Combine local context (LSTM) with global context (Attention)
        fusion_output = self.layer_norm(lstm_output + attn_output)

        # Emission
        emission = self.fc(fusion_output)

        if labels is not None:
            loss = self.crf_loss(emission, lengths, labels)
            return loss
        else:
            _, prediction = self.viterbi_decoder(emission, lengths)
            return prediction


# ### 5、配置全局参数

# 设置epoch
num_train_epochs = 20  # 可根据需要增加到 10-20
warmup_steps = 0
max_steps = -1
# 优化器的超参数
learning_rate = 5e-5
adam_epsilon = 1e-8
weight_decay = 1e-4

global_step = 0
# 日志输出的step数
logging_steps = 20  # 调小一点以便更快看到日志

tic_train = time.time()
save_steps = 100
output_dir = 'model_fused_v1'
os.makedirs(output_dir, exist_ok=True)

num_training_steps = max_steps if max_steps > 0 else len(train_data_loader) * num_train_epochs
lr_scheduler = LinearDecayWithWarmup(learning_rate, num_training_steps, warmup_steps)

# ### 6、初始化新模型

bert = BertModel.from_pretrained(model_name)
# 实例化新的融合模型
model = Bert_BiLSTM_MHA_Res_CRF(
    bert,
    label_num,
    lstm_hidden_size,
    num_layers,
    dropout,
    n_head=attention_heads
)

decay_params = [
    p.name for n, p in model.named_parameters()
    if not any(nd in n for nd in ["bias", "norm"])
]
# 设置优化器
optimizer = paddle.optimizer.AdamW(
    learning_rate=lr_scheduler,
    epsilon=adam_epsilon,
    parameters=model.parameters(),
    weight_decay=weight_decay,
    apply_decay_param_fun=lambda x: x in decay_params)

# 设置评估函数
metric = ChunkEvaluator(label_list=label_list, suffix=False)


# ### 7、模型评估方法

def predict(text, tokenizer=tokenizer, no_entity_id=no_entity_id, max_seq_len=max_seq_length):
    example = text.split()
    example1 = tokenizer(
        example,
        return_length=True,
        is_split_into_words=True,
        max_seq_len=max_seq_len)
    model.eval()

    input_ids = paddle.to_tensor([example1['input_ids']])
    token_type_ids = paddle.to_tensor([example1['token_type_ids']])
    length = example1['seq_len']
    # 这里的调用接口保持不变
    logits = model(input_ids, token_type_ids, lengths=paddle.to_tensor(length))
    pred = logits.numpy()
    tags = [id2label[x] for x in pred[0][1:length - 1]]
    return example, tags


# 统计字典初始化
entity_counts = {}
for entity_type in entity_types:
    entity_counts[entity_type] = {"TP": 0, "FP": 0, "FN": 0}

relation_counts = {}
for relation_type in relation_types:
    relation_counts[relation_type] = {"TP": 0, "FP": 0, "FN": 0}


def get_entity_and_relation(label):
    parts = label.split('_')
    if label == 'O':
        return 'O', ''
    elif len(parts) == 2:
        return label, ''
    elif len(parts) > 2:
        return '_'.join(parts[:-2]), parts[-2]
    else:
        return None, None


def evaluate_classification(model, file_path):
    model.eval()
    lines = [i.strip('\n') for i in open(file_path, 'r', encoding='utf-8').readlines()]

    # 重置计数器
    for k in entity_counts: entity_counts[k] = {"TP": 0, "FP": 0, "FN": 0}
    for k in relation_counts: relation_counts[k] = {"TP": 0, "FP": 0, "FN": 0}

    for line in tqdm(lines, desc="Evaluating Classification"):
        try:
            tmp_list = line.split('\t')
            if len(tmp_list) < 2: continue
            sentence = tmp_list[0]
            tag = tmp_list[1]
            sentence_list = sentence.split()
            tag_list = tag.split()

            sent, tags = predict(' '.join(sentence_list))
            tag_list = tag_list[0:len(tags)]

            for index, tag in enumerate(tag_list):
                true_entity, true_relation = get_entity_and_relation(tag)
                predicted_entity, predicted_relation = get_entity_and_relation(tags[index])

                if true_entity is None or predicted_entity is None:
                    continue
                true_entity_type = true_entity.split('_')[-1] if true_entity != 'O' else ''
                predicted_entity_type = predicted_entity.split('_')[-1] if predicted_entity != 'O' else ''

                if true_entity != 'O':
                    if true_entity == predicted_entity:
                        if true_entity_type in entity_counts: entity_counts[true_entity_type]['TP'] += 1
                    else:
                        if true_entity_type in entity_counts: entity_counts[true_entity_type]['FN'] += 1
                else:
                    if predicted_entity != 'O':
                        if predicted_entity_type in entity_counts: entity_counts[predicted_entity_type]['FP'] += 1

                if true_relation != '':
                    if true_relation == predicted_relation:
                        if true_relation in relation_counts: relation_counts[true_relation]['TP'] += 1
                    else:
                        if true_relation in relation_counts: relation_counts[true_relation]['FN'] += 1
                else:
                    if predicted_relation != '':
                        if predicted_relation in relation_counts: relation_counts[predicted_relation]['FP'] += 1
        except Exception as e:
            continue

    print("\n-----------------实体评估结果---------------------")
    for true_entity_type in entity_counts:
        TP = entity_counts[true_entity_type]["TP"]
        FP = entity_counts[true_entity_type]["FP"]
        FN = entity_counts[true_entity_type]["FN"]
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        F1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        print(f"{true_entity_type}: P={precision * 100:.2f}%, R={recall * 100:.2f}%, F1={F1 * 100:.2f}%")

    print("\n-----------------关系评估结果---------------------")
    for relation_type in relation_counts:
        TP = relation_counts[relation_type]["TP"]
        FP = relation_counts[relation_type]["FP"]
        FN = relation_counts[relation_type]["FN"]
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        F1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        print(f"{relation_type}: P={precision * 100:.2f}%, R={recall * 100:.2f}%, F1={F1 * 100:.2f}%")

    model.train()


@paddle.no_grad()
def evaluate_v1(model, metric, data_loader):
    model.eval()
    metric.reset()
    for input_ids, seg_ids, lens, labels in data_loader:
        preds = model(input_ids, seg_ids, lengths=lens)
        n_infer, n_label, n_correct = metric.compute(lens, preds, labels)
        metric.update(n_infer.numpy(), n_label.numpy(), n_correct.numpy())

    precision, recall, f1_score = metric.accumulate()
    print("[EVAL] Precision: %f - Recall: %f - F1: %f" % (precision, recall, f1_score))
    model.train()
    return f1_score


# ### 8、模型训练

print(f"Start training model: BERT-BiLSTM-MAR-CRF ...")
global_step = 0
best_f1 = 0

for epoch in range(num_train_epochs):
    for step, batch in enumerate(train_data_loader):
        global_step += 1
        input_ids, token_type_ids, lengths, labels = batch
        loss = model(input_ids, token_type_ids, lengths=lengths, labels=labels)
        avg_loss = paddle.mean(loss)

        if global_step % logging_steps == 0:
            print("global step %d, epoch: %d, batch: %d, loss: %f, speed: %.2f step/s"
                  % (global_step, epoch, step, avg_loss,
                     logging_steps / (time.time() - tic_train)))
            tic_train = time.time()

        avg_loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.clear_grad()

    print(f"-----------------Epoch {epoch} Evaluation---------------------")
    f1 = evaluate_v1(model, metric, dev_data_loader)

    if f1 > best_f1:
        print(f"New Best F1: {f1:.4f} (Previous: {best_f1:.4f}) -> Saving Model")
        model_path = os.path.join(output_dir, "model_best.pdparams")
        paddle.save(model.state_dict(), model_path)
        best_f1 = f1

        # 只有在模型性能较好时才进行详细的分类评估，节省时间
        if f1 >= 0.3:  # 降低了门槛以便你能看到输出
            evaluate_classification(model, '../../data/dev.txt')

tokenizer.save_pretrained(output_dir)
print("Training Completed.")