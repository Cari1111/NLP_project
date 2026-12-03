import os
import torch
from datasets import load_from_disk
from transformers import BertTokenizer, BertForMaskedLM, BertConfig, BertLMHeadModel 

from CoT_Trainer_RL import AutoregressiveTrainer, RL_Trainer, AutoregressiveLMHeadTrainer, RL_Encoder_Trainer

IDENTIFIER_STR = os.environ["IDENTIFIER_STR"]
print('IDENTIFIER_STR:', IDENTIFIER_STR)

MODEL = os.environ["MODEL"]
print('MODEL:', MODEL)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# raw_dataset = load_dataset("kaist-ai/CoT-Collection", trust_remote_code=True, split='train[:1000]')
dataset = load_from_disk("../datasets/CoT_preprocessed_short") #"CoT_ds_small"
print("loaded dataset: ", dataset)

name = "bert-base-uncased"     # swap for domain/multilingual BERT as needed
tok: BertTokenizer = BertTokenizer.from_pretrained(name)

#config = BertConfig.from_pretrained(name)
#config.is_decoder = True
model = BertLMHeadModel.from_pretrained(MODEL)

trainer = RL_Encoder_Trainer(model, dataset, tok, teacher_forcing_percentage=1, version=IDENTIFIER_STR) # GeneratorTrainer
trainer.train(epochs=1, max_generating_steps=64)

trainer.save(IDENTIFIER_STR)