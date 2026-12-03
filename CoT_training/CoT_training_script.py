import os
import torch
from datasets import load_from_disk
from transformers import BertTokenizer, BertForMaskedLM

from CoT_Trainer import GeneratorTrainer, EncoderTrainer

IDENTIFIER_STR = os.environ["IDENTIFIER_STR"]
print('IDENTIFIER_STR:', IDENTIFIER_STR)

MASK_PERCENTAGE = float(os.environ.get('MASK_PERCENTAGE'))
print('MASK_PERCENTAGE:', MASK_PERCENTAGE)

TEACHER_FORCING_PERCENTAGE = float(os.environ.get('TEACHER_FORCING_PERCENTAGE'))
print('TEACHER_FORCING_PERCENTAGE:', TEACHER_FORCING_PERCENTAGE)

EPOCHS = int(os.environ.get('EPOCHS'))
print('EPOCHS:', EPOCHS)

BATCH_SIZE = int(os.environ.get('BATCH_SIZE'))
print('BATCH_SIZE:', BATCH_SIZE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# raw_dataset = load_dataset("kaist-ai/CoT-Collection", trust_remote_code=True, split='train[:1000]')
dataset = load_from_disk("../datasets/CoT_preprocessed_short") #"CoT_options" "CoT_ds_small", CoT_preprocessed_short
print("loaded dataset: ", dataset)

name = "bert-base-uncased"     # swap for domain/multilingual BERT as needed
tok: BertTokenizer = BertTokenizer.from_pretrained(name)
model = BertForMaskedLM.from_pretrained('./base_model')

generator_trainer = GeneratorTrainer(model, dataset, tok, teacher_forcing_percentage=TEACHER_FORCING_PERCENTAGE, version=IDENTIFIER_STR) # GeneratorTrainer
#generator_trainer.mask_percentage = MASK_PERCENTAGE
generator_trainer.train(epochs=EPOCHS, max_generating_steps=64, batch_size=BATCH_SIZE)

generator_trainer.save(IDENTIFIER_STR)