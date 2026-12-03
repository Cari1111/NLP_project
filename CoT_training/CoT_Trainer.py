# pip install -q transformers datasets accelerate torch==2.* sentencepiece
import random, torch, os
import numpy as np
import pickle
from dataclasses import dataclass
from typing import Dict, List
from datasets import DatasetDict
from datasets.arrow_dataset import Dataset
from transformers import BertTokenizer, BertForMaskedLM, BertForSequenceClassification
from torch.utils.data import default_collate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
print('Device:', device)

@dataclass
class GeneratorTrainer:
    bert_model: BertForMaskedLM
    ds: Dataset
    tokenizer: BertTokenizer
    teacher_forcing_percentage: float = 0.8
    version: int = 0
    loss_ignore_index: int = -100

    def __post_init__(self):
        self.model: BertForMaskedLM = torch.nn.DataParallel(self.bert_model)
        self.model.to(device)
        print("Visible GPUs:", torch.cuda.device_count())
        print("Using GPUs:", self.model.device_ids)
        
        self.loss_func = torch.nn.CrossEntropyLoss(ignore_index=self.loss_ignore_index)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-5)
        self.cls_token_tensor = torch.tensor([[self.tokenizer.cls_token_id]])
        self.losses = []
    
    def save(self, name, epoch=None):
        file_name = f'{name}-{epoch}' if epoch else name
        with open(f'models/{name}-losses.dat', 'wb') as f:
            pickle.dump(self.losses, f)
        self.bert_model.save_pretrained(f'models/{file_name}-model')
        print(f'models/{name}-losses.dat', f'models/{file_name}-model')

    def tokenize(self, features: List[Dict]) -> tuple[torch.Tensor, torch.Tensor]:
        questions = self.tokenizer(features["source"], add_special_tokens=False, return_tensors='pt', padding=True).to(device)
        answers = self.tokenizer(features["rationale"], add_special_tokens=False, return_tensors='pt', padding=True).to(device)
        return questions['input_ids'][0], answers['input_ids'][0]

    def generate_step(self, i: int, questions: torch.Tensor, answers: torch.Tensor, generated_answers: torch.Tensor, cls_token_tensor:torch.Tensor, mask_token_tensor:torch.Tensor, sep_token_tensor:torch.Tensor):
        use_teacher_forcing = (answers is not None) and (i < len(answers)) and (random.random() < self.teacher_forcing_percentage)
        prefix = answers[:i] if use_teacher_forcing else (torch.stack(generated_answers) if len(generated_answers)>0 else torch.tensor([]))

        #print(*(x.size() for x in (cls_token_tensor, questions, prefix, mask_token_tensor, sep_token_tensor)))
        inp = torch.concat((cls_token_tensor, questions, prefix, mask_token_tensor, sep_token_tensor))
        mask_pos = -2
        attention_mask = torch.ones(inp.shape).to(device)
        token_type_ids = torch.concat((torch.zeros((questions.shape[0]+1)), torch.ones((prefix.shape[0]+2)).to(device)))

        #print(*(x.unsqueeze(0).int().size() for x in (inp, token_type_ids, attention_mask)))
        generated = self.model.forward(input_ids=inp.unsqueeze(0).int(), token_type_ids=token_type_ids.unsqueeze(0).int(), attention_mask=attention_mask.unsqueeze(0).int())
        logits = generated.logits.squeeze()[mask_pos]
        #print(*(x.size() for x in (generated.logits, logits)))
        return torch.argmax(logits), logits

    def train(self, epochs, batch_size=1, max_generate_length=200, max_generating_steps=64):
        cls_token_tensor =  torch.tensor([self.tokenizer.cls_token_id]).to(device)
        mask_token_tensor = torch.tensor([self.tokenizer.mask_token_id]).to(device)
        sep_token_tensor = torch.tensor([self.tokenizer.sep_token_id]).to(device)
        special_tokens = (cls_token_tensor, mask_token_tensor, sep_token_tensor)

        for epoch in range(epochs):
            print(f"--------------- Episode {epoch} ---------------")
            self.ds.shuffle()
            for step, sample in enumerate(self.ds):
                questions, answers = self.tokenize(sample)
                if questions.size()[0] < answers.size()[0]: print(f'question: {questions.size()[0]}, answer {answers.size()[0]}', sample)

                generated_answers = []
                logits = []
                max_iter = answers.shape[0]
                for i in range(max_iter):
                    generated_answer, step_logits = self.generate_step(i, questions, answers, generated_answers, *special_tokens)
                    generated_answers.append(generated_answer)
                    logits.append(step_logits)

                    if (i+1) % max_generating_steps == 0 or i+1 == max_iter:
                        iter_training_cycle = (i % max_generating_steps) + 1
                        #print(*(x.size() for x in (torch.stack(logits, dim=-1), answers[i-iter_training_cycle+1: i+1])))
                        self.optimizer.zero_grad()
                        loss = self.loss_func(torch.stack(logits), answers[i-iter_training_cycle+1: i+1])
                        loss.backward()
                        self.optimizer.step()
                        logits = []
                        print(f'{step} - loss: {loss.item()}')
                        self.losses.append(loss.item())


            #self.save(name=f'tmp')
            #print("--------------- saved tmp data ---------------")
            self.save(name=self.version)
            print("--------------- saved data ---------------")

@dataclass
class EncoderTrainer(GeneratorTrainer):
    mask_percentage: float = 0.2

    def __post_init__(self):
        super().__post_init__()

    def tokenize(self, features: List[Dict]) -> tuple[torch.Tensor, torch.Tensor]:
        questions = self.tokenizer.__call__(features["source"], add_special_tokens=False, return_tensors='pt', padding=True).to(device)
        answers = self.tokenizer(features["rationale"], add_special_tokens=False, return_tensors='pt', padding=True).to(device)
        return questions['input_ids'], questions["attention_mask"], answers['input_ids'], answers["attention_mask"]
    
    def create_mask_indexes(self, answers: torch.Tensor, answers_attention: torch.Tensor):
        B = len(answers)
        mask_indexes = answers_attention.bool() & (torch.rand_like(answers.float()) < self.mask_percentage)
        for b in range(B):
            if not mask_indexes[b].any():
                valid = torch.where(answers_attention[b])[0]
                idx = valid[torch.randint(len(valid), (1,))]
                mask_indexes[b, idx] = True
        return mask_indexes
    
    def create_masked_input(self, questions: torch.Tensor, questions_attention: torch.Tensor, answers: torch.Tensor, answers_attention: torch.Tensor):
        B = len(questions)
        mask_indexes = self.create_mask_indexes(answers, answers_attention)
        mask_answers = answers.clone()
        mask_answers[mask_indexes] = self.tokenizer.mask_token_id
        input_ids: torch.Tensor = torch.cat((
            self.tokenizer.cls_token_id*torch.ones((B, 1)),
            questions,
            self.tokenizer.sep_token_id*torch.ones((B, 1)),
            mask_answers,
            self.tokenizer.sep_token_id*torch.ones((B, 1)),
        ), dim=1)
        attention_mask: torch.Tensor = torch.cat((
            torch.ones((B, 1)),
            questions_attention,
            torch.ones((B, 1)),
            answers_attention,
            torch.ones((B, 1))
        ), dim=1)
        answer_start = questions.shape[1] + 2
        token_type_ids = torch.zeros_like(input_ids)
        token_type_ids[:, answer_start:] = 1
        return input_ids.long(), attention_mask.int(), token_type_ids.int(), answer_start, mask_indexes

    def train(self, epochs, max_generate_length=200, max_generating_steps=64, batch_size=32):
        for episode in range(epochs):
            print(f"--------------- Episode {episode} ---------------")
            episode_ds = self.ds.shuffle()
            for step, samples in enumerate(episode_ds.batch(batch_size=batch_size)):
                self.optimizer.zero_grad()
                B = len(samples["source"]) # actual batch size
                questions, questions_attention, answers, answers_attention = self.tokenize(samples)
                input_ids, attention_mask, token_type_ids, answer_start, mask_indexes = self.create_masked_input(questions, questions_attention, answers, answers_attention)
                output = self.model.forward(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
                answer_logits = output.logits[:, answer_start:-1].transpose(1, 2)
                
                labels = answers.clone()
                labels[~mask_indexes] = self.loss_ignore_index
                print(answer_logits.shape, labels.shape)
                loss = self.loss_func(answer_logits, labels)
                loss.backward()
                self.optimizer.step()
                print(step, loss.item())
                self.losses.append(loss.item())

            #self.save(name=f'tmp')
            #print("--------------- saved tmp data ---------------")
            #self.save(name=f'{self.version}-{episode}')
            #print("--------------- saved data ---------------")