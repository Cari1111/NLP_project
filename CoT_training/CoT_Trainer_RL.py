import random, torch
import torch.nn.functional as F
import numpy as np
import pickle
import copy
from dataclasses import dataclass
from typing import Dict, List
from datasets import DatasetDict
from datasets.arrow_dataset import Dataset
from transformers import BertTokenizer, BertForMaskedLM, BertForSequenceClassification, BertLMHeadModel
from torch.utils.data import default_collate
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

from CoT_Trainer import GeneratorTrainer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
print('Device:', device)

@dataclass
class AutoregressiveTrainer(GeneratorTrainer):

    def diagonal_mask_sample(self, question: torch.Tensor, answer: torch.Tensor):
        Q, A = question.shape[0], answer.shape[0]
        answer_inputs = torch.full((A, A+1), self.tokenizer.pad_token_id)

        # Lower-triangular copy of target tokens
        rows = torch.arange(A)[:, torch.newaxis]
        cols = torch.arange(A)
        lower_triangle = cols < rows
        answer_inputs[:,:-1][lower_triangle] = answer.expand(A, -1)[lower_triangle]

        # Place MASK token on the diagonal position
        answer_inputs[torch.arange(A), torch.arange(A)] = self.tokenizer.mask_token_id
        answer_inputs[torch.arange(A), torch.arange(A)+1] = self.tokenizer.sep_token_id

        answer_start = Q+2

        input_ids = torch.cat((
            torch.full((A, 1), self.tokenizer.cls_token_id),
            question.expand(A, -1), 
            torch.full((A, 1), self.tokenizer.sep_token_id), 
            answer_inputs), dim=1).long()
        
        attention_mask = (input_ids != self.tokenizer.pad_token_id).int()

        token_type_ids = torch.zeros_like(input_ids)
        token_type_ids[:, answer_start:] = 1

        mask_tokens_y_pos = torch.arange(A)+answer_start

        return input_ids, attention_mask, token_type_ids, mask_tokens_y_pos



    def train(self, epochs, max_generate_length=200, max_generating_steps=64):

        for epoch in range(epochs):
            print(f"--------------- Episode {epoch} ---------------")
            self.ds.shuffle()
            for step, sample in enumerate(self.ds):
                questions, answers = self.tokenize(sample)
                #print(f'question: {questions.size()[0]}, answer {answers.size()[0]}', sample)

                input_ids, attention_mask, token_type_ids, mask_tokens_y_pos = self.diagonal_mask_sample(questions, answers)

                for idxs in torch.arange(input_ids.shape[0]).split(max_generating_steps):
                    self.optimizer.zero_grad()
                    output = self.model.forward(input_ids=input_ids[idxs], attention_mask=attention_mask[idxs], token_type_ids=token_type_ids[idxs])

                    logits = output.logits[torch.arange(len(idxs)), mask_tokens_y_pos[idxs]]

                    loss = self.loss_func.forward(logits, answers[idxs])
                    loss.backward()
                    self.optimizer.step()

                    print(f'{step} - loss: {loss.item()}')
                    self.losses.append(loss.item())

                if ((step+1) % 500) == 0:
                    self.save(name=f'tmp')
                    print("--------------- saved tmp data ---------------")
                    self.save(name=f'{self.version}-{epoch}')
                    print("--------------- saved data ---------------")

class AutoregressiveLMHeadTrainer(GeneratorTrainer):
    def train(self, epochs, max_generate_length=200, max_generating_steps=64):
        self.model: BertLMHeadModel
        print(self.bert_model.cls)
        for epoch in range(epochs):
            print(f"--------------- Episode {epoch} ---------------")
            self.ds.shuffle()
            for step, sample in enumerate(self.ds):
                #print(f'question: {questions.size()[0]}, answer {answers.size()[0]}', sample)
                self.optimizer.zero_grad()
                input = self.tokenizer(sample["source"], sample["rationale"], return_tensors='pt', padding=True).to(device)
                
                answer_start = (input["token_type_ids"][0] == 1).nonzero()[0].item()
                labels = input["input_ids"].clone()
                labels[:,:answer_start] = self.loss_ignore_index

                output = self.model.forward(**input, labels=labels)
                output.loss.backward()
                self.optimizer.step()

                print(f'{step} - loss: {output.loss.item()}')
                self.losses.append(output.loss.item())

                if ((step+1) % 500) == 0:
                    self.save(name=f'tmp')
                    print("--------------- saved tmp data ---------------")
                    self.save(name=f'{self.version}-{epoch}')
                    print("--------------- saved data ---------------")

@dataclass
class RL_Trainer(AutoregressiveTrainer):
    max_input_len = 500
    sampling_temprature = 0.8
    generation_group_size = 8
    epsilon = 1e-8
    clipping_epsilon = 0.1
    length_penalty_factor = 0.05
    reference_model: BertLMHeadModel = None

    def __post_init__(self):
        super().__post_init__()
        self.update_ref_model()
    
    def update_ref_model(self):
        self.reference_model = copy.deepcopy(self.model)
        self.reference_model.eval()
        for p in self.reference_model.parameters():
            p.requires_grad_(False)

    def create_generative_model_input(self, question, answer):
        input_ids = torch.cat((
            torch.full((1, ), self.tokenizer.cls_token_id, dtype=torch.long),
            question,
            torch.full((1, ), self.tokenizer.sep_token_id, dtype=torch.long),
            answer,
            torch.full((1, ), self.tokenizer.mask_token_id, dtype=torch.long),
        ))
        attention_mask = torch.ones_like(input_ids) 
        token_type_ids = torch.zeros_like(input_ids)
        token_type_ids[len(question)+2:] = 1
        return {'input_ids': input_ids[torch.newaxis, :], 'attention_mask': attention_mask[torch.newaxis, :], 'token_type_ids': token_type_ids[torch.newaxis, :]}   

    def generate(self, question, answer_len=None):
        max_generate_length = min(int(1.5*answer_len), self.max_input_len-len(question)) if answer_len else self.max_input_len-len(question)
        #print(max_generate_length)
        answer_tokens = torch.zeros(max_generate_length, dtype=torch.long)
        answer_log_probs = torch.zeros(max_generate_length)
        with torch.no_grad():
            for i in range(max_generate_length):
                model_input = self.create_generative_model_input(question, answer_tokens[:i])
                output = self.reference_model.forward(**model_input)
                dist = torch.distributions.Categorical(logits=output.logits[0,-1] / self.sampling_temprature)
                answer_tokens[i] = dist.sample().detach()
                answer_log_probs[i] = dist.log_prob(answer_tokens[i]).detach()
                if answer_tokens[i] == self.tokenizer.sep_token_id:
                    return answer_tokens[:i+1], answer_log_probs[:i+1]
        #print(answer_tokens.shape, answer_log_probs.shape)
        return answer_tokens.to(device), answer_log_probs.to(device)
    
    def generate_best(self, question):
        max_generate_length = self.max_input_len-len(question)
        answer_tokens = torch.zeros(max_generate_length, dtype=torch.long)
        answer_log_probs = torch.zeros(max_generate_length)
        with torch.no_grad():
            for i in range(max_generate_length):
                model_input = self.create_generative_model_input(question, answer_tokens[:i])
                output = self.reference_model.forward(**model_input)
                dist = torch.distributions.Categorical(logits=output.logits[0,-1] / self.sampling_temprature)
                answer_tokens[i] = torch.argmax(output.logits[0,-1])
                answer_log_probs[i] = dist.log_prob(answer_tokens[i]).detach()
                if answer_tokens[i] == self.tokenizer.sep_token_id:
                    return answer_tokens[:i+1], answer_log_probs[:i+1]
        #print(answer_tokens.shape, answer_log_probs.shape)
        return answer_tokens.to(device), answer_log_probs.to(device)


    def get_log_probs(self, question: torch.Tensor, generated_answers: list[torch.Tensor]):
        answers_log_probs = []
        with torch.amp.autocast(device_type="cuda"):
            for answer in generated_answers:
                input_ids, attention_mask, token_type_ids, mask_tokens_y_pos = self.diagonal_mask_sample(question, answer)
                outputs = self.model(input_ids, attention_mask, token_type_ids)
                answer_logits = outputs.logits[torch.arange(len(answer)), mask_tokens_y_pos]
                log_probs = F.log_softmax(answer_logits/ self.sampling_temprature, dim=-1)
                answers_log_probs.append(torch.gather(log_probs, -1, answer.unsqueeze(-1)).squeeze(-1).to(device))
                torch.cuda.empty_cache()
        return answers_log_probs


    def reward(self, correct_answer, answers):
        smooth = SmoothingFunction().method1
        correct_answer_str = self.token_ids_to_token_str(correct_answer)
        rewards = []
        for answer in answers:
            answer_str = self.token_ids_to_token_str(answer)
            bleu_score = sentence_bleu([correct_answer_str], answer_str, smoothing_function=smooth)
            length_score = self.length_penalty_factor * abs(len(answer)/len(correct_answer)-1)
            rewards.append(bleu_score - length_score)
        return torch.Tensor(rewards).to(device)
    
    def token_ids_to_token_str(self, tokens):
         return self.tokenizer.convert_ids_to_tokens(tokens)

    def tokens_to_str(self, tokens):
        return self.tokenizer.convert_tokens_to_string(self.tokenizer.convert_ids_to_tokens(tokens))


    def train(self, epochs, max_generate_length=200, max_generating_steps=64):
        self.model.train()
        self.model: BertLMHeadModel
        self.bert_model.gradient_checkpointing_enable()
        for epoch in range(epochs):
            print(f"--------------- Episode {epoch} ---------------")
            self.ds.shuffle()
            for step, sample in enumerate(self.ds):
                self.optimizer.zero_grad()
                question, answer = self.tokenize(sample)
                #print(f'question: {questions.size()[0]}, answer {answers.size()[0]}', sample)
                generated_answers = [self.generate(question) for _ in range(self.generation_group_size)]
                generated_tokens, generated_log_probs = [x[0] for x in generated_answers], [x[1] for x in generated_answers]
                print(sample['rationale'], '----\n')
                print(*(self.tokens_to_str(x) for x in generated_tokens), sep='\n----\n')

                rewards = self.reward(answer, generated_tokens)
                print(rewards)

                advantage = ((rewards - torch.mean(rewards))/(torch.std(rewards) + self.epsilon)).unsqueeze(1)
                autoregressive_log_probs = self.get_log_probs(question, generated_tokens)
                new_log_probs = torch.nn.utils.rnn.pad_sequence(autoregressive_log_probs, batch_first=True, padding_value=0)
                old_log_probs = torch.nn.utils.rnn.pad_sequence(generated_log_probs, batch_first=True, padding_value=0)
                ratio = torch.exp(new_log_probs - old_log_probs)
                print(old_log_probs[0][:10])
                print(new_log_probs[0][:10])

                print(advantage.sum(), (ratio*advantage).sum(), (torch.clip(ratio, 1-self.clipping_epsilon, 1 + self.clipping_epsilon)*advantage).sum())
                print(torch.min(ratio*advantage, torch.clip(ratio, 1-self.clipping_epsilon, 1 + self.clipping_epsilon)*advantage).sum())
                loss_per_token = -torch.min(ratio*advantage, torch.clip(ratio, 1-self.clipping_epsilon, 1 + self.clipping_epsilon)*advantage)
                print(loss_per_token.shape, loss_per_token.sum(), ratio.mean())
                loss = loss_per_token.sum()
                loss.backward()
                self.optimizer.step()

                print(step, loss.item(), ratio.abs().mean())

            self.save(name=f'tmp')
            print("--------------- saved tmp data ---------------")
            self.save(name=f'{self.version}-{epoch}')
            print("--------------- saved data ---------------")

@dataclass
class RL_Encoder_Trainer(RL_Trainer):

    def get_log_probs(self, question: torch.Tensor, generated_answers: list[torch.Tensor], refrence_model=False):
        answers_tensor = torch.nn.utils.rnn.pad_sequence(generated_answers, batch_first=True, padding_value=self.tokenizer.pad_token_id) 
        S = answers_tensor.shape[0] 
        input_ids = torch.cat(( 
            torch.full((S, 1), self.tokenizer.cls_token_id, dtype=torch.long), 
            question.unsqueeze(0).expand(S, -1), 
            torch.full((S, 1), self.tokenizer.sep_token_id, dtype=torch.long), 
            answers_tensor, ), dim=1) 
        attention_mask = (input_ids != self.tokenizer.pad_token_id).int() 
        token_type_ids = torch.zeros_like(input_ids) 
        token_type_ids[:, -answers_tensor.shape[1]:] = 1 
        if refrence_model:
            with torch.no_grad():
                outputs = self.reference_model.forward(input_ids.detach(), attention_mask.detach(), token_type_ids.detach())
                logits = outputs.logits.detach()
        else:
            outputs = self.model.forward(input_ids, attention_mask, token_type_ids) 
            logits = outputs.logits
        log_probs = F.log_softmax(logits, dim=-1)
        answer_log_probs = torch.gather(log_probs[:, -answers_tensor.shape[1]:], -1, answers_tensor.unsqueeze(-1)).squeeze(-1)
        return answer_log_probs, attention_mask[:,-answers_tensor.shape[1]:]

    def train(self, epochs, max_generate_length=200, max_generating_steps=64):
        self.model.train()
        self.model: BertLMHeadModel
        self.bert_model.gradient_checkpointing_enable()
        for epoch in range(epochs):
            print(f"--------------- Episode {epoch} ---------------")
            self.ds.shuffle()
            for step, sample in enumerate(self.ds):
                self.optimizer.zero_grad()
                question, answer = self.tokenize(sample)
                #print(f'question: {questions.size()[0]}, answer {answers.size()[0]}', sample)
                #print(answer.shape)
                generated_tokens = [self.generate(question, answer_len=answer.shape[0])[0] for _ in range(self.generation_group_size)]

                rewards = self.reward(answer, generated_tokens)
                #print('Question: ', self.tokens_to_str(question))
                #print('Original: ', sample['rationale'])
                #print('Original_to_tokens: ', self.tokens_to_str(answer), '\n----')
                #best_generation = self.generate_best(question)[0]
                #best_generation_text = self.tokens_to_str(best_generation)
                #print('Best: ', self.reward(answer, [best_generation]), best_generation_text, '\n----')
                #print(*(f'{r}: \t {self.tokens_to_str(x)}' for x, r in zip(generated_tokens, rewards)), sep='\n')

                advantage = ((rewards - torch.mean(rewards))/(torch.std(rewards) + self.epsilon)).unsqueeze(1)
                new_log_probs, attention_mask = self.get_log_probs(question, generated_tokens)
                old_log_probs, attention_mask = self.get_log_probs(question, generated_tokens, refrence_model=True)
                ratio = torch.exp(new_log_probs - old_log_probs)

                loss_per_token = -attention_mask*torch.min(ratio*advantage, torch.clip(ratio, 1-self.clipping_epsilon, 1 + self.clipping_epsilon)*advantage)
                loss = loss_per_token.sum() / attention_mask.sum()
                loss.backward()
                self.optimizer.step()
                if (step+1) % 1000 == 0:
                    self.update_ref_model()
                    self.save(name=f'tmp')
                    print("--------------- saved tmp data ---------------")
                    self.save(name=f'{self.version}-{epoch}')
                    print("--------------- saved data ---------------")

                print(step, loss.item())
                self.losses.append(loss.item())

            self.update_ref_model()
            self.save(name=f'tmp')
            print("--------------- saved tmp data ---------------")
            self.save(name=f'{self.version}-{epoch}')
            print("--------------- saved data ---------------")