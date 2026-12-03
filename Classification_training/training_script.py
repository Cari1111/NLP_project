import torch
import os
import copy
import pickle
from datasets import load_from_disk
from transformers import BertTokenizer, BertModel, BertForSequenceClassification

from Trainer import ClassificationTrainer, Classification_CLS_last_Trainer


print('======================================================')

IDENTIFIER_STR = os.environ["C_IDENTIFIER_STR"]
print('IDENTIFIER_STR:', IDENTIFIER_STR)

DATASET = os.environ.get('C_DATASET')
print('DATASET:', DATASET)

EVALUATION_DATASETS = [model.split() for model in os.environ.get('C_EVALUATION_DATASETS').split('\n') if len(model)>0]
print('EVALUATION_DATASETS:', EVALUATION_DATASETS)

TEXT_FIELD = os.environ.get('C_TEXT_FIELD')
print('TEXT_FIELD:', TEXT_FIELD)

LABEL_FIELD = os.environ.get('C_LABEL_FIELD')
print('LABEL_FIELD:', LABEL_FIELD)

EPOCHS = int(os.environ.get('C_EPOCHS'))
print('EPOCHS:', EPOCHS)

MAX_TRAIN_SAMPLES = int(os.environ.get('C_MAX_TRAIN_SAMPLES'))
print('MAX_TRAIN_SAMPLES:', MAX_TRAIN_SAMPLES)

NUM_EVALS_FIRST_EPOCH = int(os.environ.get('C_NUM_EVALS_FIRST_EPOCH'))
print('NUM_EVALS_FIRST_EPOCH:', NUM_EVALS_FIRST_EPOCH)

LR = [float(x) for x in os.environ.get('C_LR').split(' ') if len(x)>0]

NUM_HIDDEN_LAYERS = int(os.environ.get('C_NUM_HIDDEN_LAYERS'))
OUTPUT_FEATURES = int(os.environ.get('C_OUTPUT_FEATURES'))
HIDDEN_NODES = 768 #*len(TEXT_FIELD)
CLASSIFIER = torch.nn.Sequential(
    *(torch.nn.Linear(in_features=HIDDEN_NODES, out_features=HIDDEN_NODES, bias=True) for _ in range(NUM_HIDDEN_LAYERS)),
    torch.nn.Linear(in_features=HIDDEN_NODES, out_features=OUTPUT_FEATURES, bias=True)
)
print('CLASSIFIER:', CLASSIFIER, CLASSIFIER.state_dict())

MODELS = [model.split() for model in os.environ.get('C_MODELS').split('\n') if len(model)>0]
print('MODELS:', MODELS)

print('======================================================')


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
print('Device:', device)

dataset = load_from_disk(DATASET)
print(dataset, dataset['train'][0])

train_dataset = dataset['train'].shuffle().take(MAX_TRAIN_SAMPLES)
print(train_dataset)

evaluation_datasets = [(name, load_from_disk(path)[split]) for name, split, path in EVALUATION_DATASETS]
evaluation_datasets.append(('test_split', dataset['test']))
if 'validation' in dataset:
    evaluation_datasets.append(('validation_split', dataset['validation']))
print(evaluation_datasets)
for name, d in evaluation_datasets:
    print(name, set(d['label']))
print('train_split', set(dataset['train']['label']))

tok: BertTokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
losses: dict[str, list[int]] = dict()
evaluations: dict[str, dict] = dict()
evaluations_1st_epoch: dict[str, dict] = dict()
old_info = dict()

if os.path.isfile(f'results/{IDENTIFIER_STR}.dat'):
    with open(f'results/{IDENTIFIER_STR}.dat', 'rb') as f:
        data = pickle.load(f)
    losses = data['losses']
    evaluations = data['evaluations']
    evaluations_1st_epoch = data['evaluations_1st_epoch']
    old_info = data['info']
    print('Opend file and loaded previous data')

for lr in LR:
    losses[lr] = dict()
    evaluations[lr] = dict()
    evaluations_1st_epoch[lr] = dict()

    for model, path in MODELS:
        print('======================================================')
        print(model, path)
        id_str = IDENTIFIER_STR + '_' + model
        print(id_str)
        classification_model = BertForSequenceClassification.from_pretrained(path, num_labels=OUTPUT_FEATURES)
        #print('orig_classifier:', classification_model.classifier, classification_model.classifier.state_dict())
        #classification_model.classifier = copy.deepcopy(CLASSIFIER)
        #print(classification_model.bert.pooler)
        print('======================================================')

        classification_trainer = ClassificationTrainer(
            model=classification_model,
            ds=train_dataset,
            tokenizer=tok,
            identifier_str=id_str,
            n_evals_first_epoch=NUM_EVALS_FIRST_EPOCH,
            text_field=TEXT_FIELD,
            label_field=LABEL_FIELD,
            evaluation_datasets=evaluation_datasets,
            lr=lr
        )

        classification_trainer.train(EPOCHS, batch_size=32)

        losses[lr][model] = classification_trainer.losses
        evaluations[lr][model] = classification_trainer.evaluation_reports
        evaluations_1st_epoch[lr][model] = classification_trainer.evaluation_reports_1st_epoch

        with open(f'results/{IDENTIFIER_STR}.dat', 'wb') as f:
            pickle.dump({
                'losses': losses,
                'evaluations': evaluations,
                'evaluations_1st_epoch': evaluations_1st_epoch,
                'info': {
                    'IDENTIFIER_STR': IDENTIFIER_STR,
                    'DATASET': DATASET,
                    'DATASET_INFO': str(dataset),
                    'EVALUATION_DATASETS': EVALUATION_DATASETS,
                    'EVALUATION_DATASETS_INFO': {name: str(ds) for name, ds in evaluation_datasets},
                    'EPOCHS': EPOCHS,
                    'MAX_TRAIN_SAMPLES': MAX_TRAIN_SAMPLES,
                    'LR': LR,
                    'NUM_EVALS_FIRST_EPOCH': NUM_EVALS_FIRST_EPOCH,
                    'NUM_HIDDEN_LAYERS': NUM_HIDDEN_LAYERS,
                    'OUTPUT_FEATURES': OUTPUT_FEATURES,
                    'CLASSIFIER': str(CLASSIFIER),
                    'OLD_INFO': old_info
                }
            }, f)

        print('======================================================')

    # classification_evaluation = Classification_Evaluation(
    #     model=classification_model,
    #     ds=dataset,
    #     tokenizer=tok,
    #     identifier_str=IDENTIFIER_STR,
    #     label_field=LABEL_FIELD
    # )
    # print('Train evaluation')
    # classification_evaluation.evaluate('train')
    # print('Test evaluation')
    # classification_evaluation.evaluate('test')

