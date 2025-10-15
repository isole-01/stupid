#%%
import os

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

import miditok
import transformers
import torch
from trl import GRPOConfig, GRPOTrainer
from symusic import BuiltInSF3
from datasets import Dataset

from mad_processor import MADProcessor
from distance_processor import DistanceProcessor
from discriminator_processor import DiscriminatorRewardProcessor
from tqdm import tqdm
import numpy as np
import random
from processors import RewardManager, ShortClipPenalty, MidiTokToSymusicProcessor, TinySoundfontSynthProcessor, AudioBoxAesRewardProcessor
#%%
os.environ["WANDB_PROJECT"] = "music-grpo"  # name your W&B project
os.environ["WANDB_LOG_MODEL"] = "false"



# set SEED 

SEED=1
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

GRADIENT_ACCUMULATION_STEPS = 1
USE_BF16 = True
NUM_GENERATIONS=32

TEMPERATURE = 1.0
NUM_ITERATIONS = 1
SCALE_REWARDS = True

NUM_TRAIN_STEPS = 800
LEARNING_RATE = 1e-4
SCHEDULE_TYPE = "linear"
BETA = 0.04

MODEL = "piano-4l"
PROMPT_SOURCE = "procedural"
AUDIO_SAVE_INTERVAL = NUM_ITERATIONS*10
SAVE_STEPS = 10
N_EVAL_PROMPTS=100

BATCH_SIZE=32 if "piano" in MODEL else 32

N_PROMPTS = (NUM_TRAIN_STEPS * BATCH_SIZE // NUM_GENERATIONS) * 10

SAMPLE_RATE = 24_000
# SOUNDFONT = "musescore"

REWARD_WEIGHTS = {
    # "MAD": 1.0,
    "NN": 1.0,
    # "KDE": 1.0,
    # "MMD": 0.0,
    # "ENERGY": 1.0,
    # "DISC": 1.0,
    # "short_penalty": -0.5,
}


# get latest checkpoint
OUTPUT_DIR = f"artifacts/chopin/{MODEL}-{PROMPT_SOURCE}/{REWARD_WEIGHTS}-A-{BETA}-{TEMPERATURE}-{NUM_TRAIN_STEPS}-{SCHEDULE_TYPE}-scale-rewards={SCALE_REWARDS}"

# # warn if output dir exists and may be overwritten
# if os.path.exists(OUTPUT_DIR):
#     print(f"Warning: Output directory {OUTPUT_DIR} already exists and may be overwritten.")
#     print("Type 'yes' to continue, or 'no' to abort.")
#     response = input()
#     if response != "yes":
#         raise ValueError("Aborted by user.")
# else:
#     # remove the output dir if it exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

from huggingface_hub import hf_hub_download
import os

SOUNDFONT = os.environ.get("SOUNDFONT", "yamaha")  # "yamaha" or "musescore"

SF_PATH = {
    "musescore": str(BuiltInSF3.MuseScoreGeneral().path(download=True)),
    "yamaha": hf_hub_download(
        repo_id="projectlosangeles/soundfonts4u",
        filename="Yamaha-C5-Salamander-JNv5.1.sf2",
        repo_type="dataset",                     # <-- important
        # token=os.environ.get("HUGGINGFACE_HUB_TOKEN"),  # uncomment if gated/private
    ),
    }[SOUNDFONT]


MAX_COMPLETION_LENGTH = 256
MAX_BEATS = 64
MAX_AUDIO_DURATION = 15

BASE_MODEL_PATH = "lucacasini/metamidipianophi3_4L"
model = transformers.AutoModelForCausalLM.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True, torch_dtype="auto")
tokenizer = miditok.REMI.from_pretrained(BASE_MODEL_PATH)
bar_token = tokenizer.vocab["Bar_None"]
position_zero_token = tokenizer.vocab["Position_0"]
timesignature_tokens = [value for key, value in tokenizer.vocab.items() if key.startswith("TimeSig_")]
tempo_tokens = [value for key, value in tokenizer.vocab.items() if key.startswith("Tempo_")]
pitch_tokens = [value for key, value in tokenizer.vocab.items() if key.startswith("Pitch_")]
velocity_tokens = [value for key, value in tokenizer.vocab.items() if key.startswith("Velocity_")]
duration_tokens = [value for key, value in tokenizer.vocab.items() if key.startswith("Duration_")]


VOCAB_SIZE = model.get_input_embeddings().num_embeddings

def _flt(ids): return [i for i in ids if i < VOCAB_SIZE]

bar_token = bar_token if bar_token < VOCAB_SIZE else 0
position_zero_token = position_zero_token if position_zero_token < VOCAB_SIZE else 0
timesignature_tokens = _flt(timesignature_tokens)
tempo_tokens        = _flt(tempo_tokens)
pitch_tokens        = _flt(pitch_tokens)
velocity_tokens     = _flt(velocity_tokens)
duration_tokens     = _flt(duration_tokens)

# sanity: ensure nothing got emptied
assert all(len(x) > 0 for x in [
    timesignature_tokens, tempo_tokens, pitch_tokens, velocity_tokens, duration_tokens
]), "After filtering, a prompt token pool is empty (tokenizer/model mismatch)."


match PROMPT_SOURCE:
    case "dataset":
        trn_ds = Dataset.load_from_disk("data/dataset_mmd_piano/train")
        trn_ds = trn_ds.shuffle()
        trn_ds = trn_ds.select(range(N_PROMPTS))

        tst_ds = Dataset.load_from_disk("data/dataset_mmd_piano/test")
        tst_ds = tst_ds.shuffle()
        tst_ds = tst_ds.select(range(N_EVAL_PROMPTS))

        max_prompt_length = 4

        def extract_prompt(example):
            tokens = example["tokens"]
            # convert to tokens
            # tokens = tokenizer._ids_to_tokens(token_ids)
            # find first tempo token
            first_tempo_token = None
            for i, token in enumerate(tokens):
                if token.startswith("Tempo_"):
                    first_tempo_token = token
                    break
            # find first timesig token
            first_timesig_token = None
            for i, token in enumerate(tokens):
                if token.startswith("TimeSig_"):
                    first_timesig_token = token
                    break
            prompt_tokens = ["Bar_None"] + [first_timesig_token] + ["Position_0"] + [first_tempo_token]
            # convert to token ids
            prompt_token_ids = tokenizer._tokens_to_ids(prompt_tokens)
            # pad left with PAD tokens until max_prompt_length
            prompt_token_ids = [tokenizer.vocab["PAD_None"]] * (max_prompt_length - len(prompt_token_ids)) + prompt_token_ids
            return {"prompt": prompt_token_ids}

        trn_ds = trn_ds.map(extract_prompt)
        tst_ds = tst_ds.map(extract_prompt)
        
    case "procedural":
        def gen():
            for i in range(N_PROMPTS):
                yield {"prompt": [bar_token, 
                                random.choice(timesignature_tokens), 
                                position_zero_token, 
                                random.choice(tempo_tokens), 
                                random.choice(pitch_tokens), 
                                random.choice(velocity_tokens),
                                random.choice(duration_tokens)]
                    }
        trn_ds = Dataset.from_generator(gen)
        tst_ds = Dataset.from_generator(gen).select(range(N_EVAL_PROMPTS))
        max_prompt_length = len(trn_ds[0]["prompt"])
    case "procedural-no-starting-note":
        def gen():
            for i in range(N_PROMPTS):
                yield {"prompt": [bar_token, 
                                random.choice(timesignature_tokens), 
                                position_zero_token, 
                                random.choice(tempo_tokens), 
                                ]
                    }
        trn_ds = Dataset.from_generator(gen)
        tst_ds = Dataset.from_generator(gen).select(range(N_EVAL_PROMPTS))
        max_prompt_length = len(trn_ds[0]["prompt"])
    case "no prompt":
        def gen():
            for i in range(N_PROMPTS):
                yield {"prompt": [tokenizer.vocab["BOS_None"]]}
        trn_ds = Dataset.from_generator(gen)
        tst_ds = Dataset.from_generator(gen).select(range(N_EVAL_PROMPTS))
        max_prompt_length = len(trn_ds[0]["prompt"])
    case _:
        raise ValueError("Invalid prompt source for piano model")
    
reward_manager = RewardManager(
    processors = [
        MidiTokToSymusicProcessor(tokenizer, is_multitrack=False, max_beats=100),
        TinySoundfontSynthProcessor(SF_PATH, SAMPLE_RATE, MAX_AUDIO_DURATION),
        ShortClipPenalty(threshold_seconds=4.0, key="short_penalty"),
        # MADProcessor(),
        DistanceProcessor(method="nn"),
        # AudioBoxAesRewardProcessor(),
        # DiscriminatorRewardProcessor(),
    ],
    reward_weights = REWARD_WEIGHTS,
    output_dir=OUTPUT_DIR
)



from transformers.processing_utils import ProcessorMixin
import os, torch

class _HFLikeTokenizerShim:
    def __init__(self, midi_tok):
        self._midi_tok = midi_tok
        if isinstance(midi_tok.vocab, list):
            self.pad_token_id = midi_tok.token_to_idx["PAD_None"]
            self.eos_token_id = midi_tok.token_to_idx["EOS_None"]
            self.bos_token_id = midi_tok.token_to_idx["BOS_None"]
        else:
            self.pad_token_id = midi_tok.vocab["PAD_None"]
            self.eos_token_id = midi_tok.vocab["EOS_None"]
            self.bos_token_id = midi_tok.vocab["BOS_None"]
        # TRL only checks that these exist; values can be any string label.
        self.pad_token = "PAD_None"
        self.eos_token = "EOS_None"
        self.bos_token = "BOS_None"

    def decode(self, ids, **kwargs):
        # Return ONE STRING (space-separated tokens), not a list.
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        tokens = self._midi_tok._ids_to_tokens(ids)  # -> List[str]
        return " ".join(tokens)

    def batch_decode(self, batch, **kwargs):
        if isinstance(batch, torch.Tensor):
            batch = batch.tolist()
        return [self.decode(seq, **kwargs) for seq in batch]

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)

class MidiTokenProcessor(ProcessorMixin):
    attributes = ["tokenizer"]
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, midi_tok):
        self._midi_tok = midi_tok
        self.tokenizer = _HFLikeTokenizerShim(midi_tok)  # TRL will read from here
        self.pad_token_id = self.tokenizer.pad_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        self.bos_token_id = self.tokenizer.bos_token_id

    def __call__(self, **kwargs):
        text = kwargs.get("text") or kwargs.get("prompts") or kwargs.get("input_text")
        if text is None:
            raise ValueError(f"MidiTokenProcessor expected one of keys ['text','prompts','input_text'], got {list(kwargs.keys())}")

        # normalize to batch
        if isinstance(text, list) and (len(text) == 0 or isinstance(text[0], int)):
            batch = [text]
        else:
            batch = text

        max_len = max(len(s) for s in batch) if batch else 0
        pad = self.pad_token_id

        ids = [([pad] * (max_len - len(s))) + list(s) for s in batch]
        mask = [([0]   * (max_len - len(s))) + [1] * len(s) for s in batch]

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)

processing_obj = MidiTokenProcessor(tokenizer)
# %%
config = GRPOConfig(
    num_iterations=NUM_ITERATIONS,
    scale_rewards=SCALE_REWARDS,
    temperature=TEMPERATURE,
    output_dir=OUTPUT_DIR,
    max_completion_length=MAX_COMPLETION_LENGTH,
    max_prompt_length=max_prompt_length,
    max_steps=NUM_TRAIN_STEPS,
    learning_rate=LEARNING_RATE,
    report_to="wandb",
    logging_steps=1,
    num_generations=NUM_GENERATIONS,
    per_device_train_batch_size=BATCH_SIZE,
    save_steps=SAVE_STEPS,
    beta=BETA,
    bf16=USE_BF16,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    lr_scheduler_type=SCHEDULE_TYPE,
)


import torch, os, itertools

print("\n=== QUICK SANITY ===")
emb = model.get_input_embeddings()
MODEL_VOCAB = emb.num_embeddings
print("Model vocab_size:", MODEL_VOCAB)

# miditok vocab length (handles dict vs list)
if isinstance(tokenizer.vocab, list):
    MIDITOK_VOCAB = len(tokenizer.vocab)
else:
    MIDITOK_VOCAB = len(tokenizer.vocab)
print("miditok vocab_size:", MIDITOK_VOCAB)

# dataset prompt stats
def _max_in_ds(ds):
    m = -1
    for r in itertools.islice(ds, 100):  # sample first 100 to be quick
        m = max(m, max(r["prompt"]))
    return m
max_trn = _max_in_ds(trn_ds)
max_tst = _max_in_ds(tst_ds)
print("Max prompt id (train first 100):", max_trn)
print("Max prompt id (test first 100):", max_tst)

# processor -> tensors check
proc = processing_obj  # your MidiTokenProcessor
batch_prompts = [trn_ds[i]["prompt"] for i in range(min(8, len(trn_ds)))]
proc_out = proc(text=batch_prompts)
ii = proc_out["input_ids"]
am = proc_out["attention_mask"]
print("Processor batch shape:", tuple(ii.shape))
print("Processor max id:", int(ii.max()))
print("Any ids < 0 ? ", bool((ii < 0).any()))
print("Any ids >= model vocab? ", bool((ii >= MODEL_VOCAB).any()))

# Hook the embedding to fail fast and tell us the exact offender
def _embed_guard(module, inputs):
    x = inputs[0]
    bad = (x < 0) | (x >= module.num_embeddings)
    if bad.any():
        pos = torch.nonzero(bad, as_tuple=False)[0].tolist()
        offending = int(x[tuple(pos)])
        raise RuntimeError(f"[EMBED OOB] id={offending} at index {tuple(pos)}; embedding_size={module.num_embeddings}")

# hook = emb.register_forward_pre_hook(_embed_guard)

# # Minimal generate on the tiny batch so we don't spin up full training
# try:
#     with torch.inference_mode():
#         out = model.generate(
#             input_ids=ii.to(model.device),
#             attention_mask=am.to(model.device),
#             max_new_tokens=2,
#             do_sample=True,
#             temperature=1.0,
#             pad_token_id=getattr(model.config, "pad_token_id", None),
#             eos_token_id=getattr(model.config, "eos_token_id", None),
#             bos_token_id=getattr(model.config, "bos_token_id", None),
#         )
#     print("Mini-generate OK. Output shape:", tuple(out.shape), "max id in out:", int(out.max().cpu()))
# except Exception as e:
#     print("Mini-generate raised:", repr(e))
# finally:
#     hook.remove()

print("=== END SANITY ===\n")


trainer = GRPOTrainer(
    model=model,
    reward_funcs=reward_manager,
    args =  config,
    train_dataset=trn_ds,
    processing_class=processing_obj,
    eval_dataset=tst_ds,

)
# save model
trainer.train()
trainer.save_model()