import os

os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1"

import miditok
import transformers
import torch
from symusic import BuiltInSF3
from datasets import Dataset
from tqdm import tqdm
import numpy as np
import random
from processors import  MidiTokToSymusicProcessor, TinySoundfontSynthProcessor, MidiTokenProcessor
from huggingface_hub import hf_hub_download
import os

SEED=1
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


MODEL = "piano-4l"
PROMPT_SOURCE = "procedural"

N_PROMPTS = 1000
N_EVAL_PROMPTS=10
SAMPLE_RATE = 24_000



SOUNDFONT = "yamaha" 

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device).eval()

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






processing_obj = MidiTokenProcessor(tokenizer)


proc = processing_obj  # your MidiTokenProcessor



# How many pieces to make & where to put them
N_TO_GENERATE = 4000  # or set an int, e.g. 20
OUT_DIR = "generated_audio"
os.makedirs(OUT_DIR, exist_ok=True)

# Reuse your processors directly
midi_proc = MidiTokToSymusicProcessor(tokenizer, is_multitrack=False, max_beats=MAX_BEATS)
synth_proc = TinySoundfontSynthProcessor(SF_PATH, SAMPLE_RATE, MAX_AUDIO_DURATION)

def _save_audio_mp3_or_wav(stereo_float, sr, path_no_ext):
    """
    Save stereo float32 audio (2, samples). Prefer MP3 via pydub/ffmpeg; fallback to WAV via soundfile.
    """
    try:
        from pydub import AudioSegment
        a = np.clip(stereo_float, -1.0, 1.0)
        a_i16 = (a.T * 32767.0).astype(np.int16)  # (samples, 2)
        seg = AudioSegment(
            data=a_i16.tobytes(),
            sample_width=2,
            frame_rate=sr,
            channels=2,
        )
        mp3_path = f"{path_no_ext}.mp3"
        seg.export(mp3_path, format="mp3", bitrate="192k")
        return mp3_path
    except Exception:
        import soundfile as sf
        wav_path = f"{path_no_ext}.wav"
        sf.write(wav_path, np.clip(stereo_float, -1, 1).T, sr, subtype="PCM_16")
        return wav_path

for i in tqdm(range(N_TO_GENERATE), desc="Generating"):
    # 1) take a prompt from your procedural dataset
    prompt = trn_ds[i % len(trn_ds)]["prompt"]

    # 2) pack to tensors using your MidiTokenProcessor
    batch = processing_obj(text=[prompt])
    input_ids = batch["input_ids"].to(model.device)
    attention_mask = batch["attention_mask"].to(model.device)

    # 3) sample from the model
    with torch.no_grad():
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_COMPLETION_LENGTH,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            pad_token_id=getattr(model.config, "pad_token_id", None),
            eos_token_id=getattr(model.config, "eos_token_id", None),
            bos_token_id=getattr(model.config, "bos_token_id", None),
        )

    # 4) tokens -> symusic -> audio using your existing processors
    ids = gen[0].cpu().tolist()
    records = [{"prompt_and_completion": torch.tensor(ids, dtype=torch.long)}]
    records = midi_proc(records)   # adds "sm" and "sm_duration"
    records = synth_proc(records)  # adds "audio", "sample_rate", "audio_duration"

    sm = records[0]["sm"]
    audio = records[0]["audio"]

    # 5) save MIDI + audio
    stem = os.path.join(OUT_DIR, f"sample_{i:03d}")
    # sm.dump_midi(stem + ".mid")
    audio_path = _save_audio_mp3_or_wav(audio, SAMPLE_RATE, stem)
    print(f"saved {audio_path} and {stem+'.mid'}")