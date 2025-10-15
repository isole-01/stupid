
import datetime
import os
import tempfile
import threading
from transformers.processing_utils import ProcessorMixin

import einops
import muspy
import numpy as np
import symusic
import tinysoundfont
import torch
from datasets import Dataset
from joblib import Parallel, delayed, parallel_backend
from symusic import Synthesizer, dump_wav
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor
from torch.nn.utils.rnn import pad_sequence

from audiobox_aesthetics.infer import initialize_predictor
from util import crop_sm, sm_seconds

class RewardManager:
    def __init__(self, processors, reward_weights, output_dir):
        """
        Initialize reward manager with rendering and reward functions.
        """
        self.processors = processors
        self.reward_weights = reward_weights
        self.global_reward_step = 0
        self.output_dir = output_dir
        self.audio_save_interval = 10
        self.__name__ = "RewardManager"

    def reset(self):
        self.global_reward_step = 0

    def __call__(self, completions, prompts, return_records=False, **kwargs,):
        # Prefer id lists that TRL passes in kwargs; fall back to positional args.
        comp_ids = kwargs.get("completion_ids_list",
                kwargs.get("completion_ids", completions))
        prompt_ids = kwargs.get("prompt_token_ids",
                    kwargs.get("prompt_ids", prompts))

        # Guard: must be IDs, not decoded strings
        if isinstance(comp_ids, list) and comp_ids and isinstance(comp_ids[0], str):
            raise ValueError("RewardManager expected completion ids but got strings. Make sure TRL passes completion_ids or completion_ids_list.")
        if isinstance(prompt_ids, list) and prompt_ids and isinstance(prompt_ids[0], str):
            raise ValueError("RewardManager expected prompt ids but got strings.")

        # Convert each example to 1D long tensors
        comp_list   = [torch.tensor(x, dtype=torch.long) for x in comp_ids]
        prompt_list = [torch.tensor(x, dtype=torch.long) for x in prompt_ids]

        # Concatenate per-sample (prompts + completions), then pad to a batch
        seqs = [torch.cat([p, c], dim=0) for p, c in zip(prompt_list, comp_list)]
        lengths = [len(s) for s in seqs]

        # Use your tokenizer’s pad id if you have it; default to 0
        PAD = kwargs.get("pad_token_id", 0)
        padded = pad_sequence(seqs, batch_first=True, padding_value=PAD)  # [B, T_max]

        # Slice back to true lengths for each record so downstream tokenizers
        # don’t have to deal with PADs (keeps your existing processors unchanged)
        seq_rows = [padded[i, :lengths[i]] for i in range(len(seqs))]

        records = [{
            "completion": completion,
            "prompt": prompt,
            "prompt_and_completion": pac,  # 1D tensor per sample, no padding
            "normalized_rewards": {},
            "reward_step": self.global_reward_step,
        } for completion, prompt, pac in zip(completions, prompts, seq_rows)]


        # add index
        records = [{"idx": i, **record} for i, record in enumerate(records)]
        # add full seqs
        # take time of each process
        time_taken = []
        for processor in self.processors:
            start = datetime.datetime.now()
            records = processor(records)
            end = datetime.datetime.now()
            time_taken.append((processor.__class__.__name__, end-start))
        print(f"Time taken for each processor: {time_taken}")

        for record in records:
            # record["reward"] = sum([record["normalized_rewards"].get(key, 0) * self.reward_weights[key] for key in self.reward_weights.keys()]) / sum(self.reward_weights.values())
            # record["reward_weights"] = self.reward_weights

            num = sum(record["normalized_rewards"][k] * w
                for k, w in self.reward_weights.items())
            den = sum(abs(w) for w in self.reward_weights.values()) or 1.0
            record["reward"] = num / den

        if return_records:
            return records
        else:
            self.export_records(records, save_audio=(self.global_reward_step % self.audio_save_interval == 0), output_dir=self.output_dir, step=self.global_reward_step) 
            self.global_reward_step += 1
            return [record["reward"] for record in records]

    def export_records(self, records, save_audio, output_dir, step):

        # Prepare logs (exclude audio and sm fields)
        logs = []
        dont_log = ["audio", "sm"]
        for record in records:
            log = {**record}
            for key in dont_log:
                log.pop(key)
            logs.append(log)
        
        # Save logs as parquet
        os.makedirs(f"{output_dir}/rl_logs/{step}", exist_ok=True)
        log_ds = Dataset.from_list(logs)
        log_ds.to_parquet(f"{output_dir}/rl_logs/{step}/logs.parquet")
        
        # Save MIDI files
        os.makedirs(f"{output_dir}/midi/{step}", exist_ok=True)
        for i in range(len(records)):
            records[i]["sm"].dump_midi(
                f"{output_dir}/midi/{step}/reward={records[i]['reward']}_{records[i]['idx']}.mid")

        
        # Save audio files periodically
        if save_audio:
            os.makedirs(f"{output_dir}/audio/{step}", exist_ok=True)
            for i in range(len(records)):
                try:
                    dump_wav(
                        f"{output_dir}/audio/{step}/reward={records[i]['reward']}_{records[i]['idx']}.wav", 
                        records[i]["audio"], 
                        records[i]["sample_rate"], 
                        use_int16=True
                    )
                except Exception as e:
                    print(f"Error dumping wav: {e}")
        print(f"Done saving logs and audio for {len(records)} records")
        return records

class Processor:
    def __call__(self, records):
        '''
        Takes a list of records and returns a list of records of the same length with additional fields
        '''
        raise NotImplementedError

        
class AudioBoxAesRewardProcessor(Processor):
    def __init__(self,):
        self.aes_predictor = initialize_predictor()
        
    def get_aes_scores(self,records):
        """
        Calculate aesthetic scores for records that have audio data.
        
        Args:
            records: List of record dictionaries containing audio data
            
        Returns:
            Updated records with aesthetic scores added
        """
        # Prepare inputs for predictor (only for records with valid audio)
        predictor_inputs = [
            {
                "path": torch.tensor(record["audio"]).float(), 
                "duration": record["audio_duration"],
                "sample_rate": record["sample_rate"],
                "idx": i
            } 
            for i, record in enumerate(records) 
            if record["audio"] is not None
        ]
        
        # Get scores from aesthetic predictor
        scores = self.aes_predictor.forward(predictor_inputs)
        
        # Map scores back to original records
        record_with_audio_index = 0
        for record in records:
            if record["audio"] is not None:
                record["aes_scores"] = scores[record_with_audio_index]
                record_with_audio_index += 1
            else:
                record["aes_scores"] = None

        # add normalized rewards
        for record in records:
            if record["aes_scores"] is not None:
                record["normalized_rewards"]["CE"] = record["aes_scores"]["CE"] / 10
                record["normalized_rewards"]["CU"] = record["aes_scores"]["CU"] / 10
                record["normalized_rewards"]["PC"] = record["aes_scores"]["PC"] / 10
                record["normalized_rewards"]["PQ"] = record["aes_scores"]["PQ"] / 10
                
        return records
    
    def __call__(self, records):
        return self.get_aes_scores(records)
    
class MidiTokToSymusicProcessor(Processor):
    def __init__(self, tokenizer, is_multitrack, max_beats):
        self.tokenizer = tokenizer
        self.is_multitrack = is_multitrack
        self.max_beats = max_beats

    def __call__(self, records):
        for record in records:
            record["prompt_and_completion_tokens"] = self.tokenizer._ids_to_tokens(record["prompt_and_completion"].tolist())
            if self.is_multitrack:
                record["sm"] = self.tokenizer(record["prompt_and_completion"])
            else:
                record["sm"] = self.tokenizer(record["prompt_and_completion"][None, ...])
            if self.max_beats is not None:
                record["sm"] = crop_sm(record["sm"], self.max_beats)
                record["sm_duration"] = sm_seconds(record["sm"])
        return records
    
class CustomTokenizerToSymusicProcessor(Processor):
    def __init__(self, tokenizer, max_beats):
        self.tokenizer = tokenizer
        self.max_beats = max_beats

    def __call__(self, records):
        for record in records:
            record["prompt_and_completion_tokens"] = self.tokenizer.ids_to_tokens(record["prompt_and_completion"].tolist())
            try:
                record["sm"] = self.tokenizer.tokens_to_midi(record["prompt_and_completion_tokens"])
            except Exception as e:
                dummy_sm = symusic.Score()
                # set tpq to 24
                dummy_sm.tpq = 24
                # set tempo to 120
                dummy_sm.tempos = [symusic.Tempo(0, 120)]
                dummy_sm.time_signatures = [symusic.TimeSignature(120, 4, 4)]
                record["sm"] = dummy_sm

            if self.max_beats is not None:
                record["sm"] = crop_sm(record["sm"], self.max_beats)
                record["sm_duration"] = sm_seconds(record["sm"])
        return records
    
class SymusicSynthProcessor(Processor):
    def __init__(self, soundfont_path, sample_rate, max_duration_seconds):
        self.synth = Synthesizer(
            sf_path = soundfont_path, # the path to the soundfont
            sample_rate = sample_rate, # the sample rate of the output wave, sample_rate is the default value
        )
        self.sample_rate = sample_rate
        self.max_duration_seconds = max_duration_seconds

    def render(self, midi_path_or_symusic, duration_seconds):
        if isinstance(midi_path_or_symusic, str):
            midi = symusic.Score(midi_path_or_symusic)
        else:
            midi = midi_path_or_symusic
        audio = self.synth.render(midi, stereo=True)
        if audio.shape[1] > self.max_duration_seconds * self.sample_rate:
            audio = audio[:, :int(self.max_duration_seconds * self.sample_rate)]
        if audio.shape[1] > duration_seconds * self.sample_rate:
            audio = audio[:, :int(duration_seconds * self.sample_rate)]
        audio = audio / np.abs(audio).max() + 1e-6
        return audio
    
    def __call__(self, records):
        for record in records:
            record["audio"] = self.render(record["sm"], record["sm_duration"])
            # add sample rate
            record["sample_rate"] = self.sample_rate
            # add audio duration
            record["audio_duration"] = record["audio"].shape[1] / self.sample_rate
        return records
class ShortClipPenalty(Processor):
    def __init__(self, threshold_seconds=4.0, key="short_penalty"):
        self.threshold_seconds = float(threshold_seconds)
        self.key = key

    def __call__(self, records):
        for r in records:
            dur = float(r["audio_duration"])
            # 0 when >= threshold; grows to 1 as duration → 0
            penalty = max(0.0, 1.0 - dur / self.threshold_seconds)
            r["normalized_rewards"][self.key] = penalty
        return records
class TinySoundfontSynthProcessor(Processor):
    def __init__(self, soundfont_path, sample_rate, max_duration_seconds,):
        """
        Initialize the MIDI renderer with a specified soundfont.
        
        Parameters:
        -----------
        soundfont_path : str
            Path to the soundfont file (.sf2)
        samplerate : int
            Sample rate for audio rendering
        """
        # Initialize the synthesizer
        self.soundfont_path = soundfont_path
        self.sample_rate = sample_rate
        self.synth = tinysoundfont.Synth(samplerate=self.sample_rate)
        # Load the soundfont
        sfid = self.synth.sfload(self.soundfont_path)
        # Create a sequencer
        self.max_duration_seconds = max_duration_seconds
    
    def render(self, midi_path, duration_seconds):
        """
        Render a MIDI file to audio.
        
        Parameters:
        -----------
        midi_path : str or symusic.Score
            Path to the MIDI file to render or a symusic object
        duration_seconds : float or None
            Duration in seconds to render. If None, will try to determine from MIDI.
            
        Returns:
        --------
        numpy.ndarray
            Audio as a numpy array with shape (2, samples) for stereo output
        """
        # Load the MIDI file
        self.synth.notes_off()
        self.synth.sounds_off()

        # flush the synth
        dummy_buffer = self.synth.generate(4 * self.sample_rate)


        self.seq = tinysoundfont.Sequencer(self.synth)
        self.seq.midi_load(midi_path)
        # Generate audio buffer
        buffer_size = int(self.sample_rate * duration_seconds)
        buffer = self.synth.generate(buffer_size)
        # Convert to numpy array
        block = np.frombuffer(bytes(buffer), dtype=np.float32)
        # Reshape to stereo (channels, samples)
        # The buffer is interleaved stereo where left channel is even samples, 
        # right channel is odd samples
        stereo_audio = np.stack([block[::2], block[1::2]])
        if stereo_audio.shape[1] > self.max_duration_seconds * self.sample_rate:
            stereo_audio = stereo_audio[:, :int(self.max_duration_seconds * self.sample_rate)]
        if stereo_audio.shape[1] > duration_seconds * self.sample_rate:
            stereo_audio = stereo_audio[:, :int(duration_seconds * self.sample_rate)]
        # normalize
        # if audio has zero durattion, set to zeros for 1 second
        if stereo_audio.shape[1] == 0:
            stereo_audio = np.zeros((2, self.sample_rate))
        stereo_audio = stereo_audio / (np.abs(stereo_audio).max() + 1e-6)
        return stereo_audio
    
    def __call__(self, records):
        for record in records:
            with tempfile.NamedTemporaryFile(suffix=".mid") as f:
                record["sm"].dump_midi(f.name)
                record["audio"] = self.render(f.name, record["sm_duration"])
                # add sample rate
                record["sample_rate"] = self.sample_rate
                # add audio duration
                record["audio_duration"] = record["audio"].shape[1] / self.sample_rate
        return records


                

             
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



