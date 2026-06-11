from typing import Any, Dict

import argparse
import numpy as np
import torch
import torchaudio
from encodec import EncodecModel
from encodec.utils import convert_audio
from transformers import BartTokenizer
from transformers import AutoTokenizer

from modeling.enclap_bart import EnClapBartConfig, EnClapBartForConditionalGeneration
import torch.nn.functional as F
import re

def _repeat_penalty(text:str) -> float:
    toks = re.findall(r"\w+",text.lower())
    if len(toks) <= 1:
        return 0.0
    return 1.0-(len(set(toks))/len(toks)) #重复越多惩罚越大
def _cosine_sim(a:torch.Tensor, b: torch.Tensor) -> float:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    return float((a * b).sum().item())
def _get_clap_text_embedding(clap_model, texts, use_tensor=True):
    
    if hasattr(clap_model, "get_text_embedding"):
        return clap_model.get_text_embedding(texts, use_tensor=use_tensor)
    if hasattr(clap_model, "get_text_embedding_from_data"):
        return clap_model.get_text_embedding_from_data(texts, use_tensor=use_tensor)
    raise AttributeError("CLAP model does not provide a text embedding method.")

class EnClap:
    def __init__(
        self,
        ckpt_path: str,
        clap_audio_model: str = "HTSAT-tiny",
        clap_enable_fusion: bool = True,
        clap_ckpt_path: str = None,
        device: str = "cuda",
    ):
        config = EnClapBartConfig.from_pretrained(ckpt_path)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained("/root/data1/EnCLAP-main/bart-base")
        self.model = (
            EnClapBartForConditionalGeneration.from_pretrained(ckpt_path)
            .to(self.device)
            .eval()
        )

        self.encodec = EncodecModel.encodec_model_24khz().to(self.device)
        self.encodec.set_target_bandwidth(12.0)
        self.clap_model = CLAP_Module(enable_fusion=clap_enable_fusion, amodel=clap_audio_model, device=self.device)
        self.clap_model.load_ckpt(clap_ckpt_path)

        self.generation_config = {
            "_from_model_config": True,
            "bos_token_id": 0,
            "decoder_start_token_id": 2,
            "early_stopping": True,
            "eos_token_id": 2,
            "forced_bos_token_id": 0,
            "forced_eos_token_id": 2,
            "no_repeat_ngram_size": 2,
            "num_beams": 4,
            "pad_token_id": 1,
            "max_length": 50,
            "return_dict_in_generate":True,
            "output_scores":True,
            "num_return_sequences":1,
        }
        self.max_seq_len = config.max_position_embeddings - 3

    @torch.no_grad()
    def infer_from_audio_file(
        self, audio_file: str, generation_config: Dict[str, Any] = None
    ) -> str:
        if generation_config is None:
            generation_config = self.generation_config
        audio, res = torchaudio.load(audio_file)
        return self.infer_from_audio(audio[0], res)

    @torch.no_grad()
    def infer_from_audio(
        self, audio: torch.Tensor, res: int, generation_config: Dict[str, Any] = None
    ) -> str:
        if generation_config is None:
            generation_config = self.generation_config
        if audio.dtype == torch.short:
            audio = audio / 2**15
        if audio.dtype == torch.int:
            audio = audio / 2**31
        encodec_audio = (
            convert_audio(
                audio.unsqueeze(0), res, self.encodec.sample_rate, self.encodec.channels
            )
            .unsqueeze(0)
            .to(self.device)
        )
        encodec_frames = self.encodec.encode(encodec_audio)
        encodec_frames = torch.cat(
            [codebook for codebook, _ in encodec_frames], dim=-1
        ).mT

        clap_audio = torchaudio.transforms.Resample(res, 48000)(audio).unsqueeze(0)
        clap_embedding = self.clap_model.get_audio_embedding_from_data(clap_audio, use_tensor=True)

        return self._infer(encodec_frames, clap_embedding, generation_config)

    @torch.no_grad()
    def _infer(
        self,
        encodec_frames: torch.LongTensor,
        clap_embedding: torch.Tensor,
        generation_config: Dict[str, Any] = None,
    ) -> str:
        input_ids = torch.cat(
            [
                torch.ones(
                    (encodec_frames.shape[0], 2, encodec_frames.shape[-1]),
                    dtype=torch.long,
                ).to(self.device)
                * self.tokenizer.bos_token_id,
                encodec_frames[:, : self.max_seq_len],
                torch.ones(
                    (encodec_frames.shape[0], 1, encodec_frames.shape[-1]),
                    dtype=torch.long,
                ).to(self.device)
                * self.tokenizer.eos_token_id,
            ],
            dim=1,
        )
        encodec_mask = torch.LongTensor(
            [[0, 0] + [1] * (input_ids.shape[1] - 3) + [0]]
        ).to(self.device)

        enclap_bart_inputs = {
            "input_ids": input_ids,
            "encodec_mask": encodec_mask,
            "clap_embedding": clap_embedding,
        }

        
        gen_out = self.model.generate(**enclap_bart_inputs, **generation_config)

        # 1) 候选 token 序列（形状: [num_return_sequences, seq_len]）
        seqs = gen_out.sequences

        # 2) decode 成候选文本（List[str]）
        cands = self.tokenizer.batch_decode(seqs, skip_special_tokens=True)

        # 3) beam logprob（List[float]，越大越好）
        #    只有 output_scores=True 且 return_dict_in_generate=True 才有
        if hasattr(gen_out, "sequences_scores") and gen_out.sequences_scores is not None:
            logps = gen_out.sequences_scores.detach().float().tolist()
        else:
            # 兜底：如果某些 transformers 版本没给 sequences_scores，就全置 0（还能跑）
            logps = [0.0] * len(cands)

        # 4) CLAP(audio, text) 相似度（List[float]）
        #    clap_embedding: (1, D)；text_emb: (N, D)
        text_emb = _get_clap_text_embedding(self.clap_model, cands, use_tensor=True)
        # 确保都是 tensor 且在同一 device
        if not torch.is_tensor(text_emb):
            text_emb = torch.tensor(text_emb)
        text_emb = text_emb.to(clap_embedding.device)

        audio_emb = clap_embedding.squeeze(0)  # (D,)
        clap_sims = [_cosine_sim(audio_emb, text_emb[i]) for i in range(text_emb.shape[0])]

        # 5) repeat penalty（List[float]）
        rep = [_repeat_penalty(t) for t in cands]

        # 6) 综合打分并选 best
        #    你可以把权重写死，也可以放进 generation_config/yaml
        w_lp = generation_config.get("rerank_w_logprob", 1.0)
        w_c  = generation_config.get("rerank_w_clap", 0.7)
        w_r  = generation_config.get("rerank_w_repeat", 0.2)

        scores = [w_lp * lp + w_c * cs - w_r * r for lp, cs, r in zip(logps, clap_sims, rep)]
        best_i = int(max(range(len(scores)), key=lambda i: scores[i]))

        return [cands[best_i]]

        #results = self.model.generate(**enclap_bart_inputs, **generation_config)
        #caption = self.tokenizer.batch_decode(results, skip_special_tokens=True)
        #return caption

    @torch.no_grad()
    def infer_from_encodec(
        self,
        encodec_path,
        clap_path,
        generation_config: Dict[str, Any] = None,
    ):
        if generation_config is None:
            generation_config = self.generation_config
        encodec_frames = torch.from_numpy(np.load(encodec_path)).unsqueeze(0).cuda()
        clap_embedding = torch.from_numpy(np.load(clap_path)).unsqueeze(0).cuda()

        return self._infer(encodec_frames, clap_embedding, generation_config)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", "-c", type=str)
    parser.add_argument("--clap_ckpt", '-cl', type=str)
    parser.add_argument("--input", "-i", type=str)
    args = parser.parse_args()

    print("> Loading Model...")
    enclap = EnClap(
        ckpt_path=args.ckpt, 
        clap_ckpt_path=args.clap_ckpt, 
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    print("> Running Inference...")
    prediction = enclap.infer_from_audio_file(args.input)[0]
    print("> Result: ", prediction)