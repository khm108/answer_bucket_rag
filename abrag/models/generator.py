import re
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _fallback_plain_prompt(messages: List[Dict[str, str]]) -> str:
    parts = []
    for msg in messages:
        role = (msg.get("role") or "user").upper()
        parts.append(f"{role}:\n{msg.get('content') or ''}")
    parts.append("ASSISTANT:\n")
    return "\n\n".join(parts)


def _gemma_official_prompt(messages: List[Dict[str, str]]) -> str:
    prompt = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "assistant":
            prompt += f"<start_of_turn>model\n{content}<end_of_turn>\n"
        else:
            prompt += f"<start_of_turn>user\n{content}<end_of_turn>\n"
    return prompt + "<start_of_turn>model\n"


def _tinyllama_chat_prompt(messages: List[Dict[str, str]]) -> str:
    sys = "\n".join([m["content"] for m in messages if m.get("role") == "system"])
    usr = "\n".join([m["content"] for m in messages if m.get("role") == "user"])
    return f"<|system|>\n{sys}\n<|user|>\n{usr}\n<|assistant|>\n"


def strip_role_echo(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^(system|user|assistant)\b\s*[:\n]+\s*", "", t, flags=re.IGNORECASE).strip()
    parts = re.split(r"\bassistant\b\s*[:\n]", t, flags=re.IGNORECASE)
    return parts[-1].strip() if len(parts) >= 2 else t


def clean_model_output(text: str) -> str:
    """Remove common role echoes from decoded model output."""
    return strip_role_echo((text or "").strip())


class RAGGenerator:
    """Wrapper for prompt formatting and batched causal LM generation."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        model_name = args.generator_model

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_type=torch.float16,
        )

        print(f"[INFO] Loading generator model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config if self.device.type == "cuda" else None,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            device_map="auto" if self.device.type == "cuda" else None,
        )

        if self.tokenizer.eos_token_id is None and self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = self.tokenizer.sep_token or "</s>"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
        self._lower_model_name = model_name.lower()

    def build_prompt(self, messages: List[Dict[str, str]]) -> str:
        chat_template = getattr(self.tokenizer, "chat_template", None)
        if isinstance(chat_template, str) and chat_template.strip():
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as e:
                print(f"[WARN] chat_template failed: {e}")

        if "gemma" in self._lower_model_name:
            return _gemma_official_prompt(messages)
        if "tinyllama" in self._lower_model_name:
            return _tinyllama_chat_prompt(messages)
        return _fallback_plain_prompt(messages)

    def generate_batch(self, prompts: list[str], max_new_tokens: int, do_sample: bool = False) -> list[str]:
        if not prompts:
            return []

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.args.max_length,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        results = []
        in_len = inputs["input_ids"].shape[1]
        for i in range(len(prompts)):
            text = self.tokenizer.decode(output_ids[i][in_len:], skip_special_tokens=True)
            results.append(clean_model_output(text))
        return results
