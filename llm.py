"""답변 모델 로드와 생성."""
import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import config


def load_base():
    """CUDA에서는 4비트로, 없으면 CPU에서 원래 정밀도로 불러옵니다(느림)."""
    tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL, revision=config.LLM_REVISION)
    options = {"dtype": "auto"}
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        options = {
            "dtype": dtype,
            "device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            ),
        }
    model = AutoModelForCausalLM.from_pretrained(
        config.LLM_MODEL, revision=config.LLM_REVISION, **options
    )
    return model, tokenizer


class Generator:
    def __init__(self):
        self.model, self.tokenizer = load_base()
        if config.ADAPTER_PATH:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, config.ADAPTER_PATH)
        self.model.eval()

    def _prepare(self, messages):
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        # 문서의 SQL과 오류 메시지를 그대로 옮길 수 있도록 반복 억제 옵션은 쓰지 않습니다.
        # 종료 토큰은 모델의 generation_config를 따릅니다.
        return {
            **inputs,
            "max_new_tokens": config.MAX_NEW_TOKENS,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
        }

    def __call__(self, messages):
        prepared = self._prepare(messages)
        with torch.inference_mode():
            output = self.model.generate(**prepared)
        new_tokens = output[0][prepared["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def stream(self, messages):
        """생성되는 텍스트 조각을 순서대로 돌려줍니다."""
        from transformers import TextIteratorStreamer

        prepared = self._prepare(messages)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300
        )
        prepared["streamer"] = streamer
        error = []

        def run():
            try:
                with torch.inference_mode():
                    self.model.generate(**prepared)
            except Exception as exc:
                error.append(exc)
                streamer.end()

        worker = threading.Thread(target=run)
        worker.start()
        try:
            yield from streamer
        finally:
            worker.join()
        if error:
            raise error[0]
